"""Detailed, side-by-side explanation of `--reservoir` mode.

`--reservoir` (available on Experiment 2's `experiment2_binary_network.py` and
Experiment 3/4's `experiment3_spiking_network.py`/`experiment4_voltage_clamp.py`)
replaces the input pathway (X->E, X->I) with a dense, ESN-style `W_in`-equivalent
(every external neuron connects to every recurrent neuron) instead of the paper's own
sparse (p=0.2), population-structured input projection -- the recurrent
E-E/E-I/I-E/I-I network and the neuron/synapse dynamics are completely untouched. See
each experiment script's module docstring for the full due-diligence rationale; this
script is a runnable, concrete demonstration of the claims made there, not just prose.

For one model (`--model binary` or `--model coba`), builds both a standard network and
its `--reservoir` counterpart *from the same seed* and prints:
  1. Proof the recurrent connectivity/weights are bit-for-bit identical between the
     two modes -- the "only the input pathway changes" guarantee, checked directly.
  2. Input-pathway (X->E, X->I) connectivity statistics side by side: density,
     per-synapse weight, and the resulting mean aggregate input drive per neuron
     (should match between modes -- that's what the weight rescale is for) and the
     mean sum-of-squared weights (sets fluctuation size -- will NOT match; see
     experiment3_spiking_network.py's module docstring for why this matters at dev
     scale).
  3. The shared-input-fraction argument in concrete numbers for the loaded config
     (Experiment 1's own "output correlation grows with shared fraction" mechanism,
     now numerically at its maximum).
  4. A short simulation in both modes, reporting mean activity/firing rate,
     population-averaged correlation, and participation ratio (effective
     dimensionality) -- the same headline diagnostics
     `experiment2_binary_network.py --reservoir`/`experiment3_spiking_network.py
     --reservoir` report, without needing to run the full panel sweep.

    python scripts/explain_reservoir.py --model binary
    python scripts/explain_reservoir.py --model coba

Always runs at a fixed, fast, illustrative scale -- this is a diagnostic/explanatory
tool, not a reproduction script (see experiment2_binary_network.py/
experiment3_spiking_network.py for the actual Experiment 2/3 panel reproductions,
which is what its numbers here should agree with).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from asyncstate.metrics import activity, correlation, dimensionality
from asyncstate.models import binary_network
from asyncstate.models import coba_network


def _section(title: str) -> None:
    print()
    print(f"--- {title} ---")


def _mean_abs_pairwise_correlation(matrix: np.ndarray, rng: np.random.Generator, n_pairs: int = 50) -> float:
    n_samples, n = matrix.shape
    corrs = []
    attempts = 0
    while len(corrs) < min(n_pairs, n * (n - 1) // 2) and attempts < 20 * n_pairs:
        attempts += 1
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        a, b = matrix[:, i], matrix[:, j]
        if a.std() == 0 or b.std() == 0:
            continue
        corrs.append(correlation.correlation_coefficient(a, b))
    return float(np.mean(np.abs(corrs))) if corrs else float("nan")


def _activity_matrix(spikes_list: list[np.ndarray], duration_s: float, dt: float = 0.001, T: float = 0.05) -> np.ndarray:
    n_bins = int(round(duration_s / dt))
    kernel = activity.square_kernel(T=T, dt=dt)
    columns = []
    for spikes in spikes_list:
        s = np.zeros(n_bins)
        if spikes.size > 0:
            idx = np.clip((spikes / dt).astype(int), 0, n_bins - 1)
            s[idx] = 1.0
        columns.append(activity.local_activity(s, dt=dt, kernel=kernel))
    return np.column_stack(columns)


def explain_binary(config_path: Path, seed: int) -> None:
    raw = yaml.safe_load(config_path.read_text())
    N = raw["network_sizes"]["dev"]["N"][-1]
    n_tau = max(raw["simulation"]["dev"]["n_tau"], 1000)
    p = raw["architecture"]["p"]
    config = {**raw, "simulation": {**raw["simulation"], "seed": seed}}

    print(f"Experiment 2 binary network -- reservoir explanation (N={N}, recurrent p={p:g}, n_tau={n_tau})")

    _section("1. Recurrent connectivity/weights: identical with vs. without --reservoir?")
    rng = np.random.default_rng(seed)
    J_default = binary_network.build_connectivity(N, config, rng)
    rng = np.random.default_rng(seed)
    J_reservoir = binary_network.build_connectivity(N, config, rng, input_p=1.0)
    for key in (("E", "E"), ("E", "I"), ("I", "E"), ("I", "I")):
        print(f"  {key}: identical = {np.array_equal(J_default[key], J_reservoir[key])}")

    _section("2. Input pathway (X->E, X->I) connectivity, side by side")
    for key in (("E", "X"), ("I", "X")):
        for label, J in (("default  ", J_default), ("reservoir", J_reservoir)):
            connected = J[key] != 0.0
            density = connected.mean()
            weight = J[key][connected].mean() if connected.any() else 0.0
            mean_drive = J[key].sum(axis=1).mean()
            print(
                f"  {key} [{label}]: density={density:.3f}  per-synapse weight={weight:+.5f}  "
                f"mean aggregate drive/neuron={mean_drive:+.5f}"
            )

    _section("3. Shared-input-fraction argument, in numbers")
    print(f"  N_X={N}; default: input p={p:g} -> any two E/I neurons share ~{p:.0%} of their X inputs")
    print(f"  --reservoir: input p=1.0 -> every E/I neuron receives from the SAME full set of {N} X neurons (100% overlap)")
    print("  This is exactly the 'shared input fraction' mechanism Fig. 1B showed drives output correlation up.")

    _section("4. Short simulation: headline diagnostics")
    for label, input_p in (("default  ", None), ("reservoir", 1.0)):
        rng = np.random.default_rng(seed)
        result = binary_network.simulate(N=N, n_tau=n_tau, config=config, rng=rng, input_p=input_p)
        pr = dimensionality.participation_ratio(result.states_e)
        rng_pairs = np.random.default_rng(seed + 1)
        mean_abs_r = _mean_abs_pairwise_correlation(result.states_e, rng_pairs)
        print(
            f"  [{label}] mean activity={result.states_e.mean():.4f}   "
            f"mean|r_EE|={mean_abs_r:.4f}   participation ratio={pr:.1f}/{N}"
        )


def explain_coba(config_path: Path, seed: int) -> None:
    raw = yaml.safe_load(config_path.read_text())
    dev = raw["simulation"]["dev"]
    pop_sizes = {"N_E": dev["N_E"], "N_I": dev["N_I"], "N_X": dev["N_X"]}
    duration_s = dev["duration_s"]
    p = raw["connectivity"]["p"]
    g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
    synapse = {**raw["synapse"], **{k: raw["synapse"][k] * coba_network.DEV_CONDUCTANCE_SCALE for k in g_keys}}
    config = {
        **raw,
        "population_sizes": pop_sizes,
        "synapse": synapse,
        "simulation": {**raw["simulation"], "seed": seed},
    }

    print(
        f"Experiments 3/4 COBA network -- reservoir explanation "
        f"(N_E={pop_sizes['N_E']}, N_I={pop_sizes['N_I']}, N_X={pop_sizes['N_X']}, recurrent p={p:g}, "
        f"conductances x{coba_network.DEV_CONDUCTANCE_SCALE} dev-scale compensation)"
    )

    _section("1. Recurrent connectivity/weights: identical with vs. without --reservoir?")
    rng = np.random.default_rng(seed)
    net_default = coba_network.build_network(config, rng)
    rng = np.random.default_rng(seed)
    net_reservoir = coba_network.build_network(config, rng, input_p=1.0)
    for key in (("E", "E"), ("E", "I"), ("I", "E"), ("I", "I")):
        P_default, P_reservoir = net_default["proj"][key], net_reservoir["proj"][key]
        identical = (
            np.array_equal(P_default["connected"], P_reservoir["connected"])
            and np.array_equal(P_default["g_uS"], P_reservoir["g_uS"])
            and np.array_equal(P_default["delay_steps"], P_reservoir["delay_steps"])
        )
        print(f"  {key}: identical = {identical}")

    _section("2. Input pathway (X->E, X->I) connectivity, side by side")
    for key in (("E", "X"), ("I", "X")):
        for label, net in (("default  ", net_default), ("reservoir", net_reservoir)):
            P = net["proj"][key]
            connected = P["connected"]
            density = connected.mean()
            weight = P["g_uS"][connected].mean() if connected.any() else 0.0
            mean_drive = P["g_uS"].sum(axis=1).mean()
            mean_sumsq = (P["g_uS"] ** 2).sum(axis=1).mean()
            print(
                f"  {key} [{label}]: density={density:.3f}  per-synapse g={weight:.5f} uS  "
                f"mean aggregate drive/neuron={mean_drive:.5f}  mean sum(g^2)/neuron={mean_sumsq:.7f}"
            )
    print(
        "  mean aggregate drive should match between modes (mean-preserving rescale); "
        "mean sum(g^2) will NOT (falls ~with the density increase -- sets fluctuation "
        "size, see experiment3_spiking_network.py's module docstring for why this "
        "matters at dev scale)."
    )

    _section("3. Shared-input-fraction argument, in numbers")
    N_X = pop_sizes["N_X"]
    print(f"  N_X={N_X}; default: input p={p:g} -> any two E/I neurons share ~{p:.0%} of their X inputs")
    print(f"  --reservoir: input p=1.0 -> every E/I neuron receives from the SAME full set of {N_X} X neurons (100% overlap)")
    print("  This is exactly the 'shared input fraction' mechanism Fig. 1B showed drives output correlation up.")

    _section("4. Short simulation: headline diagnostics")
    for label, input_p in (("default  ", None), ("reservoir", 1.0)):
        rng = np.random.default_rng(seed)
        result = coba_network.simulate(config, duration_s=duration_s, rng=rng, input_p=input_p)
        rate_e = float(np.mean([len(s) for s in result.spikes_e])) / duration_s
        rate_i = float(np.mean([len(s) for s in result.spikes_i])) / duration_s
        matrix = _activity_matrix(result.spikes_e, duration_s)
        pr = dimensionality.participation_ratio(matrix)
        rng_pairs = np.random.default_rng(seed + 1)
        mean_abs_r = _mean_abs_pairwise_correlation(matrix, rng_pairs)
        print(
            f"  [{label}] rate E={rate_e:.2f} spk/s  rate I={rate_i:.2f} spk/s   "
            f"mean|r_EE|={mean_abs_r:.4f}   participation ratio={pr:.1f}/{pop_sizes['N_E']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["binary", "coba"], required=True)
    parser.add_argument("--config", type=Path, default=None, help="defaults to configs/experiment2_binary_network.yaml or configs/coba_network.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config or Path(f"configs/{'experiment2_binary_network' if args.model == 'binary' else 'coba_network'}.yaml")

    if args.model == "binary":
        explain_binary(config_path, args.seed)
    else:
        explain_coba(config_path, args.seed)


if __name__ == "__main__":
    main()
