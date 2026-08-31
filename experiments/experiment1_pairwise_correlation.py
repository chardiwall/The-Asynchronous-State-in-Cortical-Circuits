"""CLI entry point for Experiment 1: analytical model of pairwise correlation vs.
shared/correlated input (Fig. 1 in the paper).

    python experiments/experiment1_pairwise_correlation.py [--config configs/experiment1_pairwise_lif.yaml] [--full]

Objective: show that when a postsynaptic pair receives only excitatory shared/
correlated inputs, weak input correlations get strongly amplified into output
correlations -- but when both E and I inputs are correlated together, the E and I
contributions to synaptic current cancel each other, producing a decorrelating effect.

Produces four PNGs in `--out` (default `results/experiment1/`):
  - fig1B_shared_fraction.png : current correlation `c` and output spike correlation
    `r_out` vs. shared-input fraction `p` (Fig. 1B).
  - fig1E_input_correlation.png : same, vs. input correlation `r_in` at fixed p=0.2,
    E-only inputs (Fig. 1E).
  - fig1C_example_E_only.png : one example trial's input raster / synaptic current /
    membrane voltage, E-only inputs at r_in=0.025 (Fig. 1C).
  - fig1F_example_E_and_I.png : same, E+I inputs at r_in=0.025 (Fig. 1F).

By default runs at the config's short `dev` simulation length (fast: well under a
minute total). Pass `--full` to use the paper-exact `full` length (SOM: L=10,000 s per
point) -- this is *slow* (tens of minutes for the full B+E sweep) and is opt-in only.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from asyncstate.metrics import activity, correlation
from asyncstate.models import pairwise_lif as model


def _load_config(path: Path, use_full: bool, seed: int | None) -> dict:
    """Load the YAML config and normalize `simulation.{dev,full}.length_s` into a flat
    `simulation.length_s`, which is what the model functions expect (see plan doc: the
    config nests it for documentation/dev-vs-full clarity, the model API doesn't)."""
    raw = yaml.safe_load(path.read_text())
    sim = raw["simulation"]
    length_key = "full" if use_full else "dev"
    config = {
        **raw,
        "simulation": {**sim, "length_s": sim[length_key]["length_s"]},
    }
    if seed is not None:
        config["simulation"]["seed"] = seed
    return config


def _spike_correlation(
    spikes_a: np.ndarray, spikes_b: np.ndarray, duration_s: float, T_s: float, dt_s: float = 0.001
) -> float:
    """Output spike correlation r_out (SOM section 2.3.4): activity estimate with a
    square kernel of width T_s, Pearson correlation of the two resulting traces."""
    n_bins = int(round(duration_s / dt_s))
    kernel = activity.square_kernel(T=T_s, dt=dt_s)

    def to_activity(spikes: np.ndarray) -> np.ndarray:
        s = np.zeros(n_bins)
        idx = np.clip((spikes / dt_s).astype(int), 0, n_bins - 1)
        s[idx] = 1.0
        return activity.local_activity(s, dt=dt_s, kernel=kernel)

    return correlation.correlation_coefficient(to_activity(spikes_a), to_activity(spikes_b))


def _current_correlation(result: model.PairwiseLifResult, config: dict) -> float:
    """Current correlation c (Fig. 1B/E dashed line): Pearson correlation of the two
    cells' net synaptic drive traces, reconstructed from the same trial's input spike
    trains via `simulate_single_trial_traces`."""
    traces = [
        model.simulate_single_trial_traces(result.inputs_e[k], result.inputs_i[k], config)
        for k in range(2)
    ]
    return correlation.correlation_coefficient(traces[0].current_total, traces[1].current_total)


def _sweep_panel_b(config: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_values = config["panel_b"]["shared_fraction_p"]
    T_s = config["analysis"]["count_window_T_ms"] / 1000.0
    duration_s = config["simulation"]["length_s"]

    c_vals, r_vals = [], []
    print("Panel B: shared-input fraction p")
    for p in p_values:
        result = model.simulate_pair_shared_fraction(p=p, config=config, rng=rng)
        c = _current_correlation(result, config)
        r = _spike_correlation(result.spikes_post[0], result.spikes_post[1], duration_s, T_s)
        c_vals.append(c)
        r_vals.append(r)
        print(f"  p={p:5.3f}   c={c:+.3f}   r_out={r:+.3f}")
    return np.asarray(p_values), np.asarray(c_vals), np.asarray(r_vals)


def _sweep_panel_e(
    config: dict, rng: np.random.Generator, with_inhibition: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One of the two curves plotted together in Fig. 1E: 'E inputs only' or
    'E and I'. Both use the same r_in sweep at fixed shared fraction p=0.2 (SOM p.20).

    Notes:
    - With N ~ 250 synaptic inputs, the paper's own mean-field approximation (main
      text eq. 1: c ~= p + N*r_in) predicts near-saturation of `c` already at small
      r_in -- this is the paper's *intended* "large gain" result (Fig. 1E, upper
      curve), not a simulation bug; both curves here saturate quickly for the same
      reason, matching that equation.
    - Known gap vs. the paper: `simulate_pair_input_correlation`'s E and I input pools
      are each internally r_in-correlated but drawn independently of each other (two
      separate mother trains), so this reproduction does not capture the paper's
      E-I-correlation decorrelating mechanism (Fig. 1D/F) -- the 'E and I' curve here
      is lower than 'E inputs only' mainly from inhibition damping the mean drive, not
      from correlated E/I current cancellation, so it saturates with r_in about as
      fast as the E-only curve rather than staying substantially lower like the real
      Fig. 1E. Fixing this would mean drawing E and I pool members from one shared
      correlated ensemble in the model, which is out of scope for this script.
    """
    r_in_values = config["panel_cef"]["r_in_values"]
    T_s = config["analysis"]["count_window_T_ms"] / 1000.0
    duration_s = config["simulation"]["length_s"]
    target_rate = config["panel_cef"]["target_output_rate_hz"]
    label = "E and I" if with_inhibition else "E inputs only"

    c_vals, r_vals = [], []
    print(f"Panel E: input correlation r_in ({label}, p=0.2)")
    for r_in in r_in_values:
        result = model.simulate_pair_input_correlation(r_in=r_in, config=config, with_inhibition=with_inhibition, rng=rng)
        c = _current_correlation(result, config)
        r = _spike_correlation(result.spikes_post[0], result.spikes_post[1], duration_s, T_s)
        c_vals.append(c)
        r_vals.append(r)
        mean_rate = float(np.mean([len(s) for s in result.spikes_post])) / duration_s
        note = f"   [rate={mean_rate:.2f} spk/s, SOM target at r_in=0 = {target_rate:.2f} spk/s]" if r_in == 0.0 else ""
        print(f"  r_in={r_in:5.3f}  c={c:+.3f}   r_out={r:+.3f}{note}")
    return np.asarray(r_in_values), np.asarray(c_vals), np.asarray(r_vals)


def _plot_correlation_panel(x: np.ndarray, c: np.ndarray, r_out: np.ndarray, xlabel: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.plot(x, c, "k--", label="c (synaptic current)")
    ax.plot(x, r_out, "ko", mfc="white", label="$r_{out}$ (output spikes)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Correlation")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _plot_panel_e(
    r_in: np.ndarray,
    c_only: np.ndarray, r_only: np.ndarray,
    c_ei: np.ndarray, r_ei: np.ndarray,
    out_path: Path,
) -> None:
    """Fig. 1E overlays both conditions on one axes: 'E inputs only' (fast-saturating,
    upper curve) and 'E and I' (slower-rising, lower curve)."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.plot(r_in, c_only, "--", color="tab:green", label="c, E only")
    ax.plot(r_in, r_only, "o", color="tab:green", mfc="white", label="$r_{out}$, E only")
    ax.plot(r_in, c_ei, "--", color="tab:purple", label="c, E and I")
    ax.plot(r_in, r_ei, "o", color="tab:purple", mfc="white", label="$r_{out}$, E and I")
    ax.set_xlabel("Input spike correlation $r_{in}$")
    ax.set_ylabel("Correlation")
    ax.set_title("Fig. 1E")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _plot_example_trial(
    result: model.PairwiseLifResult,
    config: dict,
    with_inhibition: bool,
    title: str,
    out_path: Path,
    window_s: float = 0.3,
    max_raster: int = 40,
) -> None:
    """Illustrative Fig. 1C/F panel: input raster (top), synaptic current (middle),
    membrane voltage (bottom) for cell 0 of `result`, restricted to the first
    `window_s` seconds for readability."""
    traces = model.simulate_single_trial_traces(result.inputs_e[0], result.inputs_i[0], config)
    mask = traces.t_ms <= window_s * 1000.0

    fig, axes = plt.subplots(3, 1, figsize=(6, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1]})

    ax = axes[0]
    e_trains = result.inputs_e[0][:max_raster]
    for row, spikes in enumerate(e_trains):
        in_window = spikes[spikes <= window_s]
        ax.vlines(in_window, row, row + 0.8, color="tab:green", linewidth=0.6)
    row_offset = len(e_trains)
    if with_inhibition:
        i_trains = result.inputs_i[0][:max_raster]
        for row, spikes in enumerate(i_trains):
            in_window = spikes[spikes <= window_s]
            ax.vlines(in_window, row_offset + row, row_offset + row + 0.8, color="tab:red", linewidth=0.6)
    ax.set_ylabel("input #")
    ax.set_title(title)

    ax = axes[1]
    ax.plot(traces.t_ms[mask] / 1000.0, traces.current_E[mask], color="tab:green", lw=0.8, label="E")
    if with_inhibition:
        ax.plot(traces.t_ms[mask] / 1000.0, -traces.current_I[mask], color="tab:red", lw=0.8, label="I")
    ax.plot(traces.t_ms[mask] / 1000.0, traces.current_total[mask], color="black", lw=1.0, label="total")
    ax.axhline(0.0, color="0.7", lw=0.6, zorder=0)
    ax.set_ylabel("synaptic drive\n(mV-equivalent)")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[2]
    ax.plot(traces.t_ms[mask] / 1000.0, traces.V_mV[mask], color="black", lw=0.8)
    ax.axhline(config["neuron"]["theta_mV"], color="0.6", ls=":", lw=0.8)
    ax.set_ylabel("V (mV)")
    ax.set_xlabel("time (s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment1_pairwise_lif.yaml"))
    parser.add_argument(
        "--full", action="store_true",
        help="use the paper-exact simulation length (SOM: L=10,000 s/point) -- slow, tens of minutes",
    )
    parser.add_argument("--out", type=Path, default=Path("results/experiment1"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--reservoir", action="store_true",
        help="not applicable to Experiment 1 -- there is no recurrent network here to replace (see experiment2_binary_network.py/experiment3_spiking_network.py)",
    )
    args = parser.parse_args()

    if args.reservoir:
        raise SystemExit(
            "--reservoir is not applicable to experiment1_pairwise_correlation.py: the "
            "Experiment 1 model is a feed-forward pair of neurons with no recurrent "
            "network to replace with a reservoir. Use --reservoir with "
            "experiment2_binary_network.py or experiment3_spiking_network.py instead, "
            "which have an actual recurrent E/I network."
        )

    config = _load_config(args.config, use_full=args.full, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["simulation"]["seed"])

    t_start = time.time()

    p_values, c_b, r_b = _sweep_panel_b(config, rng)
    _plot_correlation_panel(
        p_values, c_b, r_b, xlabel="Shared input fraction $p$", title="Fig. 1B",
        out_path=args.out / "fig1B_shared_fraction.png",
    )

    r_in_values, c_e_only, r_e_only = _sweep_panel_e(config, rng, with_inhibition=False)
    _, c_e_ei, r_e_ei = _sweep_panel_e(config, rng, with_inhibition=True)
    _plot_panel_e(
        r_in_values, c_e_only, r_e_only, c_e_ei, r_e_ei,
        out_path=args.out / "fig1E_input_correlation.png",
    )

    print("Panel C: example E-only trial (r_in=0.025)")
    result_c = model.simulate_pair_input_correlation(r_in=0.025, config=config, with_inhibition=False, rng=rng)
    _plot_example_trial(
        result_c, config, with_inhibition=False, title="Fig. 1C (E-only, $r_{in}$=0.025)",
        out_path=args.out / "fig1C_example_E_only.png",
    )

    print("Panel F: example E+I trial (r_in=0.025)")
    result_f = model.simulate_pair_input_correlation(r_in=0.025, config=config, with_inhibition=True, rng=rng)
    _plot_example_trial(
        result_f, config, with_inhibition=True, title="Fig. 1F (E+I, $r_{in}$=0.025)",
        out_path=args.out / "fig1F_example_E_and_I.png",
    )

    print(f"Done in {time.time() - t_start:.1f}s (simulation length_s={config['simulation']['length_s']})")


if __name__ == "__main__":
    main()
