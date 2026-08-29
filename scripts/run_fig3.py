"""CLI entry point for the Fig. 3 reproduction.

    python scripts/run_fig3.py [--config configs/fig3_coba_network.yaml] [--full]

Produces four PNGs in `--out` (default `results/fig3/`):
  - fig3A_raster_and_rates.png : spike raster (E green, I red, sorted by rate) plus
    instantaneous population rate traces, from one network run (Fig. 3A).
  - fig3B_correlation_histogram.png : histogram of pairwise spike-count correlations
    (EE pairs, 50 ms count window) from the same run (Fig. 3B).
  - fig3D_ccg_peak_vs_holding_potential.png : peak membrane-potential CCG height vs.
    holding potential, from the Fig. 3C-D voltage-clamp variant (Fig. 3D).
  - fig3C_membrane_ccg_examples.png : the membrane-potential CCG itself at three of
    those holding potentials -- near the I reversal (isolates EPSPs), near the E
    reversal (isolates IPSPs), and at rest (Vm-Vm, no current isolation) (Fig. 3C).

By default runs at the config's `dev` scale (N_E=100, N_I=25, N_X=100) with a reduced
5-point holding-potential grid and a 1 s voltage-clamp duration (vs. the paper's 50 s):
roughly 40-60s total. `--full` uses the paper-exact population sizes (N_E=4000,
N_I=1000, N_X=4000), duration (50 s), full 9-point holding-potential grid, and
n_pairs_default=450 -- this is *not* feasible to actually complete in this repo's
plain-NumPy backend at that scale (dense (N_post, N_pre) synapse matrices; see README
"Design notes"), provided for parameter fidelity/documentation, not as something to
wait for.

Known gaps vs. the full paper figure:
  - Fig. 3C's fourth curve (EPSP-IPSP, one cell held near each reversal potential
    simultaneously) is not reproduced -- `simulate_voltage_clamp` applies the same
    I_app to every neuron in the network, not a different level per cell in a pair;
    supporting that needs a per-neuron I_app, which is a larger change to the model
    than fits this pass.
  - The voltage-clamp "cell pairs" are sampled as E-E index pairs only (matching
    `simulate_voltage_clamp`'s own implementation), not the full mix of cell-type
    pairs the paper's recording presumably included.
  - Panel B's mean spike-count correlation at dev scale is noticeably higher than the
    paper's reported near-zero result (SOM: r_bar < 0.001) -- expected, not a bug: the
    paper's own Fig. 2C shows decorrelation strengthening with network size, and dev
    scale is N=100 vs. the paper's N=4000, i.e. 40x less decorrelation to work with.

`--reservoir` replaces the input pathway (X->E, X->I) with a dense, ESN-style W_in
-equivalent (every X neuron connects to every E/I neuron) instead of the paper's
sparse (p=0.2), population-structured input projection -- the recurrent E-E/E-I/I-E
/I-I network and the neuron/synapse dynamics are completely untouched. Per-synapse
input conductance is rescaled so the *aggregate* expected input drive per neuron is
unchanged; see `asyncstate.models.fig3_coba_network.build_network`'s docstring and
the plan doc for the full rationale (short version: dense input wiring means every
neuron shares 100% of its input instead of 20%, the single most
input-correlation-adversarial condition this framework can construct while leaving
the paper's own decorrelation mechanism untouched -- see also
`scripts/explain_reservoir.py` for a detailed, side-by-side walkthrough). Output
filenames get a `_reservoir` suffix so running the script once with and once without
the flag (into the same `--out`) leaves both sets of PNGs side by side.

**Known, diagnosed effect at dev scale**: `--reservoir` at the default dev
population sizes silences panels A/B entirely (0 spikes). This is not a bug --
the printed diagnostic explains it: the input-weight rescale preserves the *mean*
aggregate input drive per neuron, but for i.i.d. per-synapse weights the drive's
*variance* scales with sum(g_i^2), which falls roughly in proportion to the density
increase (more, weaker, more-independent synapses average out more tightly around
the same mean). `DEV_CONDUCTANCE_SCALE` already sits at a delicately-tuned point
(mean subthreshold drive; spiking only via large fluctuations -- see that
constant's docstring), so this variance drop alone is enough to silence the dev
network even though its mean drive is unchanged -- mean and variance cannot both be
preserved by a single scalar weight rescale when density changes. Panels C-D are
unaffected by this (the voltage-clamp variant disables spiking network-wide, so
there is no threshold-crossing dynamic to be fluctuation-starved -- the E-X/I-X
weight change alone doesn't prevent a sensible passive/subthreshold response) and
still show comparable CCG magnitudes to the default run. The Fig. 2 binary network
(`run_fig2.py --reservoir`) does not have this fragility and is the more reliable
evidence for whether the decorrelation characteristics survive dense input; this
Fig. 3 finding is best read as "the dev-scale rate calibration hack is fragile to
this manipulation," not "dense input breaks the spiking network's asynchronous
state" -- the paper's own, unscaled full-scale parameters may not share this
fragility, but `--full` is not runnable here to check.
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

from asyncstate.metrics import activity, correlation, dimensionality
from asyncstate.models import fig3_coba_network as model

# See _load_config docstring: found by a small manual (rate vs. scale) search at
# N_E=100 (dev scale) so the network's mean firing rates land near the paper's
# reported ~1 spk/s (E) / ~3.6 spk/s (I); not derived from first principles.
DEV_CONDUCTANCE_SCALE = 7.0


def _load_config(
    path: Path, use_full: bool, seed: int | None, reservoir: bool
) -> tuple[dict, float, int, float | None]:
    """Load the YAML config and normalize the dev/full split (population sizes,
    simulation duration, voltage-clamp duration/pair count/holding-potential grid)
    into the flat shape the model functions expect -- mirrors `run_fig1.py`/
    `run_fig2.py`'s normalization of their own configs' dev/full splits.

    Also compensates for a real effect this surfaced: the SOM's synaptic conductances
    (g_EE=2.4 nS etc.) are absolute values calibrated for the paper's N_E=4000-scale
    network, not expressed relative to N. At dev scale (N_E=100, a 40x smaller
    network, same p=0.2 connection probability), each neuron has 40x fewer synapses,
    so the aggregate synaptic drive is 40x weaker -- empirically, that network never
    spikes at all (mean subthreshold V sits ~6 mV below threshold, no spikes in 2s of
    simulated time). A conductance scale factor of `DEV_CONDUCTANCE_SCALE` was found
    by a small manual search (rate vs. scale) to bring the dev network's mean firing
    rates close to the paper's own reported values (~1 spk/s E, ~3.6 spk/s I) --
    this is a documented, deliberately-tuned compensation, not the literal SOM
    parameters; `--full` uses the literal, unscaled conductances.
    """
    raw = yaml.safe_load(path.read_text())
    sim = raw["simulation"]

    if use_full:
        pop_sizes = raw["population_sizes"]
        synapse = raw["synapse"]
        duration_s = sim["full"]["duration_s"]
        vc_duration_s = raw["voltage_clamp"]["duration_s"]
        n_pairs = raw["voltage_clamp"]["n_pairs_default"]
        holding_potentials = raw["voltage_clamp"]["target_holding_potentials_mV"]
    else:
        dev = sim["dev"]
        pop_sizes = {"N_E": dev["N_E"], "N_I": dev["N_I"], "N_X": dev["N_X"]}
        duration_s = dev["duration_s"]
        vc_duration_s = 1.0
        n_pairs = min(30, dev["N_E"])
        holding_potentials = [-80.0, -70.0, -50.0, -30.0, 0.0]
        g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
        synapse = {
            **raw["synapse"],
            **{k: raw["synapse"][k] * DEV_CONDUCTANCE_SCALE for k in g_keys},
        }
        print(
            f"  [dev mode: scaling synaptic conductances x{DEV_CONDUCTANCE_SCALE} to "
            f"compensate for the {pop_sizes['N_E']}-vs-4000 network-size mismatch -- see _load_config docstring]"
        )

    config = {
        **raw,
        "population_sizes": pop_sizes,
        "synapse": synapse,
        "voltage_clamp": {
            **raw["voltage_clamp"],
            "duration_s": vc_duration_s,
            "target_holding_potentials_mV": holding_potentials,
        },
        "simulation": {**sim, "seed": seed if seed is not None else sim["seed"]},
    }
    input_p = 1.0 if reservoir else None
    return config, duration_s, n_pairs, input_p


def _population_rate_trace(
    spikes_list: list[np.ndarray], n_pop: int, duration_s: float, dt: float = 0.001, T: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Instantaneous population-averaged rate (spk/s per neuron): pool all spikes in
    `spikes_list`, convolve with a square kernel of width `T`, normalize by `n_pop`."""
    n_bins = int(round(duration_s / dt))
    kernel = activity.square_kernel(T=T, dt=dt)
    pooled = np.zeros(n_bins)
    for spikes in spikes_list:
        if spikes.size == 0:
            continue
        idx = np.clip((spikes / dt).astype(int), 0, n_bins - 1)
        np.add.at(pooled, idx, 1.0)
    rate = activity.local_activity(pooled, dt=dt, kernel=kernel) / n_pop
    return np.arange(n_bins) * dt, rate


def _plot_panel_a(
    result: model.Fig3Result, duration_s: float, out_path: Path, max_per_population: int = 60, title_suffix: str = ""
) -> None:
    n_e, n_i = len(result.spikes_e), len(result.spikes_i)
    e_sorted = sorted(result.spikes_e, key=len, reverse=True)[:max_per_population]
    i_sorted = sorted(result.spikes_i, key=len, reverse=True)[:max_per_population]

    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax = axes[0]
    for row, spikes in enumerate(i_sorted):
        ax.vlines(spikes, row, row + 0.8, color="tab:red", linewidth=0.4)
    offset = len(i_sorted)
    for row, spikes in enumerate(e_sorted):
        ax.vlines(spikes, offset + row, offset + row + 0.8, color="tab:green", linewidth=0.4)
    ax.set_ylabel("neuron # (sorted by rate)")
    ax.set_title(f"Fig. 3A: raster (I red, E green){title_suffix}")

    ax = axes[1]
    t_e, rate_e = _population_rate_trace(result.spikes_e, n_e, duration_s)
    t_i, rate_i = _population_rate_trace(result.spikes_i, n_i, duration_s)
    ax.plot(t_e, rate_e, color="tab:green", lw=0.8, label="E")
    ax.plot(t_i, rate_i, color="tab:red", lw=0.8, label="I")
    ax.set_ylabel("rate (spk/s)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _plot_panel_b(
    result: model.Fig3Result,
    config: dict,
    duration_s: float,
    rng: np.random.Generator,
    out_path: Path,
    max_pairs: int = 300,
    title_suffix: str = "",
) -> None:
    T_s = config["analysis"]["count_window_T_ms"] / 1000.0
    dt_s = 0.001
    n_bins = int(round(duration_s / dt_s))
    kernel = activity.square_kernel(T=T_s, dt=dt_s)

    n_e = len(result.spikes_e)
    activities = []
    for spikes in result.spikes_e:
        s = np.zeros(n_bins)
        if spikes.size > 0:
            idx = np.clip((spikes / dt_s).astype(int), 0, n_bins - 1)
            s[idx] = 1.0
        activities.append(activity.local_activity(s, dt=dt_s, kernel=kernel))

    n_pairs = min(max_pairs, n_e * (n_e - 1) // 2)
    corrs = []
    seen = set()
    attempts = 0
    while len(corrs) < n_pairs and attempts < 20 * n_pairs:
        attempts += 1
        i, j = rng.integers(0, n_e, size=2)
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = activities[i], activities[j]
        if a.std() == 0 or b.std() == 0:
            continue
        corrs.append(correlation.correlation_coefficient(a, b))
    corrs = np.asarray(corrs)
    if corrs.size == 0:
        print("  no non-degenerate EE pairs found (network may be silent) -- skipping panel B")
        return
    frac_wide = float(np.mean(np.abs(corrs) > 0.1))
    print(
        f"  EE spike-count correlation: mean r={corrs.mean():+.4f}  std r={corrs.std():.4f}  "
        f"(n={len(corrs)} pairs, {frac_wide:.0%} with |r|>0.1)"
    )
    pr = dimensionality.participation_ratio(np.column_stack(activities))
    print(f"  participation ratio: {pr:.1f} (out of a max of {n_e}; higher = less redundant/more reservoir-like)")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.hist(corrs, bins=30, color="0.5", edgecolor="black")
    ax.axvline(corrs.mean(), color="black", lw=1.5, label=f"mean = {corrs.mean():+.3f}")
    ax.axvline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set_xlabel("Spike-count correlation r (EE pairs, T=50 ms)")
    ax.set_ylabel("Count")
    ax.set_title(f"Fig. 3B{title_suffix}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _voltage_ccg(v_i: np.ndarray, v_j: np.ndarray, dt_ms: float, max_lag_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Cross-covariance of two mean-subtracted continuous voltage traces as a function
    of lag -- a different quantity from `asyncstate.metrics.ccg.ccg` (which is
    normalized for binary spike trains), so implemented locally rather than reusing it.
    """
    a = v_i - v_i.mean()
    b = v_j - v_j.mean()
    L = len(a)
    n_lag = int(round(max_lag_ms / dt_ms))
    lag_samples = np.arange(-n_lag, n_lag + 1)
    values = np.empty(lag_samples.shape[0])
    for idx, m in enumerate(lag_samples):
        if m >= 0:
            prod = a[: L - m] * b[m:] if m > 0 else a * b
        else:
            shift = -m
            prod = a[shift:] * b[: L - shift]
        values[idx] = prod.mean()
    return lag_samples * dt_ms, values


def _average_voltage_ccg(vc_result: model.Fig3Result, dt_ms: float, max_lag_ms: float) -> tuple[np.ndarray, np.ndarray]:
    V = vc_result.recorded_v["E"]
    pairs = vc_result.recorded_v["pairs"]
    lags = None
    accum = None
    for i, j in pairs:
        lags, values = _voltage_ccg(V[:, i], V[:, j], dt_ms, max_lag_ms)
        accum = values if accum is None else accum + values
    return lags, accum / len(pairs)


def _sweep_voltage_clamp(
    config: dict, rng: np.random.Generator, n_pairs: int, input_p: float | None = None
) -> tuple[list[float], np.ndarray, dict[float, tuple[np.ndarray, np.ndarray]]]:
    holding_potentials = config["voltage_clamp"]["target_holding_potentials_mV"]
    i_app_grid = model.derive_voltage_clamp_currents(config)
    dt_ms = config["integration"]["dt_ms"]
    max_lag_ms = 50.0

    peak_heights = []
    traces_by_potential: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(f"Panel C-D [{mode}]: voltage-clamp sweep ({len(holding_potentials)} holding potentials, n_pairs={n_pairs})")
    for V_target, i_app in zip(holding_potentials, i_app_grid):
        vc_result = model.simulate_voltage_clamp(
            config, i_app_nA=float(i_app), n_pairs=n_pairs, rng=rng, input_p=input_p
        )
        lags, values = _average_voltage_ccg(vc_result, dt_ms, max_lag_ms)
        peak = float(np.max(np.abs(values)))
        peak_heights.append(peak)
        traces_by_potential[V_target] = (lags, values)
        print(f"  V_target={V_target:6.1f} mV   I_app={i_app:+.3f} nA   peak|CCG|={peak:.4f}")
    return holding_potentials, np.asarray(peak_heights), traces_by_potential


def _plot_panel_d(
    holding_potentials: list[float], peak_heights: np.ndarray, config: dict, out_path: Path, title_suffix: str = ""
) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(holding_potentials, peak_heights, "o-", color="black")
    v_rev_i = config["synapse"]["V_rev_I_mV"]
    v_rev_e = config["synapse"]["V_rev_E_mV"]
    v_rest = config["neuron"]["VL_mV"]
    ax.axvline(v_rev_i, color="tab:red", ls=":", lw=1, label=f"I reversal ({v_rev_i:.0f} mV)")
    ax.axvline(v_rev_e, color="tab:green", ls=":", lw=1, label=f"E reversal ({v_rev_e:.0f} mV)")
    ax.axvline(v_rest, color="0.5", ls=":", lw=1, label=f"rest ({v_rest:.0f} mV)")
    ax.set_xlabel("Holding potential (mV)")
    ax.set_ylabel("Peak |membrane-potential CCG|")
    ax.set_title(f"Fig. 3D{title_suffix}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _plot_panel_c(
    traces_by_potential: dict[float, tuple[np.ndarray, np.ndarray]], config: dict, out_path: Path, title_suffix: str = ""
) -> None:
    v_rev_i = config["synapse"]["V_rev_I_mV"]
    v_rev_e = config["synapse"]["V_rev_E_mV"]
    v_rest = config["neuron"]["VL_mV"]
    available = np.array(list(traces_by_potential.keys()))

    def nearest(target: float) -> float:
        return float(available[np.argmin(np.abs(available - target))])

    conditions = [
        (nearest(v_rev_i), "tab:green", "EPSP-EPSP (near I reversal)"),
        (nearest(v_rest), "black", "Vm-Vm (rest)"),
        (nearest(v_rev_e), "tab:red", "IPSP-IPSP (near E reversal)"),
    ]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    for V_target, color, label in conditions:
        lags, values = traces_by_potential[V_target]
        ax.plot(lags, values, color=color, lw=1.2, label=f"{label}, V={V_target:.0f} mV")
    ax.axhline(0.0, color="0.7", lw=0.6, zorder=0)
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Membrane-potential CCG")
    ax.set_title(f"Fig. 3C{title_suffix}")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/fig3_coba_network.yaml"))
    parser.add_argument(
        "--full", action="store_true",
        help="use the paper-exact settings (N_E=4000 etc., 50s, 9-point holding-potential grid) -- not practically runnable here, see module docstring",
    )
    parser.add_argument("--out", type=Path, default=Path("results/fig3"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--reservoir", action="store_true",
        help=(
            "replace the input pathway (X->E, X->I) with a dense, ESN-style W_in "
            "instead of the paper's sparse structured input projection -- the "
            "recurrent E/I network and neuron dynamics are untouched. See module "
            "docstring / scripts/explain_reservoir.py for details."
        ),
    )
    args = parser.parse_args()

    config, duration_s, n_pairs, input_p = _load_config(
        args.config, use_full=args.full, seed=args.seed, reservoir=args.reservoir
    )
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["simulation"]["seed"])
    suffix = "_reservoir" if args.reservoir else ""
    title_suffix = " [reservoir]" if args.reservoir else ""

    if args.reservoir:
        p = config["connectivity"]["p"]
        print(
            f"Reservoir mode: input connectivity density {p:g} -> 1.0 "
            f"(shared-input fraction {p:g} -> 1.0, the maximal/most adversarial "
            "condition for the decorrelation mechanism -- see module docstring)."
        )
        # Diagnostic, not used for the actual run: the input-weight rescale in
        # build_network preserves the *mean* aggregate input drive per neuron when
        # density changes, but NOT its variance -- for i.i.d. per-synapse weights,
        # variance scales with sum(g_i^2), which for a fixed mean falls *with* density
        # (more, weaker synapses -> more averaging -> smaller fluctuations). At dev
        # scale, where DEV_CONDUCTANCE_SCALE already sits at a delicately-tuned point
        # (mean subthreshold drive, spiking only via large fluctuations -- see that
        # constant's docstring), this variance drop can be enough to silence the
        # network even though the mean drive is unchanged. Printed explicitly so a
        # near-zero rate below isn't mysterious.
        diag_rng = np.random.default_rng(0)
        net_default = model.build_network(config, diag_rng, input_p=None)
        diag_rng = np.random.default_rng(0)
        net_reservoir = model.build_network(config, diag_rng, input_p=input_p)
        g_default = net_default["proj"][("E", "X")]["g_uS"]
        g_reservoir = net_reservoir["proj"][("E", "X")]["g_uS"]
        print(
            f"  input drive to E cells -- mean(sum): default={g_default.sum(axis=1).mean():.4f}  "
            f"reservoir={g_reservoir.sum(axis=1).mean():.4f}  (should match: mean drive preserved)"
        )
        print(
            f"  input drive to E cells -- mean(sum of squares, sets fluctuation size): "
            f"default={(g_default**2).sum(axis=1).mean():.5f}  reservoir={(g_reservoir**2).sum(axis=1).mean():.5f}  "
            f"(will NOT match -- expect roughly a {p:g}x reduction; if the run below shows "
            f"near-zero rates, this is why)"
        )

    t_start = time.time()

    pop = config["population_sizes"]
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(
        f"Panel A-B [{mode}]: network simulation "
        f"(N_E={pop['N_E']}, N_I={pop['N_I']}, N_X={pop['N_X']}, duration={duration_s}s)"
    )
    result = model.simulate(config, duration_s=duration_s, rng=rng, input_p=input_p)
    rate_e = float(np.mean([len(s) for s in result.spikes_e])) / duration_s
    rate_i = float(np.mean([len(s) for s in result.spikes_i])) / duration_s
    print(f"  mean rate: E={rate_e:.2f} spk/s (paper: ~1), I={rate_i:.2f} spk/s (paper: ~3.6)")

    _plot_panel_a(result, duration_s, out_path=args.out / f"fig3A_raster_and_rates{suffix}.png", title_suffix=title_suffix)
    _plot_panel_b(
        result, config, duration_s, rng,
        out_path=args.out / f"fig3B_correlation_histogram{suffix}.png", title_suffix=title_suffix,
    )

    holding_potentials, peak_heights, traces_by_potential = _sweep_voltage_clamp(config, rng, n_pairs, input_p=input_p)
    _plot_panel_d(
        holding_potentials, peak_heights, config,
        out_path=args.out / f"fig3D_ccg_peak_vs_holding_potential{suffix}.png", title_suffix=title_suffix,
    )
    _plot_panel_c(
        traces_by_potential, config,
        out_path=args.out / f"fig3C_membrane_ccg_examples{suffix}.png", title_suffix=title_suffix,
    )

    print(f"Done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
