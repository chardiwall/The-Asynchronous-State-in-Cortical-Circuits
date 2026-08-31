"""CLI entry point for Experiment 3: conductance-based spiking network,
raster/correlation distribution (Fig. 3A, B in the paper).

    python experiments/experiment3_spiking_network.py [--config configs/coba_network.yaml] [--full]

Objective: replace the idealized binary neurons of Experiment 2 with conductance-based
spiking integrate-and-fire neurons (synaptic delays, realistic time constants, Poisson
external drive) -- closer to an actual cortical circuit -- and ask whether the same
decorrelation still happens.

Note: this script and `experiment4_voltage_clamp.py` are two different *modes*
(spiking vs. voltage-clamp) of the same underlying network model
(`asyncstate.models.coba_network`) and share the same config file
(`configs/coba_network.yaml`) -- it's genuinely one network, so the model
and config aren't split between the two experiments. See EXPERIMENTS.md for the full
narrative.

Produces two PNGs in `--out` (default `results/experiment3/`):
  - fig3A_raster_and_rates.png : spike raster (E green, I red, sorted by rate) plus
    instantaneous population rate traces, from one network run (Fig. 3A).
  - fig3B_correlation_histogram.png : histogram of pairwise spike-count correlations
    (EE pairs, 50 ms count window) from the same run (Fig. 3B).

By default runs at the config's `dev` scale (N_E=100, N_I=25, N_X=100): roughly
20-30s total. `--full` uses the paper-exact population sizes (N_E=4000, N_I=1000,
N_X=4000) -- this is *not* feasible to actually complete in this repo's plain-NumPy
backend at that scale (dense (N_post, N_pre) synapse matrices; see README "Design
notes"), provided for parameter fidelity/documentation, not as something to wait for.

Known gap vs. the full paper figure:
  - Panel B's mean spike-count correlation at dev scale is noticeably higher than the
    paper's reported near-zero result (SOM: r_bar < 0.001) -- expected, not a bug: the
    paper's own Fig. 2C shows decorrelation strengthening with network size, and dev
    scale is N=100 vs. the paper's N=4000, i.e. 40x less decorrelation to work with.

`--reservoir` replaces the input pathway (X->E, X->I) with a dense, ESN-style W_in
-equivalent (every X neuron connects to every E/I neuron) instead of the paper's
sparse (p=0.2), population-structured input projection -- the recurrent E-E/E-I/I-E
/I-I network and the neuron/synapse dynamics are completely untouched. Per-synapse
input conductance is rescaled so the *aggregate* expected input drive per neuron is
unchanged; see `asyncstate.models.coba_network.build_network`'s docstring for the full
rationale (short version: dense input wiring means every neuron shares 100% of its
input instead of 20%, the single most input-correlation-adversarial condition this
framework can construct while leaving the paper's own decorrelation mechanism
untouched -- see also `scripts/explain_reservoir.py` for a detailed, side-by-side
walkthrough). Output filenames get a `_reservoir` suffix so running the script once
with and once without the flag (into the same `--out`) leaves both sets of PNGs side
by side.

**Known, diagnosed effect at dev scale**: `--reservoir` at the default dev
population sizes silences panels A/B entirely (0 spikes). This is not a bug --
the printed diagnostic explains it: the input-weight rescale preserves the *mean*
aggregate input drive per neuron, but for i.i.d. per-synapse weights the drive's
*variance* scales with sum(g_i^2), which falls roughly in proportion to the density
increase (more, weaker, more-independent synapses average out more tightly around
the same mean). `model.DEV_CONDUCTANCE_SCALE` already sits at a delicately-tuned point
(mean subthreshold drive; spiking only via large fluctuations -- see that
constant's docstring), so this variance drop alone is enough to silence the dev
network even though its mean drive is unchanged -- mean and variance cannot both be
preserved by a single scalar weight rescale when density changes. The Experiment 2
binary network (`experiment2_binary_network.py --reservoir`) does not have this
fragility and is the more reliable evidence for whether the decorrelation
characteristics survive dense input; this finding is best read as "the dev-scale
rate calibration hack is fragile to this manipulation," not "dense input breaks the
spiking network's asynchronous state" -- the paper's own, unscaled full-scale
parameters may not share this fragility, but `--full` is not runnable here to check.

`--input-source {random, nmnist, dvsgesture}` (default `random`) replaces the X
(external) population's drive with real event-camera data instead of the paper's
synthetic Poisson process -- orthogonal to `--reservoir` (which only changes X's
*wiring* density, not its *content*; the two can be combined). Requires the
`datasets` extra installed (`pip install -e ".[datasets]"`). See EXPERIMENTS.md for
the full narrative and `--channel-mapping`/`--rate-mode`/`--duration-mode`/
`--dataset-root`'s help text below for the per-run hyperparameters. Output PNGs land
in a subdirectory per input source: `--out` defaults to
`results/experiment3/{input-source}`.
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
from asyncstate.models import coba_network as model

import _dataset_input
from _reservoir_diagnostics import print_reservoir_input_drive_diagnostic


def _load_config(
    path: Path, use_full: bool, seed: int | None, reservoir: bool
) -> tuple[dict, float, float | None]:
    """Load the YAML config and normalize the dev/full split (population sizes,
    simulation duration) into the flat shape the model functions expect -- mirrors
    `experiment1_pairwise_correlation.py`/`experiment2_binary_network.py`'s
    normalization of their own configs' dev/full splits.

    Also compensates for a real effect this surfaced: the SOM's synaptic conductances
    (g_EE=2.4 nS etc.) are absolute values calibrated for the paper's N_E=4000-scale
    network, not expressed relative to N. At dev scale (N_E=100, a 40x smaller
    network, same p=0.2 connection probability), each neuron has 40x fewer synapses,
    so the aggregate synaptic drive is 40x weaker -- empirically, that network never
    spikes at all (mean subthreshold V sits ~6 mV below threshold, no spikes in 2s of
    simulated time). A conductance scale factor of `model.DEV_CONDUCTANCE_SCALE` was found
    by a small manual search (rate vs. scale) to bring the dev network's mean firing
    rates close to the paper's own reported values (~1 spk/s E, ~3.6 spk/s I) --
    this is a documented, deliberately-tuned compensation, not the literal SOM
    parameters; `--full` uses the literal, unscaled conductances.

    This helper is duplicated (not shared) with `experiment4_voltage_clamp.py`'s own
    `_load_config` -- both are ~15 lines and consume the same config file, but the
    voltage-clamp variant also needs to normalize the `voltage_clamp` block that this
    one ignores. Factor into a shared module only if a third consumer appears.
    """
    raw = yaml.safe_load(path.read_text())
    sim = raw["simulation"]

    if use_full:
        pop_sizes = raw["population_sizes"]
        synapse = raw["synapse"]
        duration_s = sim["full"]["duration_s"]
    else:
        dev = sim["dev"]
        pop_sizes = {"N_E": dev["N_E"], "N_I": dev["N_I"], "N_X": dev["N_X"]}
        duration_s = dev["duration_s"]
        g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
        synapse = {
            **raw["synapse"],
            **{k: raw["synapse"][k] * model.DEV_CONDUCTANCE_SCALE for k in g_keys},
        }
        print(
            f"  [dev mode: scaling synaptic conductances x{model.DEV_CONDUCTANCE_SCALE} to "
            f"compensate for the {pop_sizes['N_E']}-vs-4000 network-size mismatch -- see _load_config docstring]"
        )

    config = {
        **raw,
        "population_sizes": pop_sizes,
        "synapse": synapse,
        "simulation": {**sim, "seed": seed if seed is not None else sim["seed"]},
    }
    input_p = 1.0 if reservoir else None
    return config, duration_s, input_p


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
    result: model.CobaNetworkResult, duration_s: float, out_path: Path, max_per_population: int = 60, title_suffix: str = ""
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
    result: model.CobaNetworkResult,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/coba_network.yaml"))
    parser.add_argument(
        "--full", action="store_true",
        help="use the paper-exact settings (N_E=4000 etc., 50s) -- not practically runnable here, see module docstring",
    )
    parser.add_argument("--out", type=Path, default=None, help="defaults to results/experiment3/{input-source}")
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
    parser.add_argument(
        "--input-source", choices=["random", "nmnist", "dvsgesture"], default="random",
        help="drive the X population with real event-camera data instead of synthetic Poisson input. Requires the `datasets` extra.",
    )
    parser.add_argument(
        "--channel-mapping", choices=["pool", "native"], default="pool",
        help="'pool': dataset channels spatially pooled down to config N_X (default). 'native': N_X overridden to the dataset's raw channel count.",
    )
    parser.add_argument(
        "--rate-mode", choices=["normalize", "native"], default="normalize",
        help="'normalize': thin real events toward the config's target external rate (default). 'native': use real event rates as-is.",
    )
    parser.add_argument(
        "--duration-mode", choices=["concatenate", "truncate"], default="concatenate",
        help="'concatenate': chain dataset samples to fill the simulation duration (default). 'truncate': shorten the simulation to one sample's native duration.",
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data"), help="where tonic caches/reads dataset files")
    args = parser.parse_args()

    config, duration_s, input_p = _load_config(
        args.config, use_full=args.full, seed=args.seed, reservoir=args.reservoir
    )
    rng = np.random.default_rng(config["simulation"]["seed"])
    suffix = "_reservoir" if args.reservoir else ""
    title_suffix = " [reservoir]" if args.reservoir else ""

    external_activity = None
    if args.input_source != "random":
        print(f"Loading {args.input_source} dataset input (channel_mapping={args.channel_mapping}, rate_mode={args.rate_mode}, duration_mode={args.duration_mode})...")
        external_activity, n_x_actual, actual_duration_ms = _dataset_input.build_external_activity(
            input_source=args.input_source,
            dataset_root=str(args.dataset_root),
            n_x_config=config["population_sizes"]["N_X"],
            channel_mapping=args.channel_mapping,
            rate_mode=args.rate_mode,
            duration_mode=args.duration_mode,
            target_rate_hz=config["external_input"]["rate_hz"],
            target_duration_ms=duration_s * 1000.0,
            dt_ms=config["integration"]["dt_ms"],
            seed=config["simulation"]["seed"],
        )
        config["population_sizes"]["N_X"] = n_x_actual
        duration_s = actual_duration_ms / 1000.0
        print(f"  N_X={n_x_actual}, duration={duration_s:.3f}s")

    args.out = args.out or Path(f"results/experiment3/{args.input_source}")
    args.out.mkdir(parents=True, exist_ok=True)

    # `net_reservoir`, if built below, is reused for the actual run further down
    # (`model.simulate(..., net=net_reservoir)`) instead of building an equivalent
    # network a second time -- see `print_reservoir_input_drive_diagnostic`'s
    # docstring. Its mean/variance-preservation explanation:
    # the input-weight rescale in build_network preserves the *mean* aggregate input
    # drive per neuron when density changes, but NOT its variance -- for i.i.d.
    # per-synapse weights, variance scales with sum(g_i^2), which for a fixed mean
    # falls *with* density (more, weaker synapses -> more averaging -> smaller
    # fluctuations). At dev scale, where model.DEV_CONDUCTANCE_SCALE already sits at
    # a delicately-tuned point (mean subthreshold drive, spiking only via large
    # fluctuations -- see that constant's docstring), this variance drop can be
    # enough to silence the network even though the mean drive is unchanged --
    # printed explicitly so a near-zero rate below isn't mysterious.
    net_reservoir = (
        print_reservoir_input_drive_diagnostic(config, rng, input_p) if args.reservoir else None
    )

    t_start = time.time()

    pop = config["population_sizes"]
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(
        f"Panel A-B [{mode}]: network simulation "
        f"(N_E={pop['N_E']}, N_I={pop['N_I']}, N_X={pop['N_X']}, duration={duration_s}s)"
    )
    result = model.simulate(
        config, duration_s=duration_s, rng=rng, input_p=input_p, net=net_reservoir,
        external_activity=external_activity,
    )
    rate_e = float(np.mean([len(s) for s in result.spikes_e])) / duration_s
    rate_i = float(np.mean([len(s) for s in result.spikes_i])) / duration_s
    print(f"  mean rate: E={rate_e:.2f} spk/s (paper: ~1), I={rate_i:.2f} spk/s (paper: ~3.6)")

    _plot_panel_a(result, duration_s, out_path=args.out / f"fig3A_raster_and_rates{suffix}.png", title_suffix=title_suffix)
    _plot_panel_b(
        result, config, duration_s, rng,
        out_path=args.out / f"fig3B_correlation_histogram{suffix}.png", title_suffix=title_suffix,
    )

    print(f"Done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
