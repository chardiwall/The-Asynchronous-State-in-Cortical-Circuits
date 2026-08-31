"""CLI entry point for Experiment 4: voltage-clamp/holding-potential manipulation,
directly testing the EPSP/IPSP cancellation mechanism (Fig. 3C, D in the paper).

    python experiments/experiment4_voltage_clamp.py [--config configs/coba_network.yaml] [--full]

Objective: in the same spiking network as Experiment 3, disable spiking and inject
constant current into cell pairs at different holding potentials to isolate the EPSP
and IPSP components of membrane-potential correlation near their respective reversal
potentials -- directly testing the theory's cancellation mechanism (correlated EPSPs
and correlated IPSPs are each individually large and positive, but combine to cancel).

Note: this script and `experiment3_spiking_network.py` are two different *modes*
(voltage-clamp vs. spiking) of the same underlying network model
(`asyncstate.models.coba_network`) and share the same config file,
`configs/coba_network.yaml` -- it's genuinely one network, so the model and config
aren't split between the two experiments. See EXPERIMENTS.md for the full narrative.

Produces two PNGs in `--out` (default `results/experiment4/`):
  - fig3D_ccg_peak_vs_holding_potential.png : peak membrane-potential CCG height vs.
    holding potential, from the voltage-clamp sweep (Fig. 3D).
  - fig3C_membrane_ccg_examples.png : the membrane-potential CCG itself at three of
    those holding potentials -- near the I reversal (isolates EPSPs), near the E
    reversal (isolates IPSPs), and at rest (Vm-Vm, no current isolation) (Fig. 3C).

By default runs at the config's `dev` scale (N_E=100, N_I=25, N_X=100) with a reduced
5-point holding-potential grid and a 1 s voltage-clamp duration (vs. the paper's 50 s):
roughly 20-30s total. `--full` uses the paper-exact population sizes, duration (50 s),
full 9-point holding-potential grid, and n_pairs_default=450 -- this is *not* feasible
to actually complete in this repo's plain-NumPy backend at that scale (see README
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

`--reservoir` replaces the input pathway (X->E, X->I) with a dense, ESN-style W_in
-equivalent, same as Experiment 3 -- see that script's docstring for the full
rationale. Panels C/D are unaffected by the dev-scale silencing fragility documented
there (the voltage-clamp variant disables spiking network-wide, so there is no
threshold-crossing dynamic to be fluctuation-starved -- the E-X/I-X weight change
alone doesn't prevent a sensible passive/subthreshold response) and show comparable
CCG magnitudes to the default run. Output filenames get a `_reservoir` suffix.

`--input-source {random, nmnist, dvsgesture}` (default `random`), same as Experiment
3 -- see that script's docstring and EXPERIMENTS.md for the full narrative. Built
*once* per run (using `voltage_clamp.duration_s`) and reused identically across every
holding-potential point in the sweep, rather than redrawn per point -- so the sweep
compares the cancellation mechanism's response to one fixed real stimulus at
different holding potentials, isolating holding potential as the only varying
condition (matching how each holding-potential point already reuses the same
`--reservoir` connectivity draw pattern, just extended to the input content too).
Requires the `datasets` extra installed. Output PNGs land in a subdirectory per
input source: `--out` defaults to `results/experiment4/{input-source}`.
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

from asyncstate.metrics import ccg as ccg_module
from asyncstate.models import coba_network as model

import _dataset_input
from _reservoir_diagnostics import print_reservoir_input_drive_diagnostic


def _load_config(
    path: Path, use_full: bool, seed: int | None, reservoir: bool
) -> tuple[dict, int, float | None]:
    """Load the YAML config and normalize the dev/full split (population sizes,
    voltage-clamp duration/pair count/holding-potential grid) into the flat shape the
    model functions expect. Duplicated (not shared) with
    `experiment3_spiking_network.py`'s own `_load_config` -- see that script's
    docstring for why.
    """
    raw = yaml.safe_load(path.read_text())
    sim = raw["simulation"]

    if use_full:
        pop_sizes = raw["population_sizes"]
        synapse = raw["synapse"]
        vc_duration_s = raw["voltage_clamp"]["duration_s"]
        n_pairs = raw["voltage_clamp"]["n_pairs_default"]
        holding_potentials = raw["voltage_clamp"]["target_holding_potentials_mV"]
    else:
        dev = sim["dev"]
        pop_sizes = {"N_E": dev["N_E"], "N_I": dev["N_I"], "N_X": dev["N_X"]}
        vc_duration_s = 1.0
        n_pairs = min(30, dev["N_E"])
        holding_potentials = [-80.0, -70.0, -50.0, -30.0, 0.0]
        g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
        synapse = {
            **raw["synapse"],
            **{k: raw["synapse"][k] * model.DEV_CONDUCTANCE_SCALE for k in g_keys},
        }
        print(
            f"  [dev mode: scaling synaptic conductances x{model.DEV_CONDUCTANCE_SCALE} to "
            f"compensate for the {pop_sizes['N_E']}-vs-4000 network-size mismatch -- "
            "see experiment3_spiking_network.py's _load_config docstring; voltage-clamp "
            "panels don't strictly need this rescale (no spiking threshold to clear), "
            "but it's applied here too so the network matches Experiment 3's dev config]"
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
    return config, n_pairs, input_p


def _voltage_ccg(v_i: np.ndarray, v_j: np.ndarray, dt_ms: float, max_lag_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Cross-covariance of two mean-subtracted continuous voltage traces as a function
    of lag -- a different *normalization* from `asyncstate.metrics.ccg.ccg` (which is
    rate-normalized for binary spike trains, vs. this taking each lag's own mean), but
    the same sliding-lag-window mechanics, via `ccg_module.lagged_products`.
    """
    a = v_i - v_i.mean()
    b = v_j - v_j.mean()
    lags, products = ccg_module.lagged_products(a, b, dt_ms, max_lag_ms)
    values = np.array([prod.mean() for prod in products])
    return lags, values


def _average_voltage_ccg(vc_result: model.CobaNetworkResult, dt_ms: float, max_lag_ms: float) -> tuple[np.ndarray, np.ndarray]:
    V = vc_result.recorded_v["E"]
    pairs = vc_result.recorded_v["pairs"]
    lags = None
    accum = None
    for i, j in pairs:
        lags, values = _voltage_ccg(V[:, i], V[:, j], dt_ms, max_lag_ms)
        accum = values if accum is None else accum + values
    return lags, accum / len(pairs)


def _sweep_voltage_clamp(
    config: dict,
    rng: np.random.Generator,
    n_pairs: int,
    input_p: float | None = None,
    external_activity: np.ndarray | None = None,
) -> tuple[list[float], np.ndarray, dict[float, tuple[np.ndarray, np.ndarray]]]:
    """`external_activity`, if given, is reused identically for every holding
    -potential point in the sweep (built once by the caller) -- see module docstring
    for why."""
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
            config, i_app_nA=float(i_app), n_pairs=n_pairs, rng=rng, input_p=input_p,
            external_activity=external_activity,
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
    parser.add_argument("--config", type=Path, default=Path("configs/coba_network.yaml"))
    parser.add_argument(
        "--full", action="store_true",
        help="use the paper-exact settings (N_E=4000 etc., 50s, 9-point holding-potential grid) -- not practically runnable here, see module docstring",
    )
    parser.add_argument("--out", type=Path, default=None, help="defaults to results/experiment4/{input-source}")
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
        help="'concatenate': chain dataset samples to fill the voltage-clamp duration (default). 'truncate': shorten it to one sample's native duration.",
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data"), help="where tonic caches/reads dataset files")
    args = parser.parse_args()

    config, n_pairs, input_p = _load_config(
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
            target_duration_ms=config["voltage_clamp"]["duration_s"] * 1000.0,
            dt_ms=config["integration"]["dt_ms"],
            seed=config["simulation"]["seed"],
        )
        config["population_sizes"]["N_X"] = n_x_actual
        config["voltage_clamp"]["duration_s"] = actual_duration_ms / 1000.0
        print(f"  N_X={n_x_actual}, duration={config['voltage_clamp']['duration_s']:.3f}s")

    args.out = args.out or Path(f"results/experiment4/{args.input_source}")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.reservoir:
        # The returned network isn't reused here (unlike experiment3_spiking_network.py):
        # `_sweep_voltage_clamp` below builds a fresh network per holding-potential point
        # via `model.simulate_voltage_clamp`, by design (each point is an independent
        # random realization) -- there's no single "the run" network to substitute in.
        print_reservoir_input_drive_diagnostic(config, rng, input_p)

    t_start = time.time()

    holding_potentials, peak_heights, traces_by_potential = _sweep_voltage_clamp(
        config, rng, n_pairs, input_p=input_p, external_activity=external_activity
    )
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
