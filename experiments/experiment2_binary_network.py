"""CLI entry point for Experiment 2: binary recurrent network simulation (Fig. 2 in
the paper).

    python experiments/experiment2_binary_network.py [--config configs/experiment2_binary_network.yaml] [--full]

Objective: test whether decorrelation can emerge spontaneously from network dynamics
(rather than being hand-tuned), by showing that E and I population activity
dynamically "track" each other with a small lag, producing near-zero mean firing
correlation (r-bar) that scales as 1/N.

Produces three PNGs in `--out` (default `results/experiment2/`):
  - fig2C_correlation_vs_N.png : population-averaged firing correlation `r` (open
    squares) and total current correlation `c` (filled squares) vs. network size N,
    log-log, with 1/sqrt(N) and 1/N reference lines -- the paper's headline result for
    this network: both decay with N (c ~ 1/sqrt(N), r ~ 1/N, so the gap between them
    widens at large N), i.e. the network becomes asynchronous as it grows (Fig. 2C).
  - fig2G_correlation_histogram.png : histogram of pairwise EE firing correlations at
    one (large, within budget) N, illustrating the "wide distribution" point (SOM:
    sigma_r >> mean(r)) (Fig. 2G).
  - fig2D_population_tracking.png : z-scored instantaneous population-averaged
    activity of the E, I, X populations at a small and a large N, illustrating that
    E/I tracking of the external drive improves with N (Fig. 2D).

By default runs at the config's short `dev` settings (network sizes up to N=1024;
panel C/G additionally floor n_tau at 1000 -- see `_sweep_panel_c` -- for a readable
correlation-vs-N trend): roughly 60-70s total (the participation-ratio eigendecomposition
at the largest N is the bulk of that). Pass `--full` for the paper-exact settings
(N up to 8192, n_tau=200,000, 50 repeats/point) -- this is *not* feasible to actually
complete in this repo's plain-NumPy backend (see README "Implementation backend"): at
N=8192 alone that's ~5*10^11 elementary updates. `--full` is provided for parameter
fidelity/documentation, not as something to wait for.

Even at the dev floor of n_tau=1000, the correlation-vs-N trend in panel C is directionally
correct but visibly noisier than a clean power law -- the correlation *estimate* itself
carries sampling noise of order 1/sqrt(n_tau) that only shrinks with more samples (i.e.
a much longer run), not with N.

Known gaps vs. the full paper figure (documented here rather than silently skipped):
  - Fig. 2C's "current components" (c_EE, c_II, c_EI decomposition, eq. 32-33 in the
    SOM) are not plotted, only the total current correlation `c` -- the component
    decomposition needs separate per-source-population current traces, which is a
    larger addition than fits this pass.
  - Fig. 2E (current-component cross-correlograms, EI-lag analysis) is not
    reproduced at all -- same reason, plus it needs lagged-sampling current traces.

`--reservoir` replaces the input pathway (X->E, X->I) with a dense, ESN-style
`W_in`-equivalent (every X neuron connects to every E/I neuron) instead of the
paper's own sparse (p=0.2), population-structured input projection -- the recurrent
E-E/E-I/I-E/I-I network is completely untouched (same connectivity probability, same
weights, same neuron dynamics). Per-synapse input weight is rescaled so the
*aggregate* expected input drive per neuron is unchanged; see
`asyncstate.models.binary_network.build_connectivity`'s docstring for the full
rationale (short version: dense input wiring means every neuron
shares 100% of its input instead of 20%, which is the single most
input-correlation-adversarial condition this framework can construct while leaving
the paper's own decorrelation mechanism untouched -- see also
`scripts/explain_reservoir.py` for a detailed, side-by-side walkthrough).
Output filenames get a `_reservoir` suffix so running the script once with and once
without the flag (into the same `--out`) leaves both sets of PNGs side by side for
direct comparison.

`--input-source {random, nmnist, dvsgesture}` (default `random`) replaces the X
population's drive with real event-camera data, same as Experiments 3/4 -- see
EXPERIMENTS.md for the full narrative. Only `--channel-mapping pool` is supported
here (the CLI rejects `native`): this model's binary network structurally couples
N_E=N_I=N_X=N (the paper's actual symmetric 3N construction, SOM p.18), so an
independently-sized N_X isn't representable without deviating from the paper's
model -- Experiments 3/4's `coba_network` already takes independent N_E/N_I/N_X and
support both modes. A fresh dataset draw is built per N-sweep point (N_X must match
whichever N that point uses). Requires the `datasets` extra installed. Output PNGs
land in a subdirectory per input source: `--out` defaults to
`results/experiment2/{input-source}`.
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

from asyncstate.metrics import correlation, dimensionality
from asyncstate.models import binary_network as model

import _dataset_input


def _build_dataset_external_activity(
    args: argparse.Namespace, config: dict, N: int, n_tau: int
) -> tuple[np.ndarray | None, int]:
    """Build a dataset-driven `external_activity` array sized for this specific
    (N, n_tau) sweep point, or `(None, n_tau)` unchanged for `--input-source random`.

    `binary_network.simulate`'s duration is controlled by `n_tau` (not seconds
    directly, unlike `coba_network`) -- `n_steps = n_tau*3*N`, `dt_ms = tau_ms/(3N)`.
    When `--duration-mode truncate` returns a shorter actual duration than
    requested, `n_tau` is adjusted down to the nearest whole value to match, and the
    array is trimmed/zero-padded to exactly `n_tau_actual*3*N` steps to reconcile two
    independent roundings (`dataset_spikes.bin_spike_times`'s own
    `round(duration/dt)` vs. this function's `round(duration/tau_ms)`).

    `m_X` (the per-elementary-step Bernoulli-presence probability the paper's own
    scheme uses) is converted to an equivalent target rate in Hz
    (`m_X * 1000 / dt_ms`) for `--rate-mode normalize`'s thinning target -- the
    principled definition matching what the paper's own `m_X` implies at this `dt`.
    """
    if args.input_source == "random":
        return None, n_tau

    tau_ms = config["architecture"]["tau_ms"]
    dt_ms = tau_ms / (3 * N)
    m_X = config["architecture"]["m_X"]
    target_rate_hz = m_X * 1000.0 / dt_ms
    target_duration_ms = n_tau * tau_ms

    external_activity, _n_x_actual, actual_duration_ms = _dataset_input.build_external_activity(
        input_source=args.input_source,
        dataset_root=str(args.dataset_root),
        n_x_config=N,
        channel_mapping="pool",
        rate_mode=args.rate_mode,
        duration_mode=args.duration_mode,
        target_rate_hz=target_rate_hz,
        target_duration_ms=target_duration_ms,
        dt_ms=dt_ms,
        seed=config["simulation"]["seed"],
    )

    n_tau_actual = max(1, round(actual_duration_ms / tau_ms))
    n_steps_needed = n_tau_actual * 3 * N
    if external_activity.shape[0] > n_steps_needed:
        external_activity = external_activity[:n_steps_needed]
    elif external_activity.shape[0] < n_steps_needed:
        pad = np.zeros((n_steps_needed - external_activity.shape[0], N), dtype=bool)
        external_activity = np.vstack([external_activity, pad])

    return external_activity, n_tau_actual


def _load_config(path: Path, use_full: bool, seed: int | None, reservoir: bool) -> dict:
    """Load the YAML config and normalize the dev/full split (network sizes,
    n_tau, repeat count) into flat values the sweep functions below use directly --
    mirrors `experiment1_pairwise_correlation.py`'s `simulation.{dev,full}.length_s`
    normalization."""
    raw = yaml.safe_load(path.read_text())
    key = "full" if use_full else "dev"
    sim = raw["simulation"]
    config = {
        **raw,
        "simulation": {**sim, "seed": seed if seed is not None else sim["seed"]},
        "_run": {
            "N_values": raw["network_sizes"][key]["N"],
            "n_tau": sim[key]["n_tau"],
            "n_repeats": sim[key].get("n_repeats", sim[key].get("n_repeats_fig2c", 1)),
            "input_p": 1.0 if reservoir else None,
        },
    }
    return config


def _population_averaged_correlation(
    matrix: np.ndarray, rng: np.random.Generator, max_pairs: int = 200
) -> float:
    """Mean |pairwise correlation coefficient| over up to `max_pairs` distinct random
    column pairs of `matrix` (n_samples, N) -- used for both firing correlation (raw
    binary states) and current correlation (reconstructed current traces). Absolute
    value because the population-averaged correlation is used here purely as a
    magnitude to compare against the 1/sqrt(N)/1/N scaling reference lines on a log
    plot; pairs with a zero-variance column (a neuron that never changed state in the
    recorded samples) are skipped rather than producing a NaN.
    """
    n_samples, N = matrix.shape
    max_possible_pairs = N * (N - 1) // 2
    n_pairs = min(max_pairs, max_possible_pairs)

    corrs = []
    seen = set()
    attempts = 0
    while len(corrs) < n_pairs and attempts < 20 * n_pairs:
        attempts += 1
        i, j = rng.integers(0, N, size=2)
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = matrix[:, i], matrix[:, j]
        if a.std() == 0 or b.std() == 0:
            continue
        corrs.append(correlation.correlation_coefficient(a, b))

    return float(np.mean(np.abs(corrs))) if corrs else 0.0


def _current_traces(result: model.BinaryNetworkResult, post: str, config: dict) -> np.ndarray:
    """Reconstruct the total input current to every neuron in population `post`
    ('E' or 'I') at every recorded sample (SOM eq. 7-8), from the raw states and the
    connectivity `simulate` now returns alongside them. Shape (n_samples, N)."""
    theta = config["architecture"]["theta"]
    J = result.connectivity
    h = -theta
    h = h + result.states_e @ J[(post, "E")].T
    h = h + result.states_i @ J[(post, "I")].T
    h = h + result.states_x @ J[(post, "X")].T
    return h


def _sweep_panel_c(config: dict, rng: np.random.Generator, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N_values = config["_run"]["N_values"]
    # The config's raw `dev` n_tau (200) is tuned for fast unit tests, not for a
    # readable plot: with only ~200 samples, the correlation *estimate* itself has
    # sampling noise of order 1/sqrt(200)~0.07, comparable to or larger than the true
    # signal being measured (especially r, whose true value is expected to shrink like
    # 1/N). Floor it at 1000 here so the N-scaling trend is visible without paying for
    # a full paper-length run; `--full`'s n_tau (200,000) is unaffected by this floor.
    n_tau = max(config["_run"]["n_tau"], 1000)
    n_repeats = config["_run"]["n_repeats"]
    input_p = config["_run"]["input_p"]

    r_values, c_values = [], []
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(f"Panel C [{mode}]: correlation vs. N (n_tau={n_tau}, {n_repeats} repeat(s)/point)")
    pr_at_largest_N = None
    for N in N_values:
        external_activity, n_tau_point = _build_dataset_external_activity(args, config, N, n_tau)
        r_reps, c_reps = [], []
        for _ in range(n_repeats):
            result = model.simulate(
                N=N, n_tau=n_tau_point, config=config, rng=rng, sampling_rate="instantaneous", input_p=input_p,
                external_activity=external_activity,
            )
            r_reps.append(_population_averaged_correlation(result.states_e, rng))
            c_reps.append(_population_averaged_correlation(_current_traces(result, "E", config), rng))
        r_mean, c_mean = float(np.mean(r_reps)), float(np.mean(c_reps))
        r_values.append(r_mean)
        c_values.append(c_mean)
        if N == N_values[-1]:
            pr_at_largest_N = dimensionality.participation_ratio(result.states_e)
        silent_warning = ""
        if result.states_e.std(axis=0).max() == 0.0:
            # r=0.0 here means "no non-degenerate pairs found", not "decorrelation
            # measured" -- with --input-source set, this is the network falling
            # silent because the real dataset's channel density (fixed) can't keep
            # up with m_X's implied per-bin rate (which scales *up* with N, since
            # dt=tau/(3N) shrinks) -- see EXPERIMENTS.md's --input-source section.
            # Not a bug and not fabricated data: the pooled channels just don't have
            # enough real events at this N to drive the network at all.
            silent_warning = "  [network silent -- r/c are not meaningful here, see EXPERIMENTS.md]"
        print(f"  N={N:5d}   r={r_mean:.4f}   c={c_mean:.4f}{silent_warning}")
    print(
        f"  participation ratio at N={N_values[-1]}: {pr_at_largest_N:.1f} "
        f"(out of a max of {N_values[-1]}; higher = less redundant/more reservoir-like)"
    )
    return np.asarray(N_values, dtype=float), np.asarray(r_values), np.asarray(c_values)


def _plot_panel_c(N: np.ndarray, r: np.ndarray, c: np.ndarray, out_path: Path, title_suffix: str = "") -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.loglog(N, c, "s-", color="black", mfc="black", label="c (total current)")
    ax.loglog(N, r, "s-", color="black", mfc="white", label="r (firing)")

    # Reference power-law lines, anchored to the data at the smallest N so the *slope*
    # is comparable even though the absolute prefactor isn't derived from the theory
    # here (see module docstring).
    ref_sqrt = c[0] * np.sqrt(N[0] / N)
    ref_lin = r[0] * (N[0] / N)
    ax.loglog(N, ref_sqrt, "--", color="0.6", lw=1, label=r"$1/\sqrt{N}$")
    ax.loglog(N, ref_lin, ":", color="0.6", lw=1, label=r"$1/N$")

    ax.set_xlabel("Network size N")
    ax.set_ylabel("Correlation")
    ax.set_title(f"Fig. 2C{title_suffix}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _plot_panel_g(
    config: dict, rng: np.random.Generator, args: argparse.Namespace, out_path: Path, n_pairs: int = 300
) -> None:
    N = config["_run"]["N_values"][-1]
    n_tau = max(config["_run"]["n_tau"], 1000)
    input_p = config["_run"]["input_p"]
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(f"Panel G [{mode}]: correlation histogram (N={N}, n_tau={n_tau}, {n_pairs} EE pairs)")
    external_activity, n_tau = _build_dataset_external_activity(args, config, N, n_tau)
    result = model.simulate(
        N=N, n_tau=n_tau, config=config, rng=rng, sampling_rate="instantaneous", input_p=input_p,
        external_activity=external_activity,
    )

    matrix = result.states_e
    n_samples, N_actual = matrix.shape
    max_possible_pairs = N_actual * (N_actual - 1) // 2
    n_pairs = min(n_pairs, max_possible_pairs)
    corrs = []
    seen = set()
    attempts = 0
    while len(corrs) < n_pairs and attempts < 20 * n_pairs:
        attempts += 1
        i, j = rng.integers(0, N_actual, size=2)
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = matrix[:, i], matrix[:, j]
        if a.std() == 0 or b.std() == 0:
            continue
        corrs.append(correlation.correlation_coefficient(a, b))
    corrs = np.asarray(corrs)
    print(f"  mean r = {corrs.mean():+.4f}   std r = {corrs.std():.4f}  (n={len(corrs)} pairs)")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.hist(corrs, bins=30, color="0.5", edgecolor="black")
    ax.axvline(corrs.mean(), color="black", lw=1.5, label=f"mean = {corrs.mean():+.3f}")
    ax.axvline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set_xlabel("Firing correlation r (EE pairs)")
    ax.set_ylabel("Count")
    mode_suffix = " [reservoir]" if input_p is not None else ""
    ax.set_title(f"Fig. 2G (N={N}){mode_suffix}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _plot_panel_d(config: dict, rng: np.random.Generator, args: argparse.Namespace, out_path: Path) -> None:
    N_values = config["_run"]["N_values"]
    N_small, N_large = N_values[0], N_values[-1]
    n_tau = config["_run"]["n_tau"]
    input_p = config["_run"]["input_p"]
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(f"Panel D [{mode}]: population tracking (N={N_small} vs N={N_large}, lagged sampling)")

    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    for ax, N in zip(axes, (N_small, N_large)):
        external_activity, n_tau_point = _build_dataset_external_activity(args, config, N, n_tau)
        result = model.simulate(
            N=N, n_tau=n_tau_point, config=config, rng=rng, sampling_rate="lagged", input_p=input_p,
            external_activity=external_activity,
        )

        # discard the first ~1% of samples: the network starts from an all-zero state,
        # and that startup transient dominates the z-score (computed over the whole
        # trace) if left in, dwarfing the steady-state fluctuations being illustrated.
        burn_in = max(1, len(result.sample_times_tau) // 100)

        def z_score(states: np.ndarray) -> np.ndarray:
            m = states[burn_in:].mean(axis=1)
            std = m.std()
            return (m - m.mean()) / std if std > 0 else m - m.mean()

        t = result.sample_times_tau[burn_in:]
        ax.plot(t, z_score(result.states_e), color="tab:green", lw=0.8, label="E")
        ax.plot(t, z_score(result.states_i), color="tab:red", lw=0.8, label="I")
        ax.plot(t, z_score(result.states_x), color="black", lw=0.8, label="X")
        ax.set_ylabel(f"z-score\n(N={N})")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel(r"time ($\tau$)")
    mode_suffix = " [reservoir]" if input_p is not None else ""
    axes[0].set_title(f"Fig. 2D: population activity tracking{mode_suffix}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment2_binary_network.yaml"))
    parser.add_argument(
        "--full", action="store_true",
        help="use the paper-exact settings (N up to 8192, n_tau=200,000) -- not practically runnable here, see module docstring",
    )
    parser.add_argument("--out", type=Path, default=None, help="defaults to results/experiment2/{input-source}")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--reservoir", action="store_true",
        help=(
            "replace the input pathway (X->E, X->I) with a dense, ESN-style W_in "
            "instead of the paper's sparse structured input projection -- the "
            "recurrent E/I network is untouched. See module docstring / "
            "scripts/explain_reservoir.py for details."
        ),
    )
    parser.add_argument(
        "--input-source", choices=["random", "nmnist", "dvsgesture"], default="random",
        help="drive the X population with real event-camera data instead of synthetic Bernoulli input. Requires the `datasets` extra.",
    )
    parser.add_argument(
        "--channel-mapping", choices=["pool", "native"], default="pool",
        help="only 'pool' is supported here (default) -- see module docstring for why 'native' is rejected.",
    )
    parser.add_argument(
        "--rate-mode", choices=["normalize", "native"], default="normalize",
        help="'normalize': thin real events toward an m_X-equivalent target rate (default). 'native': use real event rates as-is.",
    )
    parser.add_argument(
        "--duration-mode", choices=["concatenate", "truncate"], default="concatenate",
        help="'concatenate': chain dataset samples to fill n_tau (default). 'truncate': shorten n_tau to one sample's native duration.",
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data"), help="where tonic caches/reads dataset files")
    args = parser.parse_args()

    if args.channel_mapping == "native":
        raise SystemExit(
            "--channel-mapping native is not supported by experiment2_binary_network.py: "
            "this model's binary network structurally couples N_E=N_I=N_X=N (the paper's "
            "actual symmetric 3N construction, SOM p.18), so N_X can't be independently "
            "overridden without deviating from the paper's model. Use "
            "experiment3_spiking_network.py or experiment4_voltage_clamp.py instead, "
            "which take independent N_E/N_I/N_X."
        )

    config = _load_config(args.config, use_full=args.full, seed=args.seed, reservoir=args.reservoir)
    args.out = args.out or Path(f"results/experiment2/{args.input_source}")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["simulation"]["seed"])
    suffix = "_reservoir" if args.reservoir else ""
    title_suffix = " [reservoir]" if args.reservoir else ""

    if args.reservoir:
        p = config["architecture"]["p"]
        print(
            f"Reservoir mode: input connectivity density {p:g} -> 1.0 "
            f"(shared-input fraction {p:g} -> 1.0, the maximal/most adversarial "
            "condition for the decorrelation mechanism -- see module docstring)."
        )

    t_start = time.time()

    N, r, c = _sweep_panel_c(config, rng, args)
    _plot_panel_c(N, r, c, out_path=args.out / f"fig2C_correlation_vs_N{suffix}.png", title_suffix=title_suffix)

    _plot_panel_g(config, rng, args, out_path=args.out / f"fig2G_correlation_histogram{suffix}.png")

    _plot_panel_d(config, rng, args, out_path=args.out / f"fig2D_population_tracking{suffix}.png")

    print(f"Done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
