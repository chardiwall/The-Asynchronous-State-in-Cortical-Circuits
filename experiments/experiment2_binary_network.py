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


def _sweep_panel_c(config: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        r_reps, c_reps = [], []
        for _ in range(n_repeats):
            result = model.simulate(
                N=N, n_tau=n_tau, config=config, rng=rng, sampling_rate="instantaneous", input_p=input_p
            )
            r_reps.append(_population_averaged_correlation(result.states_e, rng))
            c_reps.append(_population_averaged_correlation(_current_traces(result, "E", config), rng))
        r_mean, c_mean = float(np.mean(r_reps)), float(np.mean(c_reps))
        r_values.append(r_mean)
        c_values.append(c_mean)
        if N == N_values[-1]:
            pr_at_largest_N = dimensionality.participation_ratio(result.states_e)
        print(f"  N={N:5d}   r={r_mean:.4f}   c={c_mean:.4f}")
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


def _plot_panel_g(config: dict, rng: np.random.Generator, out_path: Path, n_pairs: int = 300) -> None:
    N = config["_run"]["N_values"][-1]
    n_tau = max(config["_run"]["n_tau"], 1000)
    input_p = config["_run"]["input_p"]
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(f"Panel G [{mode}]: correlation histogram (N={N}, n_tau={n_tau}, {n_pairs} EE pairs)")
    result = model.simulate(N=N, n_tau=n_tau, config=config, rng=rng, sampling_rate="instantaneous", input_p=input_p)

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


def _plot_panel_d(config: dict, rng: np.random.Generator, out_path: Path) -> None:
    N_values = config["_run"]["N_values"]
    N_small, N_large = N_values[0], N_values[-1]
    n_tau = config["_run"]["n_tau"]
    input_p = config["_run"]["input_p"]
    mode = "reservoir (dense input)" if input_p is not None else "default"
    print(f"Panel D [{mode}]: population tracking (N={N_small} vs N={N_large}, lagged sampling)")

    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    for ax, N in zip(axes, (N_small, N_large)):
        result = model.simulate(N=N, n_tau=n_tau, config=config, rng=rng, sampling_rate="lagged", input_p=input_p)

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
    parser.add_argument("--out", type=Path, default=Path("results/experiment2"))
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
    args = parser.parse_args()

    config = _load_config(args.config, use_full=args.full, seed=args.seed, reservoir=args.reservoir)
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

    N, r, c = _sweep_panel_c(config, rng)
    _plot_panel_c(N, r, c, out_path=args.out / f"fig2C_correlation_vs_N{suffix}.png", title_suffix=title_suffix)

    _plot_panel_g(config, rng, out_path=args.out / f"fig2G_correlation_histogram{suffix}.png")

    _plot_panel_d(config, rng, out_path=args.out / f"fig2D_population_tracking{suffix}.png")

    print(f"Done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
