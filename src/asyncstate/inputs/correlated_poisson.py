"""Correlated Poisson spike-train generation (SOM p.19-20, section 2.1.2).

Two constructions are used in the paper for Fig. 1's feed-forward inputs:

1. **Mother-train method** (Fig. 1C, E, F -- `r_in` swept at fixed shared fraction
   p=0.2): generate a mother Poisson train of rate `nu / r_in`; each child train is an
   independent thinning of the mother train (keep each spike with probability `r_in`);
   finally, jitter every spike in each child train by an independent draw from a
   two-sided exponential distribution (zero mean, time constant 5 ms). The result is a
   set of marginally-Poisson trains at rate `nu`, pairwise correlated with an
   approximately exponential cross-correlogram of width 10 ms and area `r_in`.
2. **Literal shared inputs** (Fig. 1B -- shared fraction `p` swept): a fraction `p` of
   each post-synaptic cell's `NE` independent-Poisson inputs are the exact same spike
   trains, shared between the two post-synaptic cells; the rest are independent.
"""
from __future__ import annotations

import numpy as np


def _homogeneous_poisson(rate_hz: float, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """A single homogeneous Poisson spike train (spike times in seconds, sorted)."""
    if rate_hz <= 0:
        return np.array([])
    # Oversample the expected count for a safety margin, then trim to duration_s.
    expected_n = rate_hz * duration_s
    n_draw = int(expected_n + 10 * np.sqrt(max(expected_n, 1.0)) + 10)
    isis = rng.exponential(scale=1.0 / rate_hz, size=n_draw)
    times = np.cumsum(isis)
    while times[-1] < duration_s:
        more = rng.exponential(scale=1.0 / rate_hz, size=n_draw)
        times = np.concatenate([times, times[-1] + np.cumsum(more)])
    return np.sort(times[times < duration_s])


def mother_train_spikes(
    rate_hz: float,
    r_in: float,
    n_trains: int,
    duration_s: float,
    jitter_tau_ms: float = 5.0,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Generate `n_trains` correlated Poisson spike trains via the mother-train method
    (SOM p.19-20): a mother Poisson train of rate `rate_hz / r_in` is thinned
    independently per child (keep probability `r_in`), and every spike in every child
    train is then jittered by an independent draw from a two-sided (Laplace)
    exponential distribution of zero mean and time constant `jitter_tau_ms`.

    Each returned train is a 1-D array of spike times (seconds), sorted ascending.
    Every train is marginally Poisson at `rate_hz`; any pair is pairwise correlated at
    approximately `r_in` (0 <= r_in <= 1). `r_in = 0` degenerates to independent Poisson
    trains at `rate_hz`.
    """
    if rng is None:
        rng = np.random.default_rng()

    if r_in <= 0:
        return [_homogeneous_poisson(rate_hz, duration_s, rng) for _ in range(n_trains)]

    mother_rate = rate_hz / r_in
    mother = _homogeneous_poisson(mother_rate, duration_s, rng)
    jitter_tau_s = jitter_tau_ms / 1000.0

    trains = []
    for _ in range(n_trains):
        keep = rng.random(mother.shape[0]) < r_in
        child = mother[keep]
        # two-sided (Laplace) exponential jitter, zero mean, scale jitter_tau_s
        signs = rng.choice([-1.0, 1.0], size=child.shape[0])
        magnitudes = rng.exponential(scale=jitter_tau_s, size=child.shape[0])
        jittered = child + signs * magnitudes
        jittered = jittered[(jittered >= 0) & (jittered < duration_s)]
        trains.append(np.sort(jittered))
    return trains


def shared_and_independent_inputs(
    rate_hz: float,
    n_total: int,
    n_shared: int,
    duration_s: float,
    rng: np.random.Generator | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate the paired input sets used in Fig. 1B (SOM p.19: a fraction `p` of each
    post-synaptic cell's `NE` independent Poisson inputs are literally shared).

    Returns `(inputs_a, inputs_b)`, each a list of `n_total` independent-Poisson-rate
    (`rate_hz`) spike-time arrays for one post-synaptic cell. The first `n_shared`
    entries are identical (the same spike-time array object/values) between
    `inputs_a` and `inputs_b`; the remaining `n_total - n_shared` are independently
    generated for each cell.
    """
    if rng is None:
        rng = np.random.default_rng()

    inputs_a: list[np.ndarray] = []
    inputs_b: list[np.ndarray] = []
    for k in range(n_total):
        train = _homogeneous_poisson(rate_hz, duration_s, rng)
        inputs_a.append(train)
        if k < n_shared:
            inputs_b.append(train)
        else:
            inputs_b.append(_homogeneous_poisson(rate_hz, duration_s, rng))
    return inputs_a, inputs_b
