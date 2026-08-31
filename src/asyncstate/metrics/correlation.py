"""Spike-count / activity correlation coefficients (SOM section 2.3.4, p.24-27).

- eq. 35-37: stationary correlation coefficient r_ij(T), the time-averaged covariance
  of two local-activity traces (see `asyncstate.metrics.activity.local_activity`),
  normalized by the geometric mean of their variances. This is what is used for all
  simulated data in this repo (stationary by construction).
- eq. 38-40: jitter-corrected correlation for non-stationary data. Replaces the global
  temporal mean with a local, jittered-surrogate mean; equivalent to convolving with a
  Mexican-hat kernel (difference of Gaussians with variances T^2 and T^2 + J^2). SOM
  fixes J = 4T (p.26).
- eq. 41 (section 2.3.5, p.27): two-sided significance test of r_ij(T) against Njitt
  Gaussian-jittered surrogates (Njitt = 500 in the paper).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from asyncstate.metrics import activity as _activity


def correlation_coefficient(activity_i: np.ndarray, activity_j: np.ndarray) -> float:
    """Stationary correlation coefficient r_ij(T) (eq. 35-37) between two local-activity
    traces of equal length (e.g. produced by `asyncstate.metrics.activity.local_activity`).
    """
    a = np.asarray(activity_i, dtype=float)
    b = np.asarray(activity_j, dtype=float)
    da = a - a.mean()
    db = b - b.mean()
    cov_ab = np.mean(da * db)
    cov_aa = np.mean(da * da)
    cov_bb = np.mean(db * db)
    return float(cov_ab / np.sqrt(cov_aa * cov_bb))


def sample_pairwise_correlations(
    get_trace: Callable[[int], np.ndarray],
    n_items: int,
    rng: np.random.Generator,
    max_pairs: int = 200,
) -> np.ndarray:
    """Correlation coefficients (eq. 35-37) for up to `max_pairs` distinct random
    pairs drawn from `n_items` traces, where `get_trace(i)` returns trace `i`
    (e.g. a matrix column or a list element). Pairs where either trace has zero
    variance are skipped rather than producing a NaN. Returns an array of length
    `min(max_pairs, n_items*(n_items-1)/2)`, possibly shorter if too many sampled
    pairs turn out to be zero-variance.

    Used for the "population-averaged pairwise correlation" figures throughout the
    paper (e.g. Fig. 2C/G, Fig. 3B): a Monte Carlo estimate over pairs rather than
    an exhaustive N^2 computation, since N can be in the thousands.
    """
    max_possible_pairs = n_items * (n_items - 1) // 2
    n_pairs = min(max_pairs, max_possible_pairs)

    corrs = []
    seen = set()
    attempts = 0
    while len(corrs) < n_pairs and attempts < 20 * n_pairs:
        attempts += 1
        i, j = rng.integers(0, n_items, size=2)
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = get_trace(i), get_trace(j)
        if a.std() == 0 or b.std() == 0:
            continue
        corrs.append(correlation_coefficient(a, b))

    return np.asarray(corrs, dtype=float)


def _jitter_spike_train(spike_train: np.ndarray, dt: float, jitter_std: float, rng: np.random.Generator) -> np.ndarray:
    """Jitter each spike in a binary spike train by an independent N(0, jitter_std^2)
    offset (SOM p.26-27), returning a new binary spike train of the same length.
    """
    n_bins = len(spike_train)
    spike_idx = np.flatnonzero(spike_train)
    if spike_idx.size == 0:
        return np.zeros(n_bins)
    offsets = rng.normal(loc=0.0, scale=jitter_std, size=spike_idx.size)
    new_idx = np.round(spike_idx + offsets / dt).astype(int)
    new_idx = np.clip(new_idx, 0, n_bins - 1)
    jittered = np.zeros(n_bins)
    jittered[new_idx] = 1.0
    return jittered


def jitter_corrected_correlation(
    spike_train_i: np.ndarray,
    spike_train_j: np.ndarray,
    dt: float,
    T: float,
    jitter_std: float | None = None,
) -> float:
    """Jitter-corrected correlation coefficient (eq. 38-40) between two binary spike
    trains. `jitter_std` defaults to `4 * T` (SOM p.26: "we fixed J = 4T").

    Implemented via the SOM's own "in practice" shortcut (p.26-27): the jitter-corrected
    covariance is the dot product of two series obtained by convolving each spike train
    with a Mexican-hat kernel -- the difference between a Gaussian kernel of std `T`
    (the "instantaneous" activity) and a Gaussian kernel of std `sqrt(T^2 + J^2)` (the
    local jittered-surrogate mean, eq. 39 in the limit of many surrogates).
    """
    J = jitter_std if jitter_std is not None else 4.0 * T
    kernel_local = _activity.gaussian_kernel(std=T, dt=dt)
    kernel_mean = _activity.gaussian_kernel(std=np.sqrt(T**2 + J**2), dt=dt)

    n_i = _activity.local_activity(spike_train_i, dt=dt, kernel=kernel_local)
    n_j = _activity.local_activity(spike_train_j, dt=dt, kernel=kernel_local)
    mu_i = _activity.local_activity(spike_train_i, dt=dt, kernel=kernel_mean)
    mu_j = _activity.local_activity(spike_train_j, dt=dt, kernel=kernel_mean)

    d_i = n_i - mu_i
    d_j = n_j - mu_j
    cov_ij = np.mean(d_i * d_j)
    cov_ii = np.mean(d_i * d_i)
    cov_jj = np.mean(d_j * d_j)
    return float(cov_ij / np.sqrt(cov_ii * cov_jj))


def significance(
    spike_train_i: np.ndarray,
    spike_train_j: np.ndarray,
    dt: float,
    T: float,
    n_jitter: int = 500,
    jitter_std: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Two-sided jitter-surrogate significance test (eq. 41, section 2.3.5).

    Returns `(r_ij, p_value)` where `r_ij` is the (non-jitter-corrected) stationary
    correlation coefficient and `p_value = (N_pos + N_neg) / n_jitter` with `N_pos`/
    `N_neg` counting surrogate correlations exceeding `+|r_ij|` / below `-|r_ij|`.
    `n_jitter` defaults to 500 per SOM p.27.
    """
    if rng is None:
        rng = np.random.default_rng()
    J = jitter_std if jitter_std is not None else 4.0 * T

    kernel = _activity.square_kernel(T=T, dt=dt)
    n_i = _activity.local_activity(spike_train_i, dt=dt, kernel=kernel)
    r_ij = correlation_coefficient(n_i, _activity.local_activity(spike_train_j, dt=dt, kernel=kernel))

    n_pos = 0
    n_neg = 0
    for _ in range(n_jitter):
        surrogate_j = _jitter_spike_train(spike_train_j, dt=dt, jitter_std=J, rng=rng)
        n_surrogate = _activity.local_activity(surrogate_j, dt=dt, kernel=kernel)
        r_surrogate = correlation_coefficient(n_i, n_surrogate)
        if r_surrogate > abs(r_ij):
            n_pos += 1
        if r_surrogate < -abs(r_ij):
            n_neg += 1

    p_value = (n_pos + n_neg) / n_jitter
    return r_ij, p_value
