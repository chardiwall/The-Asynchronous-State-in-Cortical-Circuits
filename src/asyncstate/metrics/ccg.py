"""Cross-correlograms (CCGs) of spike trains (SOM section 2.3.6, p.28, eq. 42-43).

    CCG_ij(tau) = (1 / (dt^2 L)) * sum_t s_i(t) s_j(t+tau) / (nu_i * nu_j)

where `nu_i`, `nu_j` are the mean firing rates (eq. 37) and `L` is the number of `dt`
bins in the analyzed period. With this normalization, independent spike trains give
CCG ~= 1 at all lags (up to finite-sample fluctuations).
"""
from __future__ import annotations

import numpy as np

from asyncstate.metrics.activity import mean_rate


def lagged_products(a: np.ndarray, b: np.ndarray, dt: float, max_lag: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Shared sliding-lag mechanics: element-wise product of `a` and `b` shifted by
    each lag `tau` in `[-max_lag, max_lag]` (step `dt`).

    Returns `(lags, products)` -- `lags` is 1-D (same time units as `dt`/`max_lag`);
    `products[k]` is the element-wise product array at `lags[k]`, shrinking near the
    edges of `[-max_lag, max_lag]` the same way an autocorrelation window does (no
    padding/wraparound). This is the part of a lag sweep two different reductions
    both need: `ccg` below sums each `products[k]` and divides by a fixed
    rate-based normalization (eq. 42); a continuous-signal cross-covariance (e.g.
    `experiments/experiment4_voltage_clamp.py`'s membrane-voltage CCG) instead takes
    each `products[k]`'s own mean. Factored out so a fix to the lag/shift logic here
    (an off-by-one in `n_lag`, a sign convention on the shift) benefits both callers
    instead of only whichever one gets patched.
    """
    L = len(a)
    n_lag = int(round(max_lag / dt))
    lag_samples = np.arange(-n_lag, n_lag + 1)
    products = []
    for m in lag_samples:
        if m >= 0:
            prod = a[: L - m] * b[m:] if m > 0 else a * b
        else:
            shift = -m
            prod = a[shift:] * b[: L - shift]
        products.append(prod)
    return lag_samples * dt, products


def ccg(
    spike_train_i: np.ndarray,
    spike_train_j: np.ndarray,
    dt: float,
    max_lag: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw cross-correlogram CCG_ij(tau) (eq. 42) for lags in `[-max_lag, max_lag]`.

    Returns `(lags, values)`, both 1-D arrays of the same length; `lags` is in the same
    time units as `dt`/`max_lag`.
    """
    s_i = np.asarray(spike_train_i, dtype=float)
    s_j = np.asarray(spike_train_j, dtype=float)
    L = len(s_i)
    nu_i = mean_rate(s_i, dt)
    nu_j = mean_rate(s_j, dt)
    norm = dt**2 * L * nu_i * nu_j

    lags, products = lagged_products(s_i, s_j, dt, max_lag)
    values = np.array([prod.sum() / norm for prod in products])
    return lags, values


def average_ccg(
    spike_trains: list[np.ndarray],
    pairs: list[tuple[int, int]],
    dt: float,
    max_lag: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Average CCG over a set of cell pairs (eq. 43), e.g. the CCG+/CCG- insets of
    Fig. 4B in the main text (positively/negatively significantly-correlated pairs).
    """
    lags = None
    accum = None
    for i, j in pairs:
        lags, values = ccg(spike_trains[i], spike_trains[j], dt=dt, max_lag=max_lag)
        accum = values if accum is None else accum + values
    return lags, accum / len(pairs)
