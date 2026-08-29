"""Cross-correlograms (CCGs) of spike trains (SOM section 2.3.6, p.28, eq. 42-43).

    CCG_ij(tau) = (1 / (dt^2 L)) * sum_t s_i(t) s_j(t+tau) / (nu_i * nu_j)

where `nu_i`, `nu_j` are the mean firing rates (eq. 37) and `L` is the number of `dt`
bins in the analyzed period. With this normalization, independent spike trains give
CCG ~= 1 at all lags (up to finite-sample fluctuations).
"""
from __future__ import annotations

import numpy as np

from asyncstate.metrics.activity import mean_rate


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

    n_lag = int(round(max_lag / dt))
    lag_samples = np.arange(-n_lag, n_lag + 1)
    values = np.empty(lag_samples.shape[0])
    for idx, m in enumerate(lag_samples):
        if m >= 0:
            prod = s_i[: L - m] * s_j[m:] if m > 0 else s_i * s_j
        else:
            shift = -m
            prod = s_i[shift:] * s_j[: L - shift]
        values[idx] = prod.sum() / norm

    lags = lag_samples * dt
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
