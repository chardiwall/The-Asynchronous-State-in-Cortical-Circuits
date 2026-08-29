"""Tests for asyncstate.metrics.ccg (SOM section 2.3.6, p.28, eq. 42-43)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.metrics import ccg as ccg_mod


def test_ccg_exact_arithmetic_on_a_tiny_synthetic_example():
    # eq. 42: CCG_ij(tau) = (1/(dt^2 L)) sum_t s_i(t) s_j(t+tau) / (nu_i nu_j)
    dt = 1.0  # arbitrary units so the arithmetic is easy to hand-check
    s_i = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    s_j = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)  # exactly anti-phase
    lags, values = ccg_mod.ccg(s_i, s_j, dt=dt, max_lag=2.0)
    nu_i, nu_j = s_i.mean() / dt, s_j.mean() / dt
    L = len(s_i)
    expected_lag1 = sum(s_i[t] * s_j[t + 1] for t in range(L - 1)) / (dt**2 * L * nu_i * nu_j)
    idx = int(np.argmin(np.abs(lags - 1.0)))
    assert values[idx] == pytest.approx(expected_lag1, rel=1e-6)


def test_ccg_of_independent_poisson_trains_is_near_one():
    rng = np.random.default_rng(5)
    # duration picked empirically so per-lag sampling noise (~1/sqrt(expected count))
    # stays well under the tolerance below, across all 101 lags simultaneously.
    dt, duration_s = 0.001, 20000.0
    n_bins = int(duration_s / dt)
    s_i = (rng.random(n_bins) < 10 * dt).astype(float)
    s_j = (rng.random(n_bins) < 10 * dt).astype(float)
    lags, values = ccg_mod.ccg(s_i, s_j, dt=dt, max_lag=0.05)
    assert np.allclose(values, 1.0, atol=0.15)


def test_ccg_peaks_at_the_injected_lag():
    rng = np.random.default_rng(6)
    dt, duration_s = 0.001, 500.0
    n_bins = int(duration_s / dt)
    lag_bins = 10  # 10 ms
    s_i = (rng.random(n_bins) < 10 * dt).astype(float)
    s_j = np.zeros_like(s_i)
    s_j[lag_bins:] = s_i[:-lag_bins]  # s_j is a delayed copy of s_i
    lags, values = ccg_mod.ccg(s_i, s_j, dt=dt, max_lag=0.05)
    peak_lag = lags[int(np.argmax(values))]
    assert peak_lag == pytest.approx(lag_bins * dt, abs=dt)
