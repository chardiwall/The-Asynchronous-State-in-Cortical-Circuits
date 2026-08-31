"""Tests for asyncstate.metrics.correlation (SOM section 2.3.4-2.3.5, p.24-27,
eq. 35-41).
"""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.metrics import activity, correlation


def test_perfect_positive_correlation():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = 2.0 * a
    assert correlation.correlation_coefficient(a, b) == pytest.approx(1.0, rel=1e-9)


def test_perfect_negative_correlation():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c = -a
    assert correlation.correlation_coefficient(a, c) == pytest.approx(-1.0, rel=1e-9)


def test_matches_pearson_reference_on_random_data():
    # eq. 35-37 is mathematically the standard Pearson correlation coefficient of two
    # (mean-subtracted) time series; np.corrcoef is an independent reference.
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    b = 0.4 * a + 0.9 * rng.normal(size=500)
    expected = np.corrcoef(a, b)[0, 1]
    assert correlation.correlation_coefficient(a, b) == pytest.approx(expected, rel=1e-9)


def test_independent_poisson_trains_have_near_zero_correlation():
    rng = np.random.default_rng(2)
    dt, T, duration_s = 0.001, 0.05, 500.0
    n_bins = int(duration_s / dt)
    s_i = (rng.random(n_bins) < 10 * dt).astype(float)
    s_j = (rng.random(n_bins) < 10 * dt).astype(float)
    kernel = activity.square_kernel(T=T, dt=dt)
    n_i = activity.local_activity(s_i, dt=dt, kernel=kernel)
    n_j = activity.local_activity(s_j, dt=dt, kernel=kernel)
    r = correlation.correlation_coefficient(n_i, n_j)
    assert abs(r) < 0.05


def test_jitter_correction_removes_a_slow_shared_drift():
    rng = np.random.default_rng(3)
    dt, duration_s = 0.001, 200.0
    n_bins = int(duration_s / dt)
    t = np.arange(n_bins) * dt
    # slow common rate modulation (period 20 s) shared by both cells, no fast
    # spike-to-spike correlation between them. Amplitude/baseline picked (see plan
    # doc / implementation notes) to give a robust, clearly-detectable raw-correlation
    # inflation from the shared envelope alone.
    slow_rate = 8.0 + 7.0 * np.sin(2 * np.pi * t / 20.0)
    s_i = (rng.random(n_bins) < np.clip(slow_rate, 0, None) * dt).astype(float)
    s_j = (rng.random(n_bins) < np.clip(slow_rate, 0, None) * dt).astype(float)
    T = 0.05
    kernel = activity.square_kernel(T=T, dt=dt)
    n_i = activity.local_activity(s_i, dt=dt, kernel=kernel)
    n_j = activity.local_activity(s_j, dt=dt, kernel=kernel)
    r_raw = correlation.correlation_coefficient(n_i, n_j)
    r_jitter = correlation.jitter_corrected_correlation(s_i, s_j, dt=dt, T=T)
    assert r_raw > 0.1            # the shared slow drift inflates the naive correlation
    assert abs(r_jitter) < 0.05    # jitter correction (eq. 38-40) removes it


def test_sample_pairwise_correlations_matches_manual_pearson_on_a_matrix():
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(500, 6))
    matrix[:, 1] = 2.0 * matrix[:, 0]  # force one perfectly-correlated pair

    corrs = correlation.sample_pairwise_correlations(
        get_trace=lambda i: matrix[:, i], n_items=6, rng=np.random.default_rng(0), max_pairs=1000,
    )
    max_possible_pairs = 6 * 5 // 2
    assert corrs.size == max_possible_pairs  # all pairs fit under max_pairs, none zero-variance
    assert np.isclose(corrs, 1.0).any()  # the forced pair (0, 1) is in there


def test_sample_pairwise_correlations_skips_zero_variance_traces():
    traces = [np.zeros(100), np.arange(100.0), np.zeros(100)]
    corrs = correlation.sample_pairwise_correlations(
        get_trace=lambda i: traces[i], n_items=3, rng=np.random.default_rng(1), max_pairs=10,
    )
    # only 1 of the 3 possible pairs (traces[1] against either zero trace) is
    # non-degenerate, and it involves a zero-variance partner too -- all pairs
    # touch a constant trace, so nothing survives.
    assert corrs.size == 0


def test_sample_pairwise_correlations_respects_max_pairs():
    rng = np.random.default_rng(6)
    matrix = rng.normal(size=(200, 50))
    corrs = correlation.sample_pairwise_correlations(
        get_trace=lambda i: matrix[:, i], n_items=50, rng=rng, max_pairs=25,
    )
    assert corrs.size == 25


def test_significance_pvalue_for_independent_trains_is_usually_not_significant():
    rng = np.random.default_rng(4)
    dt, T, duration_s = 0.001, 0.05, 60.0
    n_bins = int(duration_s / dt)
    s_i = (rng.random(n_bins) < 10 * dt).astype(float)
    s_j = (rng.random(n_bins) < 10 * dt).astype(float)
    r, p = correlation.significance(s_i, s_j, dt=dt, T=T, n_jitter=200, rng=rng)
    assert 0.0 <= p <= 1.0
    assert p > 0.01  # SOM's own significance threshold (p < 0.01) should rarely trigger
