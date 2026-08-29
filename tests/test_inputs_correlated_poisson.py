"""Tests for asyncstate.inputs.correlated_poisson (SOM p.19-20, section 2.1.2)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.inputs import correlated_poisson as inputs
from asyncstate.metrics import activity, correlation


def _rate_and_pairwise_corr(spike_time_arrays, duration_s, dt=0.001, T=0.05):
    n_bins = int(duration_s / dt)
    kernel = activity.square_kernel(T=T, dt=dt)
    activities = []
    for spikes in spike_time_arrays:
        s = np.zeros(n_bins)
        idx = np.clip((spikes / dt).astype(int), 0, n_bins - 1)
        s[idx] = 1.0
        activities.append(activity.local_activity(s, dt=dt, kernel=kernel))
    rate = float(np.mean([len(s) for s in spike_time_arrays])) / duration_s
    r = correlation.correlation_coefficient(activities[0], activities[1])
    return rate, r


def test_zero_input_correlation_gives_statistically_independent_trains():
    rng = np.random.default_rng(7)
    trains = inputs.mother_train_spikes(
        rate_hz=20.0, r_in=0.0, n_trains=2, duration_s=200.0, rng=rng
    )
    rate, r = _rate_and_pairwise_corr(trains, duration_s=200.0)
    assert rate == pytest.approx(20.0, rel=0.1)
    assert abs(r) < 0.1


def test_mid_input_correlation_matches_r_in():
    rng = np.random.default_rng(8)
    r_in = 0.3
    trains = inputs.mother_train_spikes(
        rate_hz=20.0, r_in=r_in, n_trains=2, duration_s=200.0, rng=rng
    )
    rate, r = _rate_and_pairwise_corr(trains, duration_s=200.0)
    assert rate == pytest.approx(20.0, rel=0.15)
    assert r == pytest.approx(r_in, abs=0.1)


def test_shared_and_independent_inputs_shares_exactly_the_first_n_shared_trains():
    rng = np.random.default_rng(9)
    n_total, n_shared = 20, 8
    inputs_a, inputs_b = inputs.shared_and_independent_inputs(
        rate_hz=5.0, n_total=n_total, n_shared=n_shared, duration_s=100.0, rng=rng
    )
    assert len(inputs_a) == len(inputs_b) == n_total
    for k in range(n_shared):
        assert np.array_equal(inputs_a[k], inputs_b[k])
    for k in range(n_shared, n_total):
        assert not np.array_equal(inputs_a[k], inputs_b[k])
