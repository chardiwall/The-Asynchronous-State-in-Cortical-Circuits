"""Tests for asyncstate.metrics.activity (SOM section 2.3.4, p.24-25, eq. 34, 37).

Everything here operates on dt-sampled binary spike-train arrays (1 = spike in that
bin, 0 = no spike), matching the SOM's dt = 1 ms binning convention.
"""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.metrics import activity


def test_square_kernel_is_a_normalized_boxcar():
    dt = 0.001  # 1 ms bins (SOM p.24)
    T = 0.05    # 50 ms count window (Fig. 1 / Fig. 3 analyses)
    kernel = activity.square_kernel(T=T, dt=dt)
    assert kernel.shape[0] == pytest.approx(T / dt, abs=1)
    assert np.allclose(kernel, 1.0 / T)
    assert kernel.sum() * dt == pytest.approx(1.0, rel=1e-6)


def test_gaussian_kernel_is_normalized_and_symmetric():
    dt = 0.001
    std = 0.05
    kernel = activity.gaussian_kernel(std=std, dt=dt)
    assert kernel.sum() * dt == pytest.approx(1.0, rel=1e-3)
    assert np.allclose(kernel, kernel[::-1], atol=1e-9)


def test_local_activity_of_a_single_spike_integrates_to_one():
    dt = 0.001
    T = 0.05
    n_bins = 200
    spike_train = np.zeros(n_bins)
    spike_train[100] = 1.0
    kernel = activity.square_kernel(T=T, dt=dt)
    n = activity.local_activity(spike_train, dt=dt, kernel=kernel)
    # a single spike smeared by a unit-area kernel integrates (rate * time) to 1 spike
    assert n.sum() * dt == pytest.approx(1.0, rel=1e-6)


def test_mean_rate_converges_for_a_long_poisson_train():
    rng = np.random.default_rng(0)
    dt = 0.001
    duration_s = 200.0
    true_rate_hz = 10.0
    n_bins = int(duration_s / dt)
    spike_train = (rng.random(n_bins) < true_rate_hz * dt).astype(float)
    rate = activity.mean_rate(spike_train, dt=dt)
    assert rate == pytest.approx(true_rate_hz, rel=0.05)
