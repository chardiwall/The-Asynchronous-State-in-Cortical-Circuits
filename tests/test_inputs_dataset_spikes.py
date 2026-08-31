"""Tests for asyncstate.inputs.dataset_spikes -- real event-camera dataset (N-MNIST,
DVS Gesture) input support, as an alternative to asyncstate.inputs.correlated_poisson's
synthetic Poisson generators. Pure logic only: no tonic import or real dataset needed
(see tests/test_dataset_spikes_tonic_integration.py for the real-tonic seam)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.inputs import dataset_spikes


def test_select_sample_indices_is_deterministic_for_a_given_seed():
    first = dataset_spikes.select_sample_indices(dataset_size=1000, n_needed=10, seed=42)
    second = dataset_spikes.select_sample_indices(dataset_size=1000, n_needed=10, seed=42)
    assert first == second


def test_select_sample_indices_returns_the_requested_count_of_valid_distinct_indices():
    indices = dataset_spikes.select_sample_indices(dataset_size=1000, n_needed=10, seed=42)
    assert len(indices) == 10
    assert len(set(indices)) == 10  # no duplicates
    assert all(0 <= i < 1000 for i in indices)


def test_select_sample_indices_differs_across_seeds():
    a = dataset_spikes.select_sample_indices(dataset_size=1000, n_needed=10, seed=1)
    b = dataset_spikes.select_sample_indices(dataset_size=1000, n_needed=10, seed=2)
    assert a != b


def test_select_sample_indices_rejects_a_request_larger_than_the_dataset():
    with pytest.raises(ValueError):
        dataset_spikes.select_sample_indices(dataset_size=5, n_needed=10, seed=0)


def test_bin_spike_times_marks_bins_containing_at_least_one_spike():
    # Hand-worked example: dt_ms=1.0, 10 bins spanning [0, 10) ms.
    #   0.05 ms  -> bin 0   ([0, 1))
    #   2.5, 2.6 -> bin 2   ([2, 3))
    #   9.99 ms  -> bin 9   ([9, 10))
    # all other bins should be False.
    spike_times_ms = np.array([0.05, 2.5, 2.6, 9.99])
    result = dataset_spikes.bin_spike_times(spike_times_ms, dt_ms=1.0, n_bins=10)
    expected = np.array([True, False, True, False, False, False, False, False, False, True])
    assert result.dtype == np.bool_
    assert np.array_equal(result, expected)


def test_bin_spike_times_respects_bin_boundaries():
    # A spike exactly at 3.0 ms belongs to bin 3 ([3, 4)), not bin 2 ([2, 3)).
    result = dataset_spikes.bin_spike_times(np.array([3.0]), dt_ms=1.0, n_bins=5)
    expected = np.array([False, False, False, True, False])
    assert np.array_equal(result, expected)


def test_bin_spike_times_drops_out_of_range_spikes_rather_than_clamping():
    # -1 ms and 100 ms both fall outside the [0, 5) ms window (n_bins=5, dt_ms=1.0);
    # they must not be silently folded into bin 0 or the last bin.
    result = dataset_spikes.bin_spike_times(np.array([-1.0, 2.5, 100.0]), dt_ms=1.0, n_bins=5)
    expected = np.array([False, False, True, False, False])
    assert np.array_equal(result, expected)


def test_rate_normalize_leaves_spikes_unchanged_when_already_below_target_rate():
    # Empirical rate = 5 events / 10 s = 0.5 Hz, well below the 5 Hz target -- no
    # events should be fabricated to pad up to it (per the design: never fabricate).
    spike_times = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    rng = np.random.default_rng(0)
    result = dataset_spikes.rate_normalize(spike_times, target_rate_hz=5.0, duration_s=10.0, rng=rng)
    assert np.array_equal(result, spike_times)


def test_rate_normalize_thins_events_down_toward_the_target_rate_when_above_it():
    # 1000 events over 10 s = 100 Hz empirical rate, thinned toward a 10 Hz target.
    rng_gen = np.random.default_rng(1)
    spike_times = np.sort(rng_gen.uniform(0, 10.0, size=1000))
    rng = np.random.default_rng(2)
    result = dataset_spikes.rate_normalize(spike_times, target_rate_hz=10.0, duration_s=10.0, rng=rng)

    # thinning only removes events, never adds or alters timing
    assert set(result.tolist()) <= set(spike_times.tolist())
    assert len(result) <= len(spike_times)
    # resulting empirical rate should land close to the 10 Hz target (statistical,
    # large-N thinning -- generous tolerance)
    empirical_rate = len(result) / 10.0
    assert empirical_rate == pytest.approx(10.0, rel=0.25)


def test_pool_channels_spatially_groups_contiguous_raster_order_channels():
    # sensor_size=(W=4, H=2, P=1) -> 8 raw channels, row-major (y, x, p):
    #   y=0: x=0,1,2,3 -> raw indices 0,1,2,3   (top row)
    #   y=1: x=0,1,2,3 -> raw indices 4,5,6,7   (bottom row)
    # n_bins=2 splits this into two contiguous (spatially coherent) halves:
    #   bin 0 = raw indices 0-3 (top row), bin 1 = raw indices 4-7 (bottom row).
    events = np.array(
        [(0, 0, 1.0, 0), (3, 0, 2.0, 0), (1, 1, 3.0, 0)],
        dtype=[("x", int), ("y", int), ("t_ms", float), ("p", int)],
    )
    result = dataset_spikes.pool_channels_spatially(events, sensor_size=(4, 2, 1), n_bins=2)
    assert len(result) == 2
    assert np.array_equal(np.sort(result[0]), [1.0, 2.0])  # (0,0) and (3,0) -> top row
    assert np.array_equal(result[1], [3.0])  # (1,1) -> bottom row


def test_pool_channels_spatially_is_deterministic():
    events = np.array(
        [(0, 0, 1.0, 0), (3, 0, 2.0, 0), (1, 1, 3.0, 0)],
        dtype=[("x", int), ("y", int), ("t_ms", float), ("p", int)],
    )
    a = dataset_spikes.pool_channels_spatially(events, sensor_size=(4, 2, 1), n_bins=2)
    b = dataset_spikes.pool_channels_spatially(events, sensor_size=(4, 2, 1), n_bins=2)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def _events(t_ms_list):
    return np.array(
        [(0, 0, t, 0) for t in t_ms_list],
        dtype=[("x", int), ("y", int), ("t_ms", float), ("p", int)],
    )


def test_assemble_duration_concatenate_offsets_and_caps_at_target():
    # sample_a: events at 10, 50 ms, native duration 100 ms.
    # sample_b: event at 20 ms, native duration 100 ms -> shifted to 120 ms when
    # placed after sample_a. Cumulative (200 ms) already exceeds the 150 ms target
    # after 2 samples, so no 3rd sample is needed; nothing here exceeds 150 ms so
    # nothing gets truncated, but the reported duration is capped at the target.
    samples = [_events([10.0, 50.0]), _events([20.0])]
    durations_ms = [100.0, 100.0]
    result, actual_duration_ms = dataset_spikes.assemble_duration(
        samples, durations_ms, target_duration_ms=150.0, mode="concatenate"
    )
    assert np.array_equal(np.sort(result["t_ms"]), [10.0, 50.0, 120.0])
    assert actual_duration_ms == pytest.approx(150.0)


def test_assemble_duration_concatenate_truncates_events_past_the_target():
    # sample_a: events at 10, 90 ms (duration 100 ms).
    # sample_b: events at 5, 60 ms -> shifted to 105, 160 ms.
    # target=120 ms: the shifted 160 ms event must be dropped, 105 ms kept.
    samples = [_events([10.0, 90.0]), _events([5.0, 60.0])]
    durations_ms = [100.0, 100.0]
    result, actual_duration_ms = dataset_spikes.assemble_duration(
        samples, durations_ms, target_duration_ms=120.0, mode="concatenate"
    )
    assert np.array_equal(np.sort(result["t_ms"]), [10.0, 90.0, 105.0])
    assert actual_duration_ms == pytest.approx(120.0)


def test_assemble_duration_truncate_uses_only_the_first_samples_native_duration():
    # `truncate` mode ignores the target and any extra samples -- it shortens the
    # simulation to exactly one sample's own native length instead.
    samples = [_events([10.0, 90.0]), _events([5.0, 60.0])]
    durations_ms = [100.0, 100.0]
    result, actual_duration_ms = dataset_spikes.assemble_duration(
        samples, durations_ms, target_duration_ms=99999.0, mode="truncate"
    )
    assert np.array_equal(np.sort(result["t_ms"]), [10.0, 90.0])
    assert actual_duration_ms == pytest.approx(100.0)
