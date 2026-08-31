"""Shared CLI-layer glue connecting `asyncstate.inputs.tonic_loader`/`dataset_spikes`
(the tested seams -- see tests/test_inputs_dataset_spikes.py,
tests/test_dataset_spikes_tonic_integration.py) to the `external_activity` parameter
on `coba_network.simulate`/`simulate_voltage_clamp` and `binary_network.simulate`.
Used by experiment2_binary_network.py, experiment3_spiking_network.py, and
experiment4_voltage_clamp.py for their `--input-source nmnist`/`--input-source
dvsgesture` modes.

`tonic` is imported lazily inside `build_external_activity` (via
`asyncstate.inputs.tonic_loader`), never at this module's top level -- so
`--input-source random` (the default) never needs `tonic` importable.

See EXPERIMENTS.md for the full narrative on what each hyperparameter
(`channel_mapping`, `rate_mode`, `duration_mode`) means scientifically.
"""
from __future__ import annotations

import numpy as np

from asyncstate.inputs import dataset_spikes

# Conservative lower bound on a dataset sample's duration, used only to size how many
# samples to request up front so `duration_mode="concatenate"` has enough on hand to
# reach the target duration without a second round-trip. Both N-MNIST (~300ms/sample)
# and DVS Gesture (multi-second/sample) comfortably exceed this.
_MIN_SAMPLE_DURATION_MS_ESTIMATE = 100.0

# Approximate train-split sizes (see tonic_loader/EXPERIMENTS.md) -- used only to cap
# how many samples we ask for, not depended on for correctness.
_DATASET_SIZE_CAP = {"nmnist": 60000, "dvsgesture": 1077}


def build_external_activity(
    input_source: str,
    dataset_root: str,
    n_x_config: int,
    channel_mapping: str,
    rate_mode: str,
    duration_mode: str,
    target_rate_hz: float,
    target_duration_ms: float,
    dt_ms: float,
    seed: int,
) -> tuple[np.ndarray, int, float]:
    """Build a precomputed `external_activity` boolean array from a real dataset,
    ready to pass to `coba_network.simulate`/`simulate_voltage_clamp`'s or
    `binary_network.simulate`'s `external_activity` parameter.

    Returns `(external_activity, n_x_actual, actual_duration_ms)`:
      - `n_x_actual` is `n_x_config` in `channel_mapping="pool"` (dataset channels
        pooled down to the configured N_X), or the dataset's native raw channel
        count in `channel_mapping="native"` (overriding N_X entirely -- callers must
        use this, not `n_x_config`, to size the network).
      - `actual_duration_ms` is `target_duration_ms` in `duration_mode="concatenate"`,
        or one sample's own native duration in `duration_mode="truncate"` (which may
        be shorter than requested) -- callers must use this, not their original
        target, as the actual simulation duration.

    Pipeline (each step is one of the tested `dataset_spikes` seams): load samples
    (seed-deterministic, train split only) -> concatenate/truncate to the target
    duration -> spatially pool into N_X channels -> per channel, rate-normalize (if
    requested) and bin onto the `dt_ms` step grid.
    """
    from asyncstate.inputs import tonic_loader  # lazy: only importable when this runs

    dataset_size_cap = _DATASET_SIZE_CAP[input_source]
    n_samples = min(
        dataset_size_cap,
        max(10, int(np.ceil(target_duration_ms / _MIN_SAMPLE_DURATION_MS_ESTIMATE)) + 5),
    )
    samples, sensor_size = tonic_loader.load_dataset_samples(input_source, dataset_root, n_samples, seed)
    W, H, P = sensor_size
    n_x_actual = W * H * P if channel_mapping == "native" else n_x_config

    sample_durations_ms = [float(s["t_ms"].max()) if s.size else 0.0 for s in samples]
    combined, actual_duration_ms = dataset_spikes.assemble_duration(
        samples, sample_durations_ms, target_duration_ms, mode=duration_mode
    )
    pooled_channels = dataset_spikes.pool_channels_spatially(combined, sensor_size, n_x_actual)

    rng = np.random.default_rng(seed)
    n_steps = int(round(actual_duration_ms / dt_ms))
    external_activity = np.zeros((n_steps, n_x_actual), dtype=bool)
    for channel_idx, spike_times_ms in enumerate(pooled_channels):
        times_ms = spike_times_ms
        if rate_mode == "normalize":
            times_ms = dataset_spikes.rate_normalize(times_ms, target_rate_hz, actual_duration_ms / 1000.0, rng)
        external_activity[:, channel_idx] = dataset_spikes.bin_spike_times(times_ms, dt_ms, n_steps)

    return external_activity, n_x_actual, actual_duration_ms
