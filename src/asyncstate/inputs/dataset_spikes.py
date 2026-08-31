"""Real event-camera dataset (N-MNIST, DVS Gesture) input support, as an alternative
to asyncstate.inputs.correlated_poisson's synthetic Poisson generators (Experiments
2/3/4's `--input-source nmnist`/`--input-source dvsgesture`). Pure logic, independent
of the `tonic` library itself -- see asyncstate.inputs.tonic_loader for the actual
tonic-dependent dataset loading (kept separate so this module, and the code that
consumes it, never needs `tonic` importable)."""
from __future__ import annotations

import random

import numpy as np


def select_sample_indices(dataset_size: int, n_needed: int, seed: int) -> list[int]:
    """Deterministically select `n_needed` distinct sample indices from a dataset of
    length `dataset_size`, seeded by `seed` -- same seed always picks the same
    indices, in the same order (used to walk samples in a stable order for
    `assemble_duration`'s `concatenate` mode).

    Sampling is without replacement: raises `ValueError` if `n_needed > dataset_size`
    rather than silently repeating a sample, since repeating the same real recording
    would reintroduce the artificial periodicity a `tile` duration mode was rejected
    for in the first place.
    """
    if n_needed > dataset_size:
        raise ValueError(
            f"n_needed ({n_needed}) exceeds dataset_size ({dataset_size}); "
            "sampling without replacement can't satisfy this request."
        )
    return random.Random(seed).sample(range(dataset_size), n_needed)


def bin_spike_times(spike_times_ms: np.ndarray, dt_ms: float, n_bins: int) -> np.ndarray:
    """Turn one channel's spike times (ms) into a boolean per-`dt_ms`-step array of
    length `n_bins`, spanning `[0, n_bins*dt_ms)` ms -- bin `k` covers
    `[k*dt_ms, (k+1)*dt_ms)`.

    This is the shared low-level binning primitive both simulation-loop integrations
    build on: `coba_network`'s dense `(n_steps, N_X)` external-spike matrix is this
    function applied per channel and stacked; `binary_network`'s windowed-presence
    check at an async update moment is just a lookup into this same array at the
    matching bin index (the window width *is* `dt_ms` by construction).

    Spike times outside `[0, n_bins*dt_ms)` are dropped, not clamped into the first
    or last bin -- silently folding an out-of-range spike into an edge bin would
    fabricate activity at a time it didn't occur.
    """
    bins = np.zeros(n_bins, dtype=bool)
    idx = np.floor(spike_times_ms / dt_ms).astype(int)
    in_range = (idx >= 0) & (idx < n_bins)
    bins[idx[in_range]] = True
    return bins


def rate_normalize(
    spike_times: np.ndarray, target_rate_hz: float, duration_s: float, rng: np.random.Generator
) -> np.ndarray:
    """Rate-normalize one channel's real spike times toward `target_rate_hz`, isolating
    "temporal structure" as the manipulated variable while holding drive strength
    fixed -- mirroring the repo's existing `--reservoir` mean-preserving weight rescale.

    If the empirical rate (`len(spike_times) / duration_s`) exceeds `target_rate_hz`,
    events are Bernoulli-thinned (each kept independently with probability
    `target_rate_hz / empirical_rate`) so the expected rate matches the target while
    every surviving event keeps its exact original timing.

    If the empirical rate is already at or below `target_rate_hz`, `spike_times` is
    returned unchanged -- events are never fabricated/duplicated to pad up to a target
    rate a real recording simply didn't produce.
    """
    if len(spike_times) == 0:
        return spike_times
    empirical_rate_hz = len(spike_times) / duration_s
    if empirical_rate_hz <= target_rate_hz:
        return spike_times
    keep_prob = target_rate_hz / empirical_rate_hz
    keep = rng.random(len(spike_times)) < keep_prob
    return spike_times[keep]


def pool_channels_spatially(events: np.ndarray, sensor_size: tuple[int, int, int], n_bins: int) -> list[np.ndarray]:
    """Group a dataset sample's raw AER events into `n_bins` (=N_X) per-neuron spike
    -time arrays via spatially-local pooling, not an arbitrary/scrambled partition
    (the paper's own X population has no spatial topology, but a real event camera's
    whole point is spatiotemporal structure -- destroying the spatial half while
    keeping the temporal half would throw away exactly what this feature exists to
    test).

    `events` is a structured array with fields `x`, `y`, `t_ms`, `p` (the normalized
    representation both N-MNIST's and DVS Gesture's own differing native field orders
    get converted into -- see `asyncstate.inputs.tonic_loader`). `sensor_size` is
    `(W, H, P)`.

    Channels are flattened in row-major raster order over `(y, x, p)` -- so spatially
    adjacent pixels (and their polarities) land at adjacent raw-channel indices --
    then split into `n_bins` contiguous groups (`np.array_split`, so `W*H*P` need not
    be evenly divisible by `n_bins`). Each returned array is that bin's pooled
    `t_ms` values, unsorted beyond whatever order `events` arrived in.
    """
    W, H, P = sensor_size
    raw_channel = (events["y"] * W + events["x"]) * P + events["p"]
    bin_of_channel = np.array_split(np.arange(W * H * P), n_bins)
    channel_to_bin = np.empty(W * H * P, dtype=int)
    for bin_idx, channels in enumerate(bin_of_channel):
        channel_to_bin[channels] = bin_idx

    event_bin = channel_to_bin[raw_channel]
    return [events["t_ms"][event_bin == bin_idx] for bin_idx in range(n_bins)]


def assemble_duration(
    samples: list[np.ndarray],
    sample_durations_ms: list[float],
    target_duration_ms: float,
    mode: str,
) -> tuple[np.ndarray, float]:
    """Combine per-sample event arrays (each with its own `t_ms` starting at 0) into
    one event array spanning the simulation's target duration.

    `mode="concatenate"` (default per the design): walk `samples` in order, offsetting
    each sample's `t_ms` by the cumulative duration of every sample placed before it,
    until the cumulative duration reaches or exceeds `target_duration_ms` -- then drop
    events at or past `target_duration_ms` from the combined result. Returns
    `(combined_events, target_duration_ms)` (the actual duration is always exactly the
    target in this mode, by construction).

    `mode="truncate"`: ignores `target_duration_ms` and every sample after the first --
    returns `samples[0]` unchanged, with `sample_durations_ms[0]` as the actual
    duration, shortening the simulation to that one sample's native length instead of
    padding it out with more samples.
    """
    if mode == "truncate":
        return samples[0], sample_durations_ms[0]

    if mode != "concatenate":
        raise ValueError(f"unknown duration mode: {mode!r}")

    offset_ms = 0.0
    combined_t_ms = []
    combined_rest = []
    for sample, duration_ms in zip(samples, sample_durations_ms):
        combined_t_ms.append(sample["t_ms"] + offset_ms)
        combined_rest.append(sample)
        offset_ms += duration_ms
        if offset_ms >= target_duration_ms:
            break

    t_ms = np.concatenate(combined_t_ms)
    combined = np.concatenate(combined_rest)
    combined = combined.copy()
    combined["t_ms"] = t_ms
    combined = combined[t_ms < target_duration_ms]
    return combined, target_duration_ms
