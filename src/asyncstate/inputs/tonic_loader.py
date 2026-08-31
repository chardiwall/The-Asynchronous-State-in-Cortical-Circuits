"""The actual `tonic`-dependent dataset loading -- the one seam in this feature that
imports `tonic` at all. Kept separate from `asyncstate.inputs.dataset_spikes` (which
has no `tonic` dependency) so `--input-source random` and the whole default test
suite never need `tonic` importable; only code paths that actually request
`--input-source nmnist`/`--input-source dvsgesture` import this module.

Requires the `datasets` extra installed (`pip install -e ".[datasets]"`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tonic

from asyncstate.inputs import dataset_spikes

_DATASET_CLASSES = {"nmnist": tonic.datasets.NMNIST, "dvsgesture": tonic.datasets.DVSGesture}

_NORMALIZED_DTYPE = [("x", int), ("y", int), ("t_ms", float), ("p", int)]


def load_dataset_samples(
    name: str, save_to: str | Path, n_samples: int, seed: int
) -> tuple[list[np.ndarray], tuple[int, int, int]]:
    """Load `n_samples` samples from the named dataset's train split (`"nmnist"` or
    `"dvsgesture"`), deterministically selected by `seed`
    (`asyncstate.inputs.dataset_spikes.select_sample_indices`).

    Returns `(samples, sensor_size)`. Each sample is a structured array with fields
    `x`, `y`, `t_ms`, `p` -- the one consistent representation the rest of
    `asyncstate.inputs.dataset_spikes` (pooling, rate-normalization, duration
    assembly) operates on, regardless of which dataset it came from or that
    dataset's own native field order/units (both N-MNIST's `(x,y,t,p)` and DVS
    Gesture's `(x,y,p,t)` return `t` already in microseconds via tonic's own API --
    named field access here is immune to the order difference; only the unit
    conversion to `t_ms` and the int cast on `p` are applied uniformly). Each
    sample's `t_ms` is shifted to start at 0.
    """
    if name not in _DATASET_CLASSES:
        raise ValueError(f"unknown dataset name: {name!r} (expected 'nmnist' or 'dvsgesture')")

    dataset_cls = _DATASET_CLASSES[name]
    dataset = dataset_cls(save_to=str(save_to), train=True)
    indices = dataset_spikes.select_sample_indices(len(dataset), n_samples, seed)

    samples = []
    for idx in indices:
        events, _target = dataset[idx]
        normalized = np.empty(len(events), dtype=_NORMALIZED_DTYPE)
        normalized["x"] = events["x"]
        normalized["y"] = events["y"]
        normalized["t_ms"] = events["t"] / 1000.0
        normalized["p"] = events["p"].astype(int)
        if normalized.size:
            normalized["t_ms"] -= normalized["t_ms"].min()
        samples.append(normalized)

    return samples, dataset_cls.sensor_size
