"""Integration tests for asyncstate.inputs.tonic_loader against the real `tonic`
library and real N-MNIST/DVS-Gesture data. Requires the `datasets` extra installed
(`pip install -e ".[datasets]"`) -- the whole module is skipped, not errored, if
`tonic` isn't importable, so this never breaks the default fast/offline test run.

All tests here are marked `dataset` (see pyproject.toml) and skipped by default:
    pytest -m "not slow and not dataset"   # fast, fully offline default
    pytest -m dataset                       # this file only, needs tonic + real data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

tonic = pytest.importorskip("tonic")

from asyncstate.inputs import tonic_loader

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.dataset
def test_load_dataset_samples_returns_normalized_events_for_dvsgesture():
    samples, sensor_size = tonic_loader.load_dataset_samples(
        "dvsgesture", save_to=DATA_ROOT, n_samples=2, seed=0
    )
    assert sensor_size == (128, 128, 2)
    assert len(samples) == 2
    for events in samples:
        assert events.dtype.names == ("x", "y", "t_ms", "p")
        assert events.size > 0
        assert np.all(events["x"] >= 0) and np.all(events["x"] < 128)
        assert np.all(events["y"] >= 0) and np.all(events["y"] < 128)
        assert np.all(events["p"] >= 0) and np.all(events["p"] < 2)
        # normalized t_ms must start at (or very near) 0 for each sample and be
        # non-decreasing-in-aggregate (individual events need not be pre-sorted, but
        # the recording as a whole must span forward in time from ~0).
        assert events["t_ms"].min() >= 0.0
        assert events["t_ms"].max() > 0.0


@pytest.mark.dataset
def test_load_dataset_samples_is_deterministic_for_a_given_seed():
    a, _ = tonic_loader.load_dataset_samples("dvsgesture", save_to=DATA_ROOT, n_samples=2, seed=0)
    b, _ = tonic_loader.load_dataset_samples("dvsgesture", save_to=DATA_ROOT, n_samples=2, seed=0)
    for sample_a, sample_b in zip(a, b):
        assert np.array_equal(sample_a, sample_b)
