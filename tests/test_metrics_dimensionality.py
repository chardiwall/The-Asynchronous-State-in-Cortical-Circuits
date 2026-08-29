"""Tests for asyncstate.metrics.dimensionality (participation ratio / effective
dimensionality -- not SOM-sourced, see module docstring).

All three core cases below are hand-computed exactly (deterministic input arrays,
not random sampling), so these are precise checks, not statistical approximations.
"""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.metrics import dimensionality


def test_perfectly_correlated_columns_give_pr_one():
    # col1 is an exact copy of col0 -> covariance matrix is rank 1 (eigenvalues
    # {8/3, 0}) -> PR = (8/3)^2 / (8/3)^2 = 1.0 exactly.
    data = np.array([
        [1, 1],
        [-1, -1],
        [1, 1],
        [-1, -1],
    ], dtype=float)
    assert dimensionality.participation_ratio(data) == pytest.approx(1.0, rel=1e-9)


def test_independent_equal_variance_columns_give_pr_equal_to_n():
    # col0, col1 uncorrelated with equal variance (cov = diag(4/3, 4/3)) ->
    # PR = (4/3+4/3)^2 / (2*(4/3)^2) = 2.0 = N exactly.
    data = np.array([
        [1, 1],
        [-1, -1],
        [1, -1],
        [-1, 1],
    ], dtype=float)
    assert dimensionality.participation_ratio(data) == pytest.approx(2.0, rel=1e-9)


def test_mixed_correlation_gives_intermediate_pr():
    # col0 == col1 (perfectly correlated pair), col2 independent of both.
    # Covariance matrix = [[2.5, 2.5, 0], [2.5, 2.5, 0], [0, 0, 1.0]]
    # (block-diagonal: rank-1 2x2 block with eigenvalues {5, 0}, plus {1.0}).
    # Eigenvalues = {5, 1, 0} -> PR = (5+1)^2 / (25+1) = 36/26 = 18/13.
    col0 = np.array([2.0, -2.0, 1.0, -1.0, 0.0])
    col2 = np.array([1.0, 1.0, -1.0, -1.0, 0.0])
    data = np.column_stack([col0, col0, col2])
    assert dimensionality.participation_ratio(data) == pytest.approx(18.0 / 13.0, rel=1e-9)


def test_independent_columns_at_scale_is_close_to_n():
    # Statistical sanity check at a more realistic scale: many samples, many
    # independent columns -> PR should approach N (not exactly, due to finite
    # sampling noise, but well above N/2 for a comfortably large sample count).
    rng = np.random.default_rng(0)
    n_samples, n_neurons = 5000, 20
    data = rng.normal(size=(n_samples, n_neurons))
    pr = dimensionality.participation_ratio(data)
    assert pr > 0.8 * n_neurons


def test_degenerate_zero_variance_input_returns_zero_not_nan():
    data = np.ones((10, 5))
    assert dimensionality.participation_ratio(data) == 0.0
