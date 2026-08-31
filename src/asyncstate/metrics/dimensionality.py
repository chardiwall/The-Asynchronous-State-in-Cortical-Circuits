"""Effective dimensionality of population activity.

Not SOM-sourced (unlike the rest of `asyncstate.metrics`) -- this is a standard
reservoir-computing / population-analysis metric, added to give a concrete,
quantitative answer to "how redundant is this population's activity" when
comparing the paper's network against the `--reservoir` variant (see
experiments/experiment2_binary_network.py, experiments/experiment3_spiking_network.py
`--reservoir`).
"""
from __future__ import annotations

import numpy as np


def participation_ratio(activity_matrix: np.ndarray) -> float:
    """Participation ratio (effective dimensionality) of a population's activity.

        PR = (sum(eigenvalues))^2 / sum(eigenvalues^2)

    where `eigenvalues` are the eigenvalues of the covariance matrix of
    `activity_matrix`'s columns (neurons) across its rows (time samples/trials).

    `PR ~= 1` means activity is dominated by a single shared mode (neurons are
    redundant/highly correlated); `PR ~= N` (the number of columns) means variance
    is spread evenly across all neurons (maximally diverse, independent activity).
    Degenerate input (zero variance everywhere) returns `0.0` rather than `NaN`.
    """
    activity_matrix = np.asarray(activity_matrix, dtype=float)
    cov = np.cov(activity_matrix, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(np.atleast_2d(cov))
    # numerical noise can push near-zero eigenvalues slightly negative
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    denom = np.sum(eigenvalues**2)
    if denom == 0.0:
        return 0.0
    return float(np.sum(eigenvalues) ** 2 / denom)
