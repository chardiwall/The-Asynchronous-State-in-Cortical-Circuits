"""Local activity estimate n_i(t; T): a spike train convolved with a normalized kernel.

SOM section 2.3.4 (p.24-25), eq. 34:

    n_i(t; T) = K_T(t) * s_i(t)

where s_i(t) is the binary spike train (1 if there is a spike in (t, t+dt), else 0,
dt = 1 ms per SOM) and K_T is normalized to unit area, so n_i(t; T) has units of
firing rate. A **square kernel** (height 1/T on [0, T), zero elsewhere) is used for
simulated spike trains (Fig. 1, Fig. 3 of the main text); a **Gaussian kernel** (std T)
is used for in-vivo data (Fig. 4) -- kept here for generality even though no in-vivo
dataset/script exists in this repo yet.
"""
from __future__ import annotations

import numpy as np


def square_kernel(T: float, dt: float) -> np.ndarray:
    """Normalized square kernel of width `T`, sampled at resolution `dt`.

    Height 1/T over [0, T); the returned array's sum times `dt` equals 1.
    """
    n = max(1, int(round(T / dt)))
    return np.full(n, 1.0 / T)


def gaussian_kernel(std: float, dt: float, n_std: float = 4.0) -> np.ndarray:
    """Normalized Gaussian kernel with standard deviation `std`, sampled at resolution
    `dt` and truncated at `n_std` standard deviations on each side.
    """
    half_width = max(1, int(round(n_std * std / dt)))
    x = (np.arange(-half_width, half_width + 1)) * dt
    kernel = np.exp(-0.5 * (x / std) ** 2)
    kernel /= kernel.sum() * dt
    return kernel


def local_activity(spike_train: np.ndarray, dt: float, kernel: np.ndarray) -> np.ndarray:
    """Convolve a binary spike train (eq. 34) with `kernel`.

    Returns an array the same length as `spike_train`, with units of 1/dt (e.g.
    spikes/s if `dt` is in seconds and `kernel` is unit-area).
    """
    spike_train = np.asarray(spike_train, dtype=float)
    return np.convolve(spike_train, kernel, mode="same")


def mean_rate(spike_train: np.ndarray, dt: float) -> float:
    """Mean firing rate over the whole spike train (SOM eq. 37): time average of the
    (unfiltered) spike train, divided by `dt`.
    """
    spike_train = np.asarray(spike_train, dtype=float)
    return float(spike_train.mean() / dt)
