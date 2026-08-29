"""Tests for asyncstate.models.fig2_binary_network (SOM p.18, Fig. 2 main text)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.models import fig2_binary_network as model

BASE_CONFIG = {
    "architecture": {"p": 0.2, "m_X": 0.1, "theta": 1.0, "tau_ms": 10.0},
    "couplings": {"j_EE": 5.0, "j_EI": -10.0, "j_IE": 5.0, "j_II": -9.0, "j_IX": 4.0, "j_EX": 5.0},
    "sampling": {"SR_instantaneous": 1, "SR_lagged": 16},
}


def test_recording_spacing_matches_the_configured_sampling_rate():
    # SOM p.18: the population state is recorded SR times per tau (independent of the
    # elementary update step dt = tau/(3N)); SR=16 ("lagged") gives samples spaced
    # 1/16 tau apart. Use a small N so this is fast, and enough n_tau for many samples.
    N = 64
    rng = np.random.default_rng(0)
    result = model.simulate(N=N, n_tau=4, config=BASE_CONFIG, rng=rng, sampling_rate="lagged")
    assert len(result.sample_times_tau) > 1
    dt_actual = np.diff(result.sample_times_tau).mean()
    SR = BASE_CONFIG["sampling"]["SR_lagged"]
    assert dt_actual == pytest.approx(1.0 / SR, rel=1e-2)


def test_update_rule_matches_eq5_7_on_a_hand_built_deterministic_network():
    # N=1 (one E, one I, one X neuron). Connectivity is supplied explicitly so the
    # update is fully deterministic and hand-checkable against SOM eq. 5-7 (p.6-7).
    J = {
        ("E", "E"): np.array([[0.0]]),
        ("E", "I"): np.array([[-10.0]]),
        ("E", "X"): np.array([[5.0]]),
    }
    theta = 1.0
    # sigma_X=1, sigma_E=0, sigma_I=0 initially:
    #   h_E = j_EX * sigma_X + j_EE * sigma_E + j_EI * sigma_I - theta = 5*1 - 1 = 4 > 0
    # -> the E neuron should be set to 1 on this update.
    new_sigma_e = model.step_from_connectivity(
        sigma_e=np.array([0.0]),
        sigma_i=np.array([0.0]),
        sigma_x=np.array([1.0]),
        J=J,
        theta=theta,
        neuron="E",
        index=0,
    )
    assert new_sigma_e == 1.0

    # Now with sigma_X=0: h_E = -1 < 0 -> the E neuron should be set to 0.
    new_sigma_e_off = model.step_from_connectivity(
        sigma_e=np.array([0.0]),
        sigma_i=np.array([0.0]),
        sigma_x=np.array([0.0]),
        J=J,
        theta=theta,
        neuron="E",
        index=0,
    )
    assert new_sigma_e_off == 0.0


@pytest.mark.slow
def test_population_averaged_correlation_decreases_with_network_size():
    from asyncstate.metrics import correlation

    rng = np.random.default_rng(0)
    mean_abs_corrs = []
    for N in (64, 256, 1024):
        result = model.simulate(N=N, n_tau=1000, config=BASE_CONFIG, rng=rng)
        e = result.states_e  # (n_samples, N)
        pair_corrs = []
        for i, j in zip(range(0, 60, 2), range(1, 60, 2)):
            # a neuron that never changed state across the recorded samples gives a
            # degenerate (zero-variance) correlation; skip those pairs rather than
            # letting a single unlucky sparse-activity neuron NaN out the average.
            if e[:, i].std() == 0 or e[:, j].std() == 0:
                continue
            pair_corrs.append(correlation.correlation_coefficient(e[:, i], e[:, j]))
        assert len(pair_corrs) > 0
        mean_abs_corrs.append(float(np.mean(np.abs(pair_corrs))))
    # matches the paper's ~1/N scaling direction (SOM section 1.3; Fig. 2C), not the
    # exact slope, on deliberately small N values for a fast smoke test.
    assert mean_abs_corrs[-1] < mean_abs_corrs[0]
