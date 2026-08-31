"""Tests for asyncstate.models.binary_network (SOM p.18, Fig. 2 main text; Experiment 2)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.models import binary_network as model

BASE_CONFIG = {
    "architecture": {"p": 0.2, "m_X": 0.1, "theta": 1.0, "tau_ms": 10.0},
    "couplings": {"j_EE": 5.0, "j_EI": -10.0, "j_IE": 5.0, "j_II": -9.0, "j_IX": 4.0, "j_EX": 5.0},
    "sampling": {"SR_instantaneous": 1, "SR_lagged": 16},
}


def test_input_p_none_matches_omitting_the_argument():
    # default behavior must be exactly preserved when input_p is not passed at all
    # vs. explicitly passed as None (the two should be indistinguishable call sites).
    N = 16
    rng_a = np.random.default_rng(3)
    J_a = model.build_connectivity(N, BASE_CONFIG, rng_a)
    rng_b = np.random.default_rng(3)
    J_b = model.build_connectivity(N, BASE_CONFIG, rng_b, input_p=None)
    for key in J_a:
        assert np.array_equal(J_a[key], J_b[key])


def test_input_p_leaves_recurrent_connectivity_and_weights_bit_identical():
    # --reservoir mode's whole premise is that it doesn't touch E-E/E-I/I-E/I-I;
    # this checks that guarantee directly, not just by code inspection.
    N = 32
    rng_default = np.random.default_rng(7)
    J_default = model.build_connectivity(N, BASE_CONFIG, rng_default)
    rng_reservoir = np.random.default_rng(7)
    J_reservoir = model.build_connectivity(N, BASE_CONFIG, rng_reservoir, input_p=1.0)
    for key in (("E", "E"), ("E", "I"), ("I", "E"), ("I", "I")):
        assert np.array_equal(J_default[key], J_reservoir[key])


def test_input_p_controls_input_connectivity_density():
    N = 200
    rng = np.random.default_rng(0)
    J_dense = model.build_connectivity(N, BASE_CONFIG, rng, input_p=1.0)
    assert np.all(J_dense[("E", "X")] != 0.0)
    assert np.all(J_dense[("I", "X")] != 0.0)

    rng = np.random.default_rng(0)
    J_sparse = model.build_connectivity(N, BASE_CONFIG, rng, input_p=0.2)
    density = np.mean(J_sparse[("E", "X")] != 0.0)
    assert density == pytest.approx(0.2, abs=0.05)


def test_input_p_rescales_weight_to_preserve_aggregate_input_drive():
    # E[row sum] = N * connection_prob * weight; should match between a dense
    # reservoir-style input pathway and the default sparse one, up to sampling
    # noise (the default case's per-row connection count is itself random).
    N = 5000
    rng_default = np.random.default_rng(1)
    J_default = model.build_connectivity(N, BASE_CONFIG, rng_default)
    rng_reservoir = np.random.default_rng(2)
    J_reservoir = model.build_connectivity(N, BASE_CONFIG, rng_reservoir, input_p=1.0)

    default_drive = J_default[("E", "X")].sum(axis=1).mean()
    reservoir_drive = J_reservoir[("E", "X")].sum(axis=1).mean()
    assert reservoir_drive == pytest.approx(default_drive, rel=0.1)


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


def test_simulate_external_activity_none_is_unchanged_from_before():
    # Golden reference captured from the pre-feature implementation (N=16, n_tau=4,
    # seed=0, sampling_rate="instantaneous").
    rng = np.random.default_rng(0)
    result = model.simulate(N=16, n_tau=4, config=BASE_CONFIG, rng=rng, sampling_rate="instantaneous")
    assert int(result.states_e.sum()) == 21
    assert int(result.states_i.sum()) == 12
    assert int(result.states_x.sum()) == 4


def test_simulate_with_reconstructed_external_activity_matches_the_default_path():
    # Reconstruct the exact boolean (n_steps, N) array the default path implicitly
    # uses (x_draws[step] < m_X for each step/neuron), consuming `rng` in the same
    # order build_connectivity + the async draws would (connectivity first, then
    # pop_choice/idx_choice/x_draws) -- passing it explicitly must reproduce the
    # identical golden result above.
    N, n_tau = 16, 4
    n_steps = n_tau * 3 * N
    m_X = BASE_CONFIG["architecture"]["m_X"]

    reconstruction_rng = np.random.default_rng(0)
    model.build_connectivity(N, BASE_CONFIG, reconstruction_rng)  # advance past connectivity draws
    reconstruction_rng.integers(0, 3, size=n_steps)  # pop_choice
    idx_choice = reconstruction_rng.integers(0, N, size=n_steps)
    x_draws = reconstruction_rng.random(n_steps)
    external_activity = np.zeros((n_steps, N), dtype=bool)
    external_activity[np.arange(n_steps), idx_choice] = x_draws < m_X

    rng = np.random.default_rng(0)
    result = model.simulate(
        N=N, n_tau=n_tau, config=BASE_CONFIG, rng=rng,
        sampling_rate="instantaneous", external_activity=external_activity,
    )
    assert int(result.states_e.sum()) == 21
    assert int(result.states_i.sum()) == 12
    assert int(result.states_x.sum()) == 4


def test_simulate_with_all_zero_external_activity_leaves_x_population_silent():
    N, n_tau = 16, 4
    n_steps = n_tau * 3 * N
    external_activity = np.zeros((n_steps, N), dtype=bool)

    rng = np.random.default_rng(0)
    result = model.simulate(
        N=N, n_tau=n_tau, config=BASE_CONFIG, rng=rng,
        sampling_rate="instantaneous", external_activity=external_activity,
    )
    assert int(result.states_x.sum()) == 0
