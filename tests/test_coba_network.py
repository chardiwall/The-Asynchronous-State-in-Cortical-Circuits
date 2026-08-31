"""Tests for asyncstate.models.coba_network (SOM p.20-21, Fig. 3 main text;
Experiments 3 and 4)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.models import coba_network as model

BASE_CONFIG = {
    "neuron": {
        "Cm_nF": 0.25, "gL_nS": 16.7, "VL_mV": -70.0, "theta_mV": -50.0,
        "VR_mV": -60.0, "t_refrac_E_ms": 2.0, "t_refrac_I_ms": 1.0,
    },
    "synapse": {
        "V_rev_E_mV": 0.0, "V_rev_X_mV": 0.0, "V_rev_I_mV": -80.0,
        "g_EE_nS": 2.4, "g_EI_nS": 40.0, "g_IE_nS": 4.8, "g_II_nS": 40.0,
        "g_EX_nS": 5.4, "g_IX_nS": 5.4, "g_std_fraction": 0.5,
        "tau_r_ms": 1.0, "tau_d_ms": 5.0, "tau_tilde_ms": 1.0,
    },
    "integration": {"method": "rk2", "dt_ms": 0.05},
    "delays": {
        "excitatory_ms": [0.5, 1.5], "inhibitory_ms": [0.1, 0.9], "resolution_ms": 0.05,
    },
}


def test_input_p_none_matches_omitting_the_argument():
    config = {**BASE_CONFIG, "population_sizes": {"N_E": 20, "N_I": 5, "N_X": 20}, "connectivity": {"p": 0.2}}
    rng_a = np.random.default_rng(3)
    net_a = model.build_network(config, rng_a)
    rng_b = np.random.default_rng(3)
    net_b = model.build_network(config, rng_b, input_p=None)
    for key in net_a["proj"]:
        assert np.array_equal(net_a["proj"][key]["connected"], net_b["proj"][key]["connected"])
        assert np.array_equal(net_a["proj"][key]["g_uS"], net_b["proj"][key]["g_uS"])


def test_input_p_leaves_recurrent_projections_bit_identical():
    # --reservoir mode's whole premise is that it doesn't touch E-E/E-I/I-E/I-I;
    # this checks that guarantee directly, not just by code inspection.
    config = {**BASE_CONFIG, "population_sizes": {"N_E": 20, "N_I": 5, "N_X": 20}, "connectivity": {"p": 0.2}}
    rng_default = np.random.default_rng(7)
    net_default = model.build_network(config, rng_default)
    rng_reservoir = np.random.default_rng(7)
    net_reservoir = model.build_network(config, rng_reservoir, input_p=1.0)
    for key in (("E", "E"), ("E", "I"), ("I", "E"), ("I", "I")):
        P_default = net_default["proj"][key]
        P_reservoir = net_reservoir["proj"][key]
        assert np.array_equal(P_default["connected"], P_reservoir["connected"])
        assert np.array_equal(P_default["g_uS"], P_reservoir["g_uS"])
        assert np.array_equal(P_default["delay_steps"], P_reservoir["delay_steps"])


def test_input_p_controls_input_connectivity_density():
    config = {**BASE_CONFIG, "population_sizes": {"N_E": 50, "N_I": 20, "N_X": 50}, "connectivity": {"p": 0.2}}
    rng = np.random.default_rng(0)
    net = model.build_network(config, rng, input_p=1.0)
    assert np.all(net["proj"][("E", "X")]["connected"])
    assert np.all(net["proj"][("I", "X")]["connected"])

    rng = np.random.default_rng(0)
    net_sparse = model.build_network(config, rng, input_p=0.2)
    density = np.mean(net_sparse["proj"][("E", "X")]["connected"])
    assert density == pytest.approx(0.2, abs=0.05)


def test_input_p_rescales_weight_to_preserve_aggregate_input_drive():
    config = {**BASE_CONFIG, "population_sizes": {"N_E": 2000, "N_I": 500, "N_X": 2000}, "connectivity": {"p": 0.2}}
    rng_default = np.random.default_rng(1)
    net_default = model.build_network(config, rng_default)
    rng_reservoir = np.random.default_rng(2)
    net_reservoir = model.build_network(config, rng_reservoir, input_p=1.0)

    default_drive = net_default["proj"][("E", "X")]["g_uS"].sum(axis=1).mean()
    reservoir_drive = net_reservoir["proj"][("E", "X")]["g_uS"].sum(axis=1).mean()
    assert reservoir_drive == pytest.approx(default_drive, rel=0.1)


def test_neuron_with_zero_synaptic_input_relaxes_to_the_leak_potential():
    t, v = model.simulate_single_neuron_no_input(v0_mV=-55.0, duration_ms=200.0, config=BASE_CONFIG)
    assert v[-1] == pytest.approx(BASE_CONFIG["neuron"]["VL_mV"], abs=0.5)


def test_gating_variable_matches_the_double_exponential_closed_form():
    syn = BASE_CONFIG["synapse"]
    tau_r, tau_d, tau_tilde = syn["tau_r_ms"], syn["tau_d_ms"], syn["tau_tilde_ms"]
    t, s = model.simulate_gating_variable(spike_time_ms=0.0, duration_ms=30.0, config=BASE_CONFIG)
    # Closed form for tau_d ds/dt = x - s, tau_r dx/dt = tau_tilde*delta(t) - x
    # (tau_r != tau_d): s(t) = tau_tilde/(tau_d - tau_r) * [exp(-t/tau_d) - exp(-t/tau_r)].
    # Derived directly from the ODE (see plan doc), independent of the implementation.
    expected = tau_tilde / (tau_d - tau_r) * (np.exp(-t / tau_d) - np.exp(-t / tau_r))
    assert np.allclose(s, expected, atol=1e-3)


def test_refractory_period_prevents_immediate_respike():
    spike_times = model.simulate_single_neuron_forced_spikes(
        drive_nA=10.0, duration_ms=50.0, refractory_ms=2.0, config=BASE_CONFIG,
    )
    isis = np.diff(spike_times)
    assert np.all(isis >= 2.0 - 1e-9)


@pytest.mark.slow
def test_small_network_smoke_run_produces_finite_positive_rates():
    # SOM's synaptic conductances (g_EE=2.4 nS etc.) are absolute values calibrated for
    # the paper's N_E=4000 network, not expressed relative to N. At N_E=100 (40x
    # smaller, same p=0.2 connectivity) each neuron has 40x fewer synapses, so with the
    # literal conductances this network is silent (verified: exactly 0 spikes over 1s,
    # mean subthreshold V ~6 mV below threshold) -- not what "produces finite positive
    # rates" should be testing. A conductance scale factor (found empirically in
    # experiments/experiment3_spiking_network.py, which needs the same compensation
    # for its dev-scale run) is applied here too so this smoke test actually
    # exercises spiking activity.
    scale = 7.0
    g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
    rng = np.random.default_rng(0)
    small_config = {
        **BASE_CONFIG,
        "synapse": {**BASE_CONFIG["synapse"], **{k: BASE_CONFIG["synapse"][k] * scale for k in g_keys}},
        "population_sizes": {"N_E": 100, "N_I": 25, "N_X": 100},
        "connectivity": {"p": 0.2},
        "external_input": {"rate_hz": 2.5},
    }
    result = model.simulate(small_config, duration_s=1.0, rng=rng)

    assert all(np.all(np.isfinite(s)) for s in result.spikes_e)
    assert all(np.all(np.isfinite(s)) for s in result.spikes_i)

    rate_e = float(np.mean([len(s) for s in result.spikes_e]))
    rate_i = float(np.mean([len(s) for s in result.spikes_i]))
    assert np.isfinite(rate_e) and rate_e > 0.0
    assert np.isfinite(rate_i) and rate_i > 0.0


def _small_dev_config():
    scale = 7.0
    g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
    return {
        **BASE_CONFIG,
        "synapse": {**BASE_CONFIG["synapse"], **{k: BASE_CONFIG["synapse"][k] * scale for k in g_keys}},
        "population_sizes": {"N_E": 100, "N_I": 25, "N_X": 100},
        "connectivity": {"p": 0.2},
        "external_input": {"rate_hz": 2.5},
    }


def test_simulate_external_activity_none_is_unchanged_from_before():
    # Golden reference captured from the pre-feature implementation (seed=0, N_E=100,
    # N_I=25, N_X=100, duration=1.0s, DEV_CONDUCTANCE_SCALE=7x) -- this must not move
    # when `external_activity` defaults to None, since that path still generates its
    # own ext_spikes internally exactly as before.
    rng = np.random.default_rng(0)
    result = model.simulate(_small_dev_config(), duration_s=1.0, rng=rng)
    assert sum(len(s) for s in result.spikes_e) == 184
    assert sum(len(s) for s in result.spikes_i) == 126


def test_simulate_with_reconstructed_external_activity_matches_the_default_path():
    # Reconstructing the exact same ext_spikes array the default path would have
    # generated internally (same seed, same formula, and -- crucially -- consuming
    # `rng` in the same order: build_network's connectivity draws happen before
    # ext_spikes's draws) and passing it explicitly via `external_activity` must
    # reproduce the identical golden result above -- confirming the new parameter is a
    # drop-in substitute, not a second, independent source of randomness.
    config = _small_dev_config()
    dt_ms = config["integration"]["dt_ms"]
    n_steps = int(round(1.0 * 1000.0 / dt_ms))
    N_X = config["population_sizes"]["N_X"]
    p_spike_x = config["external_input"]["rate_hz"] * dt_ms / 1000.0

    reconstruction_rng = np.random.default_rng(0)
    model.build_network(config, reconstruction_rng, input_p=None)  # advance past connectivity draws
    external_activity = reconstruction_rng.random((n_steps, N_X)) < p_spike_x

    rng = np.random.default_rng(0)
    result = model.simulate(config, duration_s=1.0, rng=rng, external_activity=external_activity)
    assert sum(len(s) for s in result.spikes_e) == 184
    assert sum(len(s) for s in result.spikes_i) == 126


def test_simulate_with_all_zero_external_activity_produces_no_spikes():
    # With zero external drive for the entire run and no other source of excitation
    # (all neurons start at rest, V=VL), a purely recurrent E/I network has nothing to
    # kick any neuron over threshold -- it must stay completely silent.
    config = _small_dev_config()
    dt_ms = config["integration"]["dt_ms"]
    n_steps = int(round(1.0 * 1000.0 / dt_ms))
    N_X = config["population_sizes"]["N_X"]
    external_activity = np.zeros((n_steps, N_X), dtype=bool)

    rng = np.random.default_rng(0)
    result = model.simulate(config, duration_s=1.0, rng=rng, external_activity=external_activity)
    assert sum(len(s) for s in result.spikes_e) == 0
    assert sum(len(s) for s in result.spikes_i) == 0


def _small_voltage_clamp_config():
    scale = 7.0
    g_keys = ("g_EE_nS", "g_EI_nS", "g_IE_nS", "g_II_nS", "g_EX_nS", "g_IX_nS")
    return {
        **BASE_CONFIG,
        "synapse": {**BASE_CONFIG["synapse"], **{k: BASE_CONFIG["synapse"][k] * scale for k in g_keys}},
        "population_sizes": {"N_E": 20, "N_I": 5, "N_X": 20},
        "connectivity": {"p": 0.2},
        "external_input": {"rate_hz": 2.5},
        "voltage_clamp": {"duration_s": 0.05},
    }


def test_simulate_voltage_clamp_external_activity_none_is_unchanged_from_before():
    # Golden reference captured from the pre-feature implementation (seed=0, N_E=20,
    # N_I=5, N_X=20, i_app_nA=0.3, n_pairs=3, voltage_clamp.duration_s=0.05).
    rng = np.random.default_rng(0)
    result = model.simulate_voltage_clamp(_small_voltage_clamp_config(), i_app_nA=0.3, n_pairs=3, rng=rng)
    V = result.recorded_v["E"]
    assert float(V.mean()) == pytest.approx(-56.877650622696734)


def test_simulate_voltage_clamp_with_reconstructed_external_activity_matches_the_default_path():
    config = _small_voltage_clamp_config()
    dt_ms = config["integration"]["dt_ms"]
    duration_s = config["voltage_clamp"]["duration_s"]
    n_steps = int(round(duration_s * 1000.0 / dt_ms))
    N_X = config["population_sizes"]["N_X"]
    p_spike_x = config["external_input"]["rate_hz"] * dt_ms / 1000.0

    reconstruction_rng = np.random.default_rng(0)
    model.build_network(config, reconstruction_rng, input_p=None)
    external_activity = reconstruction_rng.random((n_steps, N_X)) < p_spike_x

    rng = np.random.default_rng(0)
    result = model.simulate_voltage_clamp(
        config, i_app_nA=0.3, n_pairs=3, rng=rng, external_activity=external_activity
    )
    V = result.recorded_v["E"]
    assert float(V.mean()) == pytest.approx(-56.877650622696734)
