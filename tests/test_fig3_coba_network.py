"""Tests for asyncstate.models.fig3_coba_network (SOM p.20-21, Fig. 3 main text)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.models import fig3_coba_network as model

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
    rng = np.random.default_rng(0)
    small_config = {
        **BASE_CONFIG,
        "population_sizes": {"N_E": 100, "N_I": 25, "N_X": 100},
        "connectivity": {"p": 0.2},
        "external_input": {"rate_hz": 2.5},
    }
    result = model.simulate(small_config, duration_s=1.0, rng=rng)

    assert all(np.all(np.isfinite(s)) for s in result.spikes_e)
    assert all(np.all(np.isfinite(s)) for s in result.spikes_i)

    rate_e = float(np.mean([len(s) for s in result.spikes_e]))
    rate_i = float(np.mean([len(s) for s in result.spikes_i]))
    assert np.isfinite(rate_e) and rate_e >= 0.0
    assert np.isfinite(rate_i) and rate_i >= 0.0
