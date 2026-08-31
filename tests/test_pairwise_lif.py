"""Tests for asyncstate.models.pairwise_lif (SOM p.19, Fig. 1 main text; Experiment 1)."""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate.models import pairwise_lif as model

BASE_CONFIG = {
    "neuron": {"tau_m_ms": 10.0, "theta_mV": 20.0, "v_reset_mV": 10.0, "t_refrac_ms": 2.0},
    "synapse": {"tau_s_ms": 5.0, "epsp_peak_mV": 0.75, "ipsp_peak_mV": -0.75},
    "simulation": {"dt_ms": 0.1, "seed": 0},
}


def test_silent_neuron_never_spikes():
    t, v = model.simulate_single_psp(J=0.0, config=BASE_CONFIG)
    assert np.all(v < BASE_CONFIG["neuron"]["theta_mV"])
    assert np.allclose(v, 0.0, atol=1e-9)


def test_calibrated_epsp_hits_the_target_peak_in_the_full_simulation():
    from asyncstate import calibration

    tau_m = BASE_CONFIG["neuron"]["tau_m_ms"]
    tau_s = BASE_CONFIG["synapse"]["tau_s_ms"]
    J = calibration.solve_synaptic_weight(tau_m=tau_m, tau_s=tau_s, target_peak_mV=0.75)
    t, v = model.simulate_single_psp(J=J, config=BASE_CONFIG)
    assert v.max() == pytest.approx(0.75, rel=0.02)


@pytest.mark.slow
def test_output_correlation_increases_with_shared_input_fraction():
    from asyncstate.metrics import activity, correlation

    def output_corr(result: model.PairwiseLifResult, duration_s: float, dt: float = 0.001, T: float = 0.05) -> float:
        n_bins = int(duration_s / dt)
        kernel = activity.square_kernel(T=T, dt=dt)
        acts = []
        for spikes in result.spikes_post:
            s = np.zeros(n_bins)
            idx = np.clip((spikes / dt).astype(int), 0, n_bins - 1)
            s[idx] = 1.0
            acts.append(activity.local_activity(s, dt=dt, kernel=kernel))
        return correlation.correlation_coefficient(acts[0], acts[1])

    rng = np.random.default_rng(0)
    duration_s = 100.0
    config = {
        **BASE_CONFIG,
        "panel_b": {"n_e": 250, "input_rate_hz": 5.0},
        "simulation": {**BASE_CONFIG["simulation"], "length_s": duration_s},
    }

    result_low = model.simulate_pair_shared_fraction(p=0.0, config=config, rng=rng)
    result_high = model.simulate_pair_shared_fraction(p=0.3, config=config, rng=rng)

    r_low = output_corr(result_low, duration_s)
    r_high = output_corr(result_high, duration_s)
    assert r_high > r_low  # matches the Fig. 1B trend: output correlation grows with p
