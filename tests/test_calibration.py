"""Tests for asyncstate.calibration (SOM p.19: JE, JI chosen for +-0.75 mV PSP peaks).

Independent oracle (derived directly from the ODE, not from asyncstate's own
implementation): for the CUBA LIF + kick-and-decay-PSC model

    tau_m dV/dt = -V + J s(t),      ds/dt = -s/tau_s + delta(t),

the response to a single input spike at t=0 is the classic difference-of-exponentials
PSP

    V(t) = J * tau_s/(tau_m - tau_s) * [exp(-t/tau_m) - exp(-t/tau_s)]   (tau_m != tau_s)

peaking at t* = tau_m*tau_s/(tau_m-tau_s) * ln(tau_m/tau_s). For the SOM's own values
(tau_m=10 ms, tau_s=5 ms) this works out to t*=10*5/5*ln(2)=6.931 ms and a peak-to-J
ratio of exactly 0.25, so a 0.75 mV target implies J=3.0 mV.
"""
from __future__ import annotations

import numpy as np
import pytest

from asyncstate import calibration


def _analytic_psp_peak(J: float, tau_m: float, tau_s: float) -> float:
    t_star = tau_m * tau_s / (tau_m - tau_s) * np.log(tau_m / tau_s)
    coeff = J * tau_s / (tau_m - tau_s)
    return coeff * (np.exp(-t_star / tau_m) - np.exp(-t_star / tau_s))


def test_oracle_matches_hand_derivation_for_the_soms_time_constants():
    # Pure math sanity check of the oracle itself -- no dependency on asyncstate.
    tau_m, tau_s = 10.0, 5.0
    assert _analytic_psp_peak(J=1.0, tau_m=tau_m, tau_s=tau_s) == pytest.approx(0.25, rel=1e-6)


def test_solve_synaptic_weight_reproduces_target_epsp_peak():
    tau_m, tau_s = 10.0, 5.0
    target_peak_mV = 0.75
    J = calibration.solve_synaptic_weight(tau_m=tau_m, tau_s=tau_s, target_peak_mV=target_peak_mV)
    assert J == pytest.approx(target_peak_mV / 0.25, rel=1e-3)  # == 3.0 mV
    assert _analytic_psp_peak(J, tau_m, tau_s) == pytest.approx(target_peak_mV, rel=1e-3)


def test_solve_synaptic_weight_handles_the_negative_ipsp_target():
    tau_m, tau_s = 10.0, 5.0
    J = calibration.solve_synaptic_weight(tau_m=tau_m, tau_s=tau_s, target_peak_mV=-0.75)
    assert J < 0
    assert _analytic_psp_peak(J, tau_m, tau_s) == pytest.approx(-0.75, rel=1e-3)
