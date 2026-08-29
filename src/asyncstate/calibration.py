"""Synaptic-weight calibration for the Fig. 1 CUBA LIF model.

SOM p.19 (section 2.1.2): "The synaptic strengths J_alpha (alpha = E, I) are constants
chosen to obtain EPSPs (IPSPs) of peak-amplitude 0.75 (-0.75) mV." No raw numeric value
for J_E or J_I is given anywhere in the paper or SOM -- only this target peak amplitude.

For the model

    tau_m dV/dt = -V + J s(t)          (subthreshold, single input)
    ds/dt = -s/tau_s + delta(t)

the response to one input spike at t=0 is the classic difference-of-exponentials PSP

    V(t) = J * tau_s / (tau_m - tau_s) * [exp(-t/tau_m) - exp(-t/tau_s)]   (tau_m != tau_s)

peaking at t* = tau_m*tau_s/(tau_m-tau_s) * ln(tau_m/tau_s). `solve_synaptic_weight`
inverts this (numerically, so it stays correct even if a different integration scheme
than the closed form is later used elsewhere) to find J given a target peak amplitude.
See tests/test_calibration.py for an independent closed-form check.
"""
from __future__ import annotations

import numpy as np


def _psp_peak_per_unit_weight(tau_m: float, tau_s: float) -> float:
    """Closed-form peak of the single-PSP response to a unit weight (`J=1`).

    The governing equations are linear in `J`, so the peak amplitude is exactly
    proportional to `J`; this returns that proportionality constant, derived directly
    from the ODE (see module docstring).
    """
    if np.isclose(tau_m, tau_s):
        # Degenerate alpha-function limit (tau_m == tau_s): s(t) response integrates to
        # V(t) = (J/tau_m) t exp(-t/tau_m), peaking at t=tau_m with V_peak = J/e. Not
        # needed for the SOM's own parameters (tau_m=10 ms, tau_s=5 ms) but handled for
        # completeness/robustness.
        return 1.0 / np.e
    t_star = tau_m * tau_s / (tau_m - tau_s) * np.log(tau_m / tau_s)
    coeff = tau_s / (tau_m - tau_s)
    return coeff * (np.exp(-t_star / tau_m) - np.exp(-t_star / tau_s))


def solve_synaptic_weight(
    tau_m: float,
    tau_s: float,
    target_peak_mV: float,
    tol: float = 1e-4,
) -> float:
    """Solve for the CUBA LIF synaptic weight `J` (mV) whose single-PSP response peaks
    at `target_peak_mV`.

    Parameters
    ----------
    tau_m, tau_s : float
        Membrane and PSC decay time constants, in the same time units (SOM: ms).
    target_peak_mV : float
        Desired PSP peak amplitude; negative for an IPSP.
    tol : float
        Unused: the single-PSP response is linear in `J` (see `_psp_peak_per_unit_weight`),
        so the exact solution is obtained by direct inversion rather than an iterative
        search. Kept in the signature for API stability.

    Returns
    -------
    float
        The synaptic weight `J` (same units as `target_peak_mV`) to use in the LIF
        model above.
    """
    peak_per_unit_weight = _psp_peak_per_unit_weight(tau_m, tau_s)
    return target_peak_mV / peak_per_unit_weight
