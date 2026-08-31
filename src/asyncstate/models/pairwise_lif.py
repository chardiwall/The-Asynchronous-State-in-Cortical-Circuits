"""Fig. 1 (main text): feed-forward network of current-based (CUBA) leaky
integrate-and-fire neurons (SOM p.19, section 2.1.2, "Figure 1 (main text).").

    tau_m dV/dt = -V + JE * sum_i sE_i(t) - JI * sum_i sI_i(t)      (if V < theta)
    ds/dt = -s/tau_s + sum_spikes delta(t - t_spike)

tau_m = 10 ms, theta = 20 mV, reset to 10 mV, absolute refractory 2 ms, tau_s = 5 ms.
JE, JI are calibrated via `asyncstate.calibration.solve_synaptic_weight` to give
+-0.75 mV EPSP/IPSP peaks (see configs/experiment1_pairwise_lif.yaml).

Implementation note: the temporal recursion below (`_simulate_lif_trace`) is a plain
NumPy loop rather than `jax.lax.scan`/`bp.DSRunner`. This was a deliberate, measured
choice, not a stylistic one: on the `jax`/`jaxlib` version resolved by this
environment's package index (0.11.1 -- the newest available here; a very early JAX
release), `jax.lax.scan` over a single scalar-carry recursion showed roughly quadratic
wall-clock scaling with sequence length (100k steps: ~4s; 300k steps: ~39s), making the
1M-step traces needed for a 100s Fig. 1 run impractically slow (would not finish in a
reasonable time). A plain Python/NumPy loop over the same recursion runs 1M steps in
well under a second on this machine. This module's math (closed-form exponential-Euler
update, see `_simulate_lif_trace`) is unchanged either way; only the execution
mechanism moved from `jax.lax.scan` to NumPy. See the plan doc / implementation notes
for the same consideration applied to Fig. 2 and Fig. 3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asyncstate import calibration
from asyncstate.inputs import correlated_poisson


@dataclass
class PairwiseLifResult:
    """Plain-numpy container for one Fig. 1 simulation run."""

    spikes_post: list[np.ndarray]        # spike times (s), one array per post-synaptic cell
    inputs_e: list[list[np.ndarray]]     # per-cell list of E input spike-time arrays
    inputs_i: list[list[np.ndarray]]     # per-cell list of I input spike-time arrays (E+I case only)
    config: dict


@dataclass
class PairwiseLifTraceResult:
    """Full per-cell traces for one CUBA LIF run (SOM p.19), for the illustrative
    Fig. 1C/F raster+current+voltage panels and for computing the current correlation
    `c` in panels B/E. Produced by `simulate_single_trial_traces`.
    """

    t_ms: np.ndarray             # time axis, ms
    V_mV: np.ndarray             # membrane potential, mV
    current_E: np.ndarray        # excitatory drive JE*sE(t), mV-equivalent units
    current_I: np.ndarray        # inhibitory drive JI*sI(t) (positive magnitude)
    current_total: np.ndarray    # JE*sE(t) - JI*sI(t), i.e. the net drive into the V-ODE
    spike_times_s: np.ndarray    # output spike times, s


def _simulate_lif_trace(
    spike_counts_e: np.ndarray,
    spike_counts_i: np.ndarray,
    JE: float,
    JI: float,
    tau_m: float,
    tau_s: float,
    theta: float,
    v_reset: float,
    t_refrac: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Core CUBA LIF integrator (SOM p.19).

    All quantities pooled across inputs of the same population share one synaptic
    time constant and weight, so `JE * sum_i sE_i(t)` (SOM's own notation) reduces to
    `JE * sE_pooled(t)` where `sE_pooled` obeys the same linear ODE driven by the union
    of all E input spike times -- so only one scalar sE (and sI) needs to be tracked,
    not one per input. `spike_counts_e`/`spike_counts_i` are the number of pooled input
    spikes landing in each `dt`-wide bin.

    The subthreshold V-ODE is linear given sE(t), sI(t), so each step uses the *exact*
    exponential-Euler update (not an approximate integrator) -- accurate regardless of
    `dt`, and avoids picking/justifying a generic ODE-solver order for a case where the
    exact solution is simple.

    Returns `(V_trace, spike_mask, sE_trace, sI_trace)`, all length `len(spike_counts_e)`.
    `sE_trace`/`sI_trace` are the pooled synaptic gating variables themselves
    (dimensionless); the corresponding current-equivalent drives are `JE*sE_trace` and
    `JI*sI_trace` (see `simulate_single_trial_traces`, which is what actually needs
    them -- `simulate_single_psp`/`simulate_pair_shared_fraction`/
    `simulate_pair_input_correlation` only use `V_trace`/`spike_mask`).
    """
    n_bins = spike_counts_e.shape[0]
    refrac_steps = max(0, int(round(t_refrac / dt)))
    decay_s = float(np.exp(-dt / tau_s))
    decay_v = float(np.exp(-dt / tau_m))

    V_trace = np.empty(n_bins)
    sE_trace = np.empty(n_bins)
    sI_trace = np.empty(n_bins)
    spikes = np.zeros(n_bins, dtype=bool)
    V = sE = sI = 0.0
    refrac = 0
    for k in range(n_bins):
        sE = sE * decay_s + spike_counts_e[k]
        sI = sI * decay_s + spike_counts_i[k]
        if refrac > 0:
            V_candidate = v_reset
        else:
            drive = JE * sE - JI * sI
            V_candidate = V * decay_v + drive * (1.0 - decay_v)
        if refrac <= 0 and V_candidate >= theta:
            spikes[k] = True
            V = v_reset
            refrac = refrac_steps
        else:
            V = V_candidate
            refrac = max(refrac - 1, 0)
        V_trace[k] = V
        sE_trace[k] = sE
        sI_trace[k] = sI
    return V_trace, spikes, sE_trace, sI_trace


def _bin_pooled_spike_times(spike_time_arrays_s: list[np.ndarray], dt_ms: float, n_bins: int) -> np.ndarray:
    """Pool a list of per-input spike-time arrays (seconds) into one per-`dt_ms`-bin
    spike-count array (SOM's implicit sum over pre-synaptic inputs of a population)."""
    counts = np.zeros(n_bins)
    for times_s in spike_time_arrays_s:
        if times_s.size == 0:
            continue
        idx = np.clip((times_s * 1000.0 / dt_ms).astype(int), 0, n_bins - 1)
        np.add.at(counts, idx, 1.0)
    return counts


def simulate_single_psp(J: float, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one LIF neuron's subthreshold response to a single input spike at t=0
    with synaptic weight `J`, spiking mechanism disabled.

    Returns `(t, V)`: time (ms) and membrane potential (mV) arrays. Used both by
    `asyncstate.calibration.solve_synaptic_weight` (indirectly, via calibration's own
    integration) and by tests to check the calibrated +-0.75 mV target peak end to end.
    """
    tau_m = config["neuron"]["tau_m_ms"]
    tau_s = config["synapse"]["tau_s_ms"]
    dt = config["simulation"]["dt_ms"]
    duration_ms = 10.0 * tau_m  # long enough for the PSP to fully rise and decay
    n_bins = int(round(duration_ms / dt))

    spike_counts_e = np.zeros(n_bins)
    spike_counts_e[0] = 1.0
    spike_counts_i = np.zeros(n_bins)

    V_trace, _, _, _ = _simulate_lif_trace(
        spike_counts_e=spike_counts_e,
        spike_counts_i=spike_counts_i,
        JE=J,
        JI=0.0,
        tau_m=tau_m,
        tau_s=tau_s,
        theta=float(np.inf),  # spiking mechanism disabled
        v_reset=0.0,
        t_refrac=0.0,
        dt=dt,
    )
    t = np.arange(n_bins) * dt
    return t, V_trace


def simulate_pair_shared_fraction(
    p: float,
    config: dict,
    rng: np.random.Generator | None = None,
) -> PairwiseLifResult:
    """Fig. 1B: a pair of post-synaptic cells, each receiving `NE` independent-rate
    Poisson inputs with a shared fraction `p` (SOM p.19: literally-shared spike trains,
    via `asyncstate.inputs.correlated_poisson.shared_and_independent_inputs`).
    """
    if rng is None:
        rng = np.random.default_rng(config.get("simulation", {}).get("seed", 0))

    neuron_cfg = config["neuron"]
    synapse_cfg = config["synapse"]
    panel_cfg = config["panel_b"]
    dt = config["simulation"]["dt_ms"]
    duration_s = config["simulation"]["length_s"]
    n_bins = int(round(duration_s * 1000.0 / dt))

    n_e = panel_cfg["n_e"]
    n_shared = int(round(p * n_e))
    rate_hz = panel_cfg["input_rate_hz"]

    inputs_a, inputs_b = correlated_poisson.shared_and_independent_inputs(
        rate_hz=rate_hz, n_total=n_e, n_shared=n_shared, duration_s=duration_s, rng=rng
    )

    JE = calibration.solve_synaptic_weight(
        tau_m=neuron_cfg["tau_m_ms"], tau_s=synapse_cfg["tau_s_ms"], target_peak_mV=synapse_cfg["epsp_peak_mV"]
    )

    zero_counts = np.zeros(n_bins)
    spikes_post = []
    for inputs in (inputs_a, inputs_b):
        counts_e = _bin_pooled_spike_times(inputs, dt, n_bins)
        _, spike_mask, _, _ = _simulate_lif_trace(
            spike_counts_e=counts_e,
            spike_counts_i=zero_counts,
            JE=JE,
            JI=0.0,
            tau_m=neuron_cfg["tau_m_ms"],
            tau_s=synapse_cfg["tau_s_ms"],
            theta=neuron_cfg["theta_mV"],
            v_reset=neuron_cfg["v_reset_mV"],
            t_refrac=neuron_cfg["t_refrac_ms"],
            dt=dt,
        )
        spikes_post.append(np.flatnonzero(spike_mask) * dt / 1000.0)

    return PairwiseLifResult(
        spikes_post=spikes_post,
        inputs_e=[inputs_a, inputs_b],
        inputs_i=[[], []],
        config=config,
    )


def simulate_pair_input_correlation(
    r_in: float,
    config: dict,
    with_inhibition: bool,
    rng: np.random.Generator | None = None,
) -> PairwiseLifResult:
    """Fig. 1C, E, F: a pair of post-synaptic cells receiving mother-train-correlated
    inputs at input correlation `r_in`, fixed shared fraction p=0.2. `with_inhibition`
    selects the E-only (NE=250) vs. E+I (NE=250, NI=220) case.

    The SOM (p.19-20) states both conditions ("p=0.2 shared", "r_in input correlation")
    without giving the exact algorithm for combining them; here every *unique*
    pre-synaptic identity feeding either cell (including the literally-shared ones) is
    drawn from a single mother-train-correlated pool at correlation `r_in`, and a
    fraction `p` of each cell's `NE` (and, if `with_inhibition`, `NI`) input identities
    are then assigned as the exact same pool entries for both cells -- combining the
    "shared fraction" (Fig. 1B) and "input correlation" (Fig. 1C,E,F) constructions.
    """
    if rng is None:
        rng = np.random.default_rng(config.get("simulation", {}).get("seed", 0))

    neuron_cfg = config["neuron"]
    synapse_cfg = config["synapse"]
    panel_cfg = config["panel_cef"]
    dt = config["simulation"]["dt_ms"]
    duration_s = config["simulation"]["length_s"]
    n_bins = int(round(duration_s * 1000.0 / dt))
    p = panel_cfg["shared_fraction_p"]
    rate_hz = panel_cfg["input_rate_hz"]

    def _paired_pool(n_per_cell: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        n_shared = int(round(p * n_per_cell))
        n_unique_each = n_per_cell - n_shared
        pool_size = n_shared + 2 * n_unique_each
        pool = correlated_poisson.mother_train_spikes(
            rate_hz=rate_hz, r_in=r_in, n_trains=pool_size, duration_s=duration_s, rng=rng
        )
        shared = pool[:n_shared]
        a_only = pool[n_shared : n_shared + n_unique_each]
        b_only = pool[n_shared + n_unique_each :]
        return shared + a_only, shared + b_only

    inputs_e_a, inputs_e_b = _paired_pool(panel_cfg["e_only"]["n_e"] if not with_inhibition else panel_cfg["e_and_i"]["n_e"])

    JE = calibration.solve_synaptic_weight(
        tau_m=neuron_cfg["tau_m_ms"], tau_s=synapse_cfg["tau_s_ms"], target_peak_mV=synapse_cfg["epsp_peak_mV"]
    )

    if with_inhibition:
        inputs_i_a, inputs_i_b = _paired_pool(panel_cfg["e_and_i"]["n_i"])
        JI = calibration.solve_synaptic_weight(
            tau_m=neuron_cfg["tau_m_ms"], tau_s=synapse_cfg["tau_s_ms"], target_peak_mV=abs(synapse_cfg["ipsp_peak_mV"])
        )
    else:
        inputs_i_a, inputs_i_b = [], []
        JI = 0.0

    spikes_post = []
    for inputs_e, inputs_i in ((inputs_e_a, inputs_i_a), (inputs_e_b, inputs_i_b)):
        counts_e = _bin_pooled_spike_times(inputs_e, dt, n_bins)
        counts_i = _bin_pooled_spike_times(inputs_i, dt, n_bins) if inputs_i else np.zeros(n_bins)
        _, spike_mask, _, _ = _simulate_lif_trace(
            spike_counts_e=counts_e,
            spike_counts_i=counts_i,
            JE=JE,
            JI=JI,
            tau_m=neuron_cfg["tau_m_ms"],
            tau_s=synapse_cfg["tau_s_ms"],
            theta=neuron_cfg["theta_mV"],
            v_reset=neuron_cfg["v_reset_mV"],
            t_refrac=neuron_cfg["t_refrac_ms"],
            dt=dt,
        )
        spikes_post.append(np.flatnonzero(spike_mask) * dt / 1000.0)

    return PairwiseLifResult(
        spikes_post=spikes_post,
        inputs_e=[inputs_e_a, inputs_e_b],
        inputs_i=[inputs_i_a, inputs_i_b],
        config=config,
    )


def simulate_single_trial_traces(
    inputs_e: list[np.ndarray],
    inputs_i: list[np.ndarray],
    config: dict,
) -> PairwiseLifTraceResult:
    """Run one post-synaptic cell's CUBA LIF dynamics given already-generated input
    spike trains (e.g. `PairwiseLifResult.inputs_e[k]`/`.inputs_i[k]` from
    `simulate_pair_shared_fraction`/`simulate_pair_input_correlation`), returning the
    full membrane-potential and per-component synaptic-drive traces.

    This exists because the two functions above only return spike times -- enough for
    output-rate/correlation analysis, but not for the illustrative Fig. 1C/F raster +
    current + voltage panels, nor for computing the current correlation `c` in panels
    B/E. Calling this on the same `inputs_e`/`inputs_i` a `PairwiseLifResult` already carries
    keeps the traces consistent with that exact trial rather than re-simulating.
    """
    neuron_cfg = config["neuron"]
    synapse_cfg = config["synapse"]
    dt = config["simulation"]["dt_ms"]
    duration_s = config["simulation"]["length_s"]
    n_bins = int(round(duration_s * 1000.0 / dt))

    JE = calibration.solve_synaptic_weight(
        tau_m=neuron_cfg["tau_m_ms"], tau_s=synapse_cfg["tau_s_ms"], target_peak_mV=synapse_cfg["epsp_peak_mV"]
    )
    JI = calibration.solve_synaptic_weight(
        tau_m=neuron_cfg["tau_m_ms"], tau_s=synapse_cfg["tau_s_ms"], target_peak_mV=abs(synapse_cfg["ipsp_peak_mV"])
    )

    counts_e = _bin_pooled_spike_times(inputs_e, dt, n_bins)
    counts_i = _bin_pooled_spike_times(inputs_i, dt, n_bins) if inputs_i else np.zeros(n_bins)

    V_trace, spike_mask, sE_trace, sI_trace = _simulate_lif_trace(
        spike_counts_e=counts_e,
        spike_counts_i=counts_i,
        JE=JE,
        JI=JI if inputs_i else 0.0,
        tau_m=neuron_cfg["tau_m_ms"],
        tau_s=synapse_cfg["tau_s_ms"],
        theta=neuron_cfg["theta_mV"],
        v_reset=neuron_cfg["v_reset_mV"],
        t_refrac=neuron_cfg["t_refrac_ms"],
        dt=dt,
    )

    current_E = JE * sE_trace
    current_I = (JI if inputs_i else 0.0) * sI_trace
    current_total = current_E - current_I

    return PairwiseLifTraceResult(
        t_ms=np.arange(n_bins) * dt,
        V_mV=V_trace,
        current_E=current_E,
        current_I=current_I,
        current_total=current_total,
        spike_times_s=np.flatnonzero(spike_mask) * dt / 1000.0,
    )
