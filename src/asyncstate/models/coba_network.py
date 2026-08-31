"""Fig. 3 (main text): spiking conductance-based (COBA) integrate-and-fire E/I network
(SOM p.20-21, section 2.1.2, "Figure 3 (main text)."). Implemented as a vectorized
NumPy simulation (LIF neurons, dual-exponential conductance synapses with per-synapse
delays and random dense connectivity) rather than `bp.dyn`/`bp.DSRunner` -- see the
"Implementation notes" below for why.

    Cm dV/dt = -gL(V-VL) + I^E(t) + I^I(t) + I^X(t) + I_app          (if V < theta)
    I^{alpha,beta}_i(t) = -[sum_j p_ij^{alpha,beta} g_ij^{alpha,beta} s_ij^{alpha,beta}(t)]
                           (V_i^alpha - V_rev^beta)
    tau_d ds_ij/dt = x_ij - s_ij
    tau_r dx_ij/dt = tau_tilde * sum_spikes delta(t - t_spike - delay_ij) - x_ij

Population sizes: N_E=4000, N_I=1000, N_X=4000 (external, Poisson @ 2.5 spk/s).
Membrane: Cm=0.25 nF, gL=16.7 nS (tau_m=15 ms), VL=-70 mV, theta=-50 mV, VR=-60 mV,
refractory 2 ms (E) / 1 ms (I). Synapses: V_rev^E=V_rev^X=0 mV, V_rev^I=-80 mV;
g_EE=2.4, g_EI=40, g_IE=4.8, g_II=40, g_EX=g_IX=5.4 nS (std = 0.5*mean per synapse);
tau_r=1 ms, tau_d=5 ms, tau_tilde=1 ms; delays E~U[0.5,1.5] ms, I~U[0.1,0.9] ms,
resolution 0.05 ms; connection probability p=0.2. Integration: 2nd-order Runge-Kutta,
dt=0.05 ms in the original. See configs/coba_network.yaml for the full parameter set.

Implementation notes:
- **Units.** The SOM states conductances in nS but Cm in nF, V in mV, t in ms, and
  I_app in nA. Plugging those units directly into the membrane equation does not
  balance (nS*mV is pA, not nA); the standard fix (as in NEURON/Brian-style
  simulators) is to convert every conductance from nS to uS (divide by 1000) before
  use, after which every quantity below can be used as its raw SOM numeric value with
  Cm[nF], V[mV], t[ms], g[uS], I[nA] all mutually consistent -- see `_nS_to_uS`.
- **Sequential loop, not `jax.lax.scan`/`bp.DSRunner`.** As in Fig. 1/Fig. 2, the
  `jax`/`jaxlib` version resolved by this environment (0.11.1) makes `lax.scan` over
  long sequences impractically slow; the network time-stepping loop below is plain
  NumPy, vectorized across neurons within a population/projection at each step (which
  is where the real per-step cost is), with a Python `for` loop only over time steps.
- **Membrane integration.** The SOM uses 2nd-order Runge-Kutta at dt=0.05 ms. Here each
  step uses the *exact* exponential-Euler update for the membrane equation, treating
  the total synaptic conductance as constant over that one `dt` (a standard, accurate
  scheme for conductance-based LIF at a fine dt, and simpler to reason about /
  implement correctly than a generic RK2 stepper) -- see `simulate`.
- **Per-synapse delays.** Delays are drawn per (post, pre) synapse as in the SOM, and
  delivered via a per-source-population spike-history ring buffer combined with a
  vectorized (fancy-indexing) delay lookup, so heterogeneous per-synapse delays are
  respected without a Python-level loop over delay values -- see `simulate`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Calibrated so a `dev`-scale network (`N_E=100` vs. the paper's `N_E=4000`) reaches
# mean firing rates close to the paper's own reported values (~1 spk/s E, ~3.6 spk/s
# I) despite having 40x fewer synapses per neuron at the same connection probability
# `p`. Found by a small manual (rate vs. scale) search, not derived from first
# principles. Both `experiments/experiment3_spiking_network.py` (spiking panels) and
# `experiments/experiment4_voltage_clamp.py` (voltage-clamp panels) apply this same
# factor to their `dev`-mode configs -- kept here once, rather than redeclared
# independently in each, since it's a property of calibrating *this model* for `dev`
# scale, not of either experiment script.
DEV_CONDUCTANCE_SCALE = 7.0


def _nS_to_uS(g_nS):
    """Convert a conductance from nS (SOM's unit) to uS, so that Cm[nF]/g[uS] gives a
    time constant directly in ms, and g[uS]*V[mV] gives a current directly in nA --
    see module docstring "Units" note.
    """
    return g_nS / 1000.0


@dataclass
class CobaNetworkResult:
    """Plain-numpy container for one Fig. 3 network simulation run."""

    spikes_e: list[np.ndarray]     # spike times (s), one array per recorded E neuron
    spikes_i: list[np.ndarray]     # spike times (s), one array per recorded I neuron
    recorded_v: dict                # membrane-potential traces for a recorded subset
    config: dict


def simulate_single_neuron_no_input(
    v0_mV: float,
    duration_ms: float,
    config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-only sanity check: a single neuron with all synaptic currents and I_app
    equal to zero, starting at `v0_mV`, should relax to `V = VL`.

    Returns `(t, V)` in (ms, mV).
    """
    neuron = config["neuron"]
    Cm = neuron["Cm_nF"]
    gL_uS = _nS_to_uS(neuron["gL_nS"])
    VL = neuron["VL_mV"]
    tau_m = Cm / gL_uS

    dt = config["integration"]["dt_ms"]
    n_bins = int(round(duration_ms / dt))
    t = np.arange(n_bins) * dt
    V = VL + (v0_mV - VL) * np.exp(-t / tau_m)
    return t, V


def simulate_gating_variable(
    spike_time_ms: float,
    duration_ms: float,
    config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-synapse gating-variable response `s(t)` to one pre-synaptic spike at
    `spike_time_ms` (the dual-exponential dynamics above, ignoring conduction delay).

    Returns `(t, s)` in (ms, dimensionless).

    Note on timing convention: each recorded sample `k` is the state *after* applying
    that bin's kick-and-decay update, i.e. it represents time `(k+1)*dt`, not `k*dt` --
    `t` is returned already shifted to match (so `t[0] = dt`, not `0`), consistent with
    how a spike landing "in" bin 0 is applied at the start of that bin's update.
    """
    syn = config["synapse"]
    tau_r, tau_d, tau_tilde = syn["tau_r_ms"], syn["tau_d_ms"], syn["tau_tilde_ms"]
    dt = config["integration"]["dt_ms"]
    n_bins = int(round(duration_ms / dt))
    spike_idx = int(round(spike_time_ms / dt))

    decay_r = np.exp(-dt / tau_r)
    decay_d = np.exp(-dt / tau_d)
    # exact bivariate (x, s) propagation over one step of length dt, given no forcing
    # other than the kick applied at the start of the step: this is the same
    # difference-of-exponentials closed form as calibration.py's single-PSP response,
    # with tau_r/tau_d playing the role of tau_s/tau_m there -- so composing it step by
    # step reproduces the continuous closed form exactly (to float precision), with no
    # O(dt) discretization error from treating x as piecewise-constant during the s-lag.
    coeff = tau_r / (tau_d - tau_r)

    x = 0.0
    s = 0.0
    s_trace = np.empty(n_bins)
    for k in range(n_bins):
        kick = (tau_tilde / tau_r) if k == spike_idx else 0.0
        x0 = x + kick
        s = s * decay_d + x0 * coeff * (decay_d - decay_r)
        x = x0 * decay_r
        s_trace[k] = s

    t = (np.arange(n_bins) + 1) * dt
    return t, s_trace


def simulate_single_neuron_forced_spikes(
    drive_nA: float,
    duration_ms: float,
    refractory_ms: float,
    config: dict,
) -> np.ndarray:
    """Drive a single neuron with a constant current `drive_nA` strong enough to spike
    repeatedly; returns spike times (ms). Used to check the refractory period is
    respected (no two consecutive spike times closer than `refractory_ms`).
    """
    neuron = config["neuron"]
    Cm = neuron["Cm_nF"]
    gL_uS = _nS_to_uS(neuron["gL_nS"])
    VL = neuron["VL_mV"]
    theta = neuron["theta_mV"]
    VR = neuron["VR_mV"]
    tau_m = Cm / gL_uS
    V_inf = VL + drive_nA / gL_uS

    dt = config["integration"]["dt_ms"]
    n_bins = int(round(duration_ms / dt))
    decay = np.exp(-dt / tau_m)
    refrac_steps = max(0, int(round(refractory_ms / dt)))

    V = VL
    refrac = 0
    spike_times = []
    for k in range(n_bins):
        if refrac > 0:
            V_candidate = VR
        else:
            V_candidate = V * decay + V_inf * (1.0 - decay)
        if refrac <= 0 and V_candidate >= theta:
            spike_times.append(k * dt)
            V = VR
            refrac = refrac_steps
        else:
            V = V_candidate
            refrac = max(refrac - 1, 0)
    return np.array(spike_times)


def _make_projection(
    N_post: int,
    N_pre: int,
    g_bar_nS: float,
    g_std_fraction: float,
    p: float,
    pre_is_excitatory: bool,
    delays_cfg: dict,
    dt: float,
    rng: np.random.Generator,
) -> dict:
    """Sample one projection's connectivity, per-synapse conductance, and per-synapse
    conduction delay (SOM p.20-21). Conductances are stored already converted to uS.
    """
    connected = rng.random((N_post, N_pre)) < p
    g_nS = rng.normal(loc=g_bar_nS, scale=g_std_fraction * g_bar_nS, size=(N_post, N_pre))
    g_nS = np.clip(g_nS, 0.0, None)  # a sampled conductance shouldn't go negative
    g_uS = np.where(connected, _nS_to_uS(g_nS), 0.0)

    lo, hi = delays_cfg["excitatory_ms"] if pre_is_excitatory else delays_cfg["inhibitory_ms"]
    resolution = delays_cfg["resolution_ms"]
    raw_delay_ms = np.round(rng.uniform(lo, hi, size=(N_post, N_pre)) / resolution) * resolution
    delay_steps = np.round(raw_delay_ms / dt).astype(int)

    return {"connected": connected, "g_uS": g_uS, "delay_steps": delay_steps}


def build_network(
    config: dict, rng: np.random.Generator | None = None, input_p: float | None = None
) -> dict:
    """Construct the E/I COBA network: connectivity/conductance/delay matrices for the
    six projections (EE, EI, EX, IE, II, IX) described in the module docstring. Returns
    a plain dict (population sizes + the six projections) rather than a class instance
    -- simplest structure that `simulate`/`simulate_voltage_clamp` need.

    `input_p`, if given, overrides the connection probability used *only* for the
    external-input projections (`("E","X")`, `("I","X")`) -- e.g. `input_p=1.0` for a
    dense, ESN-style input pathway (`--reservoir` in
    `experiments/experiment3_spiking_network.py` /
    `experiments/experiment4_voltage_clamp.py`). The per-synapse mean conductance for
    those two projections is rescaled by `p / input_p` so the *aggregate* expected
    input drive per neuron stays the same regardless of `input_p` -- isolating
    "structure of input wiring" as the only manipulated variable. The recurrent
    projections (`("E","E")`, `("E","I")`, `("I","E")`, `("I","I")`) are completely
    unaffected: same connection probability, same conductance distribution, and --
    since every projection's random draws are shaped by `(N_post, N_pre)` regardless
    of the probability/mean they're later compared against or centered on -- the
    exact same random numbers, so recurrent connectivity/conductances/delays are
    bit-identical whether or not `input_p` is set (see the `input_p` tests in
    `tests/test_coba_network.py`).
    """
    if rng is None:
        rng = np.random.default_rng(config.get("simulation", {}).get("seed", 0))

    pop_sizes = config["population_sizes"]
    N_E, N_I, N_X = pop_sizes["N_E"], pop_sizes["N_I"], pop_sizes["N_X"]
    p = config["connectivity"]["p"]
    syn = config["synapse"]
    delays_cfg = config["delays"]
    dt = config["integration"]["dt_ms"]

    specs = [
        (("E", "E"), N_E, N_E, syn["g_EE_nS"], True),
        (("E", "I"), N_E, N_I, syn["g_EI_nS"], False),
        (("E", "X"), N_E, N_X, syn["g_EX_nS"], True),
        (("I", "E"), N_I, N_E, syn["g_IE_nS"], True),
        (("I", "I"), N_I, N_I, syn["g_II_nS"], False),
        (("I", "X"), N_I, N_X, syn["g_IX_nS"], True),
    ]
    proj = {}
    for key, N_post, N_pre, g_bar_nS, pre_is_excitatory in specs:
        is_input_projection = key[1] == "X"
        if is_input_projection and input_p is not None:
            conn_p = input_p
            g_bar_nS = g_bar_nS * (p / input_p)
        else:
            conn_p = p
        proj[key] = _make_projection(
            N_post, N_pre, g_bar_nS, syn["g_std_fraction"], conn_p, pre_is_excitatory, delays_cfg, dt, rng
        )
    return {"proj": proj, "N_E": N_E, "N_I": N_I, "N_X": N_X}


def simulate(
    config: dict,
    duration_s: float,
    rng: np.random.Generator | None = None,
    input_p: float | None = None,
    net: dict | None = None,
    external_activity: np.ndarray | None = None,
) -> CobaNetworkResult:
    """Run the network built by `build_network` for `duration_s` seconds and record
    spikes (Fig. 3A-B panels).

    `input_p` is passed straight through to `build_network` (see its docstring) --
    `None` (default) reproduces the paper's network exactly; a value like `1.0`
    builds the `--reservoir` dense-input variant. The neuron/synapse dynamics in
    `_run_network` below are completely unaffected either way.

    `net`, if given, is used as-is instead of calling `build_network` (and `input_p`
    is then ignored) -- lets a caller that already built a network for another reason
    (e.g. `--reservoir`'s input-drive diagnostic print) reuse it here rather than
    building an equivalent network a second time.

    `external_activity`, if given, is a precomputed boolean `(n_steps, N_X)` array
    used as the X population's per-step spiking activity, in place of internally
    generating `ext_spikes = rng.random((n_steps, N_X)) < p_spike_x` -- this is how a
    real event-camera dataset (`asyncstate.inputs.dataset_spikes`) drives the network
    instead of the paper's synthetic Poisson external input (Experiments 3/4's
    `--input-source nmnist`/`--input-source dvsgesture`). `None` (default) is
    byte-for-byte identical to the pre-existing internally-generated behavior.
    """
    if rng is None:
        rng = np.random.default_rng(config.get("simulation", {}).get("seed", 0))

    if net is None:
        net = build_network(config, rng, input_p=input_p)
    spikes_e, spikes_i, _ = _run_network(
        net, config, duration_s, rng, i_app_nA=0.0, spiking_enabled=True, external_activity=external_activity
    )
    return CobaNetworkResult(spikes_e=spikes_e, spikes_i=spikes_i, recorded_v={}, config=config)


def _run_network(
    net: dict,
    config: dict,
    duration_s: float,
    rng: np.random.Generator,
    i_app_nA: float = 0.0,
    spiking_enabled: bool = True,
    external_activity: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Shared time-stepping loop for `simulate` (panels A-B) and
    `simulate_voltage_clamp` (panels C-D, `spiking_enabled=False`, `i_app_nA` set).

    Returns `(spikes_e, spikes_i, recorded_v)`; `recorded_v` is `{"E": V_E_over_time,
    "I": V_I_over_time}`, each `(n_steps, N_pop)`, only populated when
    `spiking_enabled=False` (the voltage-clamp use case -- panels A-B only need spikes).

    `external_activity`, if given, replaces the internally-generated `ext_spikes`
    boolean `(n_steps, N_X)` array (see `simulate`'s docstring) -- `rng` is then not
    consumed for the X population's drive at all, only for whatever else the caller
    still uses it for (`build_network`, if `net` wasn't already built).
    """
    proj = net["proj"]
    N_E, N_I, N_X = net["N_E"], net["N_I"], net["N_X"]

    neuron = config["neuron"]
    syn = config["synapse"]
    dt = config["integration"]["dt_ms"]
    n_steps = int(round(duration_s * 1000.0 / dt))

    Cm = neuron["Cm_nF"]
    gL_uS = _nS_to_uS(neuron["gL_nS"])
    VL = neuron["VL_mV"]
    theta = neuron["theta_mV"]
    VR = neuron["VR_mV"]
    refrac_E_steps = max(0, int(round(neuron["t_refrac_E_ms"] / dt)))
    refrac_I_steps = max(0, int(round(neuron["t_refrac_I_ms"] / dt)))
    V_rev = {"E": syn["V_rev_E_mV"], "I": syn["V_rev_I_mV"], "X": syn["V_rev_X_mV"]}
    tau_r, tau_d, tau_tilde = syn["tau_r_ms"], syn["tau_d_ms"], syn["tau_tilde_ms"]
    decay_r = np.exp(-dt / tau_r)
    decay_d = np.exp(-dt / tau_d)
    # exact (x, s) propagation per step -- see simulate_gating_variable for the derivation.
    xs_coeff = tau_r / (tau_d - tau_r)

    if external_activity is None:
        rate_hz = config["external_input"]["rate_hz"]
        p_spike_x = rate_hz * dt / 1000.0
        ext_spikes = rng.random((n_steps, N_X)) < p_spike_x
    else:
        ext_spikes = external_activity

    x_states = {key: np.zeros_like(P["g_uS"]) for key, P in proj.items()}
    s_states = {key: np.zeros_like(P["g_uS"]) for key, P in proj.items()}

    def _buffer_len(pre: str) -> int:
        max_delay = max(int(P["delay_steps"].max()) for key, P in proj.items() if key[1] == pre)
        return max_delay + 2

    buf_len = {"E": _buffer_len("E"), "I": _buffer_len("I"), "X": _buffer_len("X")}
    hist = {"E": np.zeros((buf_len["E"], N_E), dtype=bool), "I": np.zeros((buf_len["I"], N_I), dtype=bool), "X": np.zeros((buf_len["X"], N_X), dtype=bool)}
    cols = {"E": np.arange(N_E)[None, :], "I": np.arange(N_I)[None, :], "X": np.arange(N_X)[None, :]}
    N_pop = {"E": N_E, "I": N_I}

    V = {"E": np.full(N_E, VL), "I": np.full(N_I, VL)}
    refrac = {"E": np.zeros(N_E, dtype=int), "I": np.zeros(N_I, dtype=int)}
    refrac_steps = {"E": refrac_E_steps, "I": refrac_I_steps}
    prev_spiked = {"E": np.zeros(N_E, dtype=bool), "I": np.zeros(N_I, dtype=bool)}

    spikes_steps = {"E": [[] for _ in range(N_E)], "I": [[] for _ in range(N_I)]}
    recorded_v = {"E": np.empty((n_steps, N_E)), "I": np.empty((n_steps, N_I))} if not spiking_enabled else {}

    for t in range(n_steps):
        hist["E"][t % buf_len["E"], :] = prev_spiked["E"]
        hist["I"][t % buf_len["I"], :] = prev_spiked["I"]
        hist["X"][t % buf_len["X"], :] = ext_spikes[t]

        for (post, pre), P in proj.items():
            idx = (t - P["delay_steps"]) % buf_len[pre]
            arrived = hist[pre][idx, cols[pre]]
            key = (post, pre)
            kick = (tau_tilde / tau_r) * (arrived & P["connected"])
            x0 = x_states[key] + kick
            s_states[key] = s_states[key] * decay_d + x0 * xs_coeff * (decay_d - decay_r)
            x_states[key] = x0 * decay_r

        for post in ("E", "I"):
            G_total = gL_uS
            numerator = gL_uS * VL
            for pre in ("E", "I", "X"):
                P = proj[(post, pre)]
                G_pre = (P["g_uS"] * s_states[(post, pre)]).sum(axis=1)
                G_total = G_total + G_pre
                numerator = numerator + G_pre * V_rev[pre]
            numerator = numerator + i_app_nA

            tau_eff = Cm / G_total
            V_inf = numerator / G_total
            decay_v = np.exp(-dt / tau_eff)

            in_refrac = refrac[post] > 0
            V_candidate = np.where(in_refrac, VR, V[post] * decay_v + V_inf * (1.0 - decay_v))

            if spiking_enabled:
                spiked = (V_candidate >= theta) & (~in_refrac)
                V[post] = np.where(spiked, VR, V_candidate)
                refrac[post] = np.where(spiked, refrac_steps[post], np.maximum(refrac[post] - 1, 0))
                for i in np.flatnonzero(spiked):
                    spikes_steps[post][i].append(t)
                prev_spiked[post] = spiked
            else:
                # spiking mechanism disabled (Fig. 3C-D): no threshold, no reset
                V[post] = V_candidate
                recorded_v[post][t, :] = V[post]
                prev_spiked[post] = np.zeros(N_pop[post], dtype=bool)

    spikes_e = [np.array(s) * dt / 1000.0 for s in spikes_steps["E"]]
    spikes_i = [np.array(s) * dt / 1000.0 for s in spikes_steps["I"]]
    return spikes_e, spikes_i, recorded_v


def derive_voltage_clamp_currents(config: dict) -> np.ndarray:
    """Derive the Fig. 3C-D `I_app` grid (nA).

    The SOM's literal list ("-1.3, -0.65, ..., -0.1, 0, 0.2, 0.74, 1.48, ... 3.7 nA")
    elides intermediate values and is not a clean arithmetic/geometric progression
    (confirmed against the SOM page image), so it cannot be reconstructed exactly. This
    function instead derives a grid spanning the same documented range from the passive
    steady-state relation `V_ss = VL + I_app / gL`, targeting
    `config["voltage_clamp"]["target_holding_potentials_mV"]` (anchored at the two
    reversal potentials and rest). See the caveat in
    configs/coba_network.yaml (`voltage_clamp`) for the full rationale.
    """
    neuron = config["neuron"]
    gL_uS = _nS_to_uS(neuron["gL_nS"])
    VL = neuron["VL_mV"]
    targets_mV = np.asarray(config["voltage_clamp"]["target_holding_potentials_mV"])
    return (targets_mV - VL) * gL_uS


def simulate_voltage_clamp(
    config: dict,
    i_app_nA: float,
    n_pairs: int,
    rng: np.random.Generator | None = None,
    input_p: float | None = None,
    external_activity: np.ndarray | None = None,
) -> CobaNetworkResult:
    """Fig. 3C-D: inject constant current `i_app_nA` into `n_pairs` cell pairs with the
    spiking mechanism disabled, and record their membrane potentials for the CCG
    analysis (SOM p.21: 50 s of simulated time per condition).

    `recorded_v` in the returned `CobaNetworkResult` holds the full E/I membrane-potential
    traces (`"E"`, `"I"`, shape `(n_steps, N_pop)`) plus `"pairs"`: `n_pairs` randomly
    sampled `(post, pre)` E-neuron index pairs (SOM p.21: "average over 450 cell pairs
    from ten different networks") for a downstream CCG analysis
    (`asyncstate.metrics.ccg`) to consume. `spikes_e`/`spikes_i` are empty (the spiking
    mechanism is disabled for this variant).

    `input_p` is passed straight through to `build_network` (see its docstring) for
    the `--reservoir` dense-input variant; `None` (default) is the paper's network.

    `external_activity`, if given, is passed straight through to `_run_network` (see
    `simulate`'s docstring for the full rationale) in place of the internally
    generated Poisson external drive.
    """
    if rng is None:
        rng = np.random.default_rng(config.get("simulation", {}).get("seed", 0))

    net = build_network(config, rng, input_p=input_p)
    duration_s = config["voltage_clamp"]["duration_s"]
    _, _, recorded_v = _run_network(
        net, config, duration_s, rng, i_app_nA=i_app_nA, spiking_enabled=False, external_activity=external_activity
    )

    N_E = net["N_E"]
    n_pairs = min(n_pairs, N_E)
    pairs = rng.choice(N_E, size=(n_pairs, 2), replace=True)
    recorded_v = {**recorded_v, "pairs": pairs}

    return CobaNetworkResult(spikes_e=[], spikes_i=[], recorded_v=recorded_v, config=config)
