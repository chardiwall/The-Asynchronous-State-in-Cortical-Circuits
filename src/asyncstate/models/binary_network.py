"""Fig. 2 (main text): binary recurrent network (SOM p.18, section 2.1.1,
"Binary Networks").

3N binary neurons: N excitatory (E), N inhibitory (I), N external (X). Update is a
Gillespie-style *asynchronous single-neuron* update, not a fixed-dt clocked ODE
integration -- this doesn't map naturally onto BrainPy's clocked-update abstractions,
so this model is implemented directly with NumPy/plain Python (over randomly-chosen
neuron indices) rather than forced into `bp.DSRunner` (see the plan doc for the
rationale). In the end, Fig. 1 and Fig. 3 are NumPy too, not BrainPy -- see the
"Implementation note" below.

Update rule (SOM eq. 5-8, p.6-7 and p.18):
    On each step dt, pick one of the 3N neurons uniformly at random.
    - X neuron i: draw z ~ U(0,1); sigma_i = 1 if z < m_X else 0.
    - E/I neuron i in population alpha: h = sum_beta sum_j J_ij^{alpha,beta} sigma_j^beta
      - theta; sigma_i = 1 if h > 0 else 0.
    dt = tau / (3N); tau_E = tau_I = tau_X = tau ~ 10 ms.

Connectivity (SOM eq. 1, p.4): P(J_ij^{alpha,beta} = j_{alpha,beta}/sqrt(N)) = p,
P(J_ij^{alpha,beta} = 0) = 1-p, independently per ordered pair (i,j).
Parameters (SOM p.18): p_{alpha,beta} = p = 0.2, m_X = 0.1, theta = 1,
j_EE=5, j_EI=-10, j_IE=5, j_II=-9, j_IX=4, j_EX=5 (all divided by sqrt(N) per synapse).

Implementation note: the elementary-update loop below is plain NumPy/Python rather than
JAX (`jax.lax.scan`), even though the module was originally planned as "plain JAX" (as
opposed to BrainPy, since the Gillespie-style async update doesn't fit `bp.DSRunner`'s
clocked-update model). The `jax`/`jaxlib` version available in this environment's
package index (0.11.1, the newest resolvable here) showed pathological (roughly
quadratic) wall-clock scaling with `lax.scan` sequence length on a scalar/small-state
recursion -- see `asyncstate.models.pairwise_lif`'s module docstring for the
measurements that motivated this same switch there. Plain NumPy is fast enough for the
`n_tau * 3N`-length update sequences needed here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BinaryNetworkResult:
    """Plain-numpy container for one Fig. 2 simulation run (recorded binary states).

    `simulate` only records the raw binary states, not per-neuron input currents --
    `connectivity` is returned alongside them so a caller can reconstruct the total
    input current to any recorded neuron post-hoc (SOM eq. 7-8), e.g.
    `states_e @ connectivity[("E","E")].T + states_i @ connectivity[("E","I")].T +
    states_x @ connectivity[("E","X")].T - theta`, without re-simulating (used by
    `experiments/experiment2_binary_network.py` for the Fig. 2C current correlation `c`).
    """

    states_e: np.ndarray        # (n_samples, N) binary array
    states_i: np.ndarray        # (n_samples, N) binary array
    states_x: np.ndarray        # (n_samples, N) binary array
    sample_times_tau: np.ndarray  # sample times, in units of tau
    connectivity: dict            # J from build_connectivity, for post-hoc current reconstruction
    config: dict


def build_connectivity(
    N: int, config: dict, rng: np.random.Generator, input_p: float | None = None
) -> dict:
    """Sample the random connectivity matrices J^{alpha,beta} (SOM eq. 1, p.4; SOM
    p.18 for the parameter values).

    Returns a dict keyed by `(post_population, pre_population)` (e.g. `("E", "I")`)
    mapping to an `(N, N)` array whose entry `[i, j]` is `j_{alpha,beta}/sqrt(N)` with
    probability `p` and `0` otherwise.

    `input_p`, if given, overrides the connection probability used *only* for the
    external-input projections (`("E","X")`, `("I","X")`) -- e.g. `input_p=1.0` for
    a dense, ESN-style input pathway (`--reservoir` in
    `experiments/experiment2_binary_network.py`). The per-synapse weight for those two
    projections is then rescaled by `p / input_p` so the *aggregate* expected input
    drive per neuron (`N * connection_prob * weight`) stays the same regardless of
    `input_p` -- isolating "structure of input wiring" as the only manipulated
    variable. The recurrent projections (`("E","E")`, `("E","I")`, `("I","E")`,
    `("I","I")`) are completely unaffected by this parameter: same connection
    probability `p`, same weight, and -- since every projection's random draw is
    shaped `(N, N)` regardless of the probability it's later compared against --
    the exact same random numbers, so recurrent connectivity is bit-identical
    whether or not `input_p` is set (see the `input_p` tests in
    `tests/test_binary_network.py`).
    """
    p = config["architecture"]["p"]
    couplings = config["couplings"]
    j_bar = {
        ("E", "E"): couplings["j_EE"],
        ("E", "I"): couplings["j_EI"],
        ("E", "X"): couplings["j_EX"],
        ("I", "E"): couplings["j_IE"],
        ("I", "I"): couplings["j_II"],
        ("I", "X"): couplings["j_IX"],
    }
    scale = 1.0 / np.sqrt(N)
    J = {}
    for key, j_val in j_bar.items():
        is_input_projection = key[1] == "X"
        if is_input_projection and input_p is not None:
            conn_p = input_p
            weight = j_val * scale * (p / input_p)
        else:
            conn_p = p
            weight = j_val * scale
        connected = rng.random((N, N)) < conn_p
        J[key] = connected * weight
    return J


def step_from_connectivity(
    sigma_e: np.ndarray,
    sigma_i: np.ndarray,
    sigma_x: np.ndarray,
    J: dict,
    theta: float,
    neuron: str,
    index: int,
) -> float:
    """Deterministically apply the eq. 5/7 update rule to a single named neuron
    (`neuron` in `{"E", "I"}`, `index` into that population) given explicit,
    pre-computed connectivity matrices `J[(post_population, pre_population)]` and the
    current states of all three populations.

    Exposed separately from `simulate` so the update math itself is unit-testable
    without any randomness in neuron selection (SOM eq. 5-7, p.6-7).
    """
    h = -theta
    if (neuron, "E") in J:
        h += J[(neuron, "E")][index, :] @ sigma_e
    if (neuron, "I") in J:
        h += J[(neuron, "I")][index, :] @ sigma_i
    if (neuron, "X") in J:
        h += J[(neuron, "X")][index, :] @ sigma_x
    return 1.0 if h > 0 else 0.0


def simulate(
    N: int,
    n_tau: int,
    config: dict,
    rng: np.random.Generator | None = None,
    sampling_rate: str = "instantaneous",
    input_p: float | None = None,
    external_activity: np.ndarray | None = None,
) -> BinaryNetworkResult:
    """Run the asynchronous binary-network update for `n_tau` neuronal time constants
    (i.e. `n_tau * 3N` individual neuron updates), recording states at the sampling
    rate given in `config["sampling"]` (SOM p.18: SR=1 instantaneous, SR=16 lagged).

    `sampling_rate` selects `"instantaneous"` (SR=1, `config["sampling"]["SR_instantaneous"]`)
    or `"lagged"` (SR=16, `config["sampling"]["SR_lagged"]`) -- the population state is
    recorded `SR` times per `tau`, independently of the elementary update step
    `dt = tau/(3N)` (SOM p.18: "the firing activity ... was recorded SR times per
    time-constant tau").

    `input_p` is passed straight through to `build_connectivity` (see its docstring)
    -- `None` (default) reproduces the paper's network exactly; a value like `1.0`
    builds the `--reservoir` dense-input variant. The recurrent dynamics/update rule
    below are completely unaffected either way.

    `external_activity`, if given, is a precomputed boolean `(n_steps, N)` array (see
    `asyncstate.inputs.dataset_spikes.bin_spike_times`, one channel per X neuron,
    binned at `dt = tau/(3N)` -- window width `dt` *is* the "windowed presence check"
    the design calls for) used in place of the `z < m_X` random draw whenever an X
    neuron is the one picked for update -- this is how a real event-camera dataset
    drives the network instead of the paper's synthetic Bernoulli external input
    (Experiment 2's `--input-source nmnist`/`--input-source dvsgesture`, `pool`
    channel-mapping only -- see EXPERIMENTS.md for why `native` isn't offered here).
    `None` (default) is byte-for-byte identical to the pre-existing `z < m_X` behavior,
    and skips generating `x_draws` entirely (nothing needs it).
    """
    if rng is None:
        rng = np.random.default_rng(config.get("simulation", {}).get("seed", 0))

    theta = config["architecture"]["theta"]
    m_X = config["architecture"]["m_X"]
    sr_key = "SR_instantaneous" if sampling_rate == "instantaneous" else "SR_lagged"
    SR = config["sampling"][sr_key]

    J = build_connectivity(N, config, rng, input_p=input_p)
    J_E_E, J_E_I, J_E_X = J[("E", "E")], J[("E", "I")], J[("E", "X")]
    J_I_E, J_I_I, J_I_X = J[("I", "E")], J[("I", "I")], J[("I", "X")]

    sigma_e = np.zeros(N)
    sigma_i = np.zeros(N)
    sigma_x = np.zeros(N)

    n_steps = n_tau * 3 * N
    record_every = max(1, round(3 * N / SR))

    pop_choice = rng.integers(0, 3, size=n_steps)  # 0=E, 1=I, 2=X
    idx_choice = rng.integers(0, N, size=n_steps)
    x_draws = None if external_activity is not None else rng.random(n_steps)

    states_e_rec = []
    states_i_rec = []
    states_x_rec = []
    times_rec = []

    for step in range(n_steps):
        pop = pop_choice[step]
        idx = idx_choice[step]
        if pop == 2:
            if external_activity is None:
                sigma_x[idx] = 1.0 if x_draws[step] < m_X else 0.0
            else:
                sigma_x[idx] = 1.0 if external_activity[step, idx] else 0.0
        elif pop == 0:
            h = J_E_E[idx, :] @ sigma_e + J_E_I[idx, :] @ sigma_i + J_E_X[idx, :] @ sigma_x - theta
            sigma_e[idx] = 1.0 if h > 0 else 0.0
        else:
            h = J_I_E[idx, :] @ sigma_e + J_I_I[idx, :] @ sigma_i + J_I_X[idx, :] @ sigma_x - theta
            sigma_i[idx] = 1.0 if h > 0 else 0.0

        if (step + 1) % record_every == 0:
            states_e_rec.append(sigma_e.copy())
            states_i_rec.append(sigma_i.copy())
            states_x_rec.append(sigma_x.copy())
            times_rec.append((step + 1) / (3 * N))

    return BinaryNetworkResult(
        states_e=np.array(states_e_rec),
        states_i=np.array(states_i_rec),
        states_x=np.array(states_x_rec),
        sample_times_tau=np.array(times_rec),
        connectivity=J,
        config=config,
    )
