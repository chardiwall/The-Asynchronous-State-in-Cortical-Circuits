# The Asynchronous State in Cortical Circuits

Reproduction of Renart, de la Rocha, Bartho, Hollender, Parga, Reyes & Harris,
["The Asynchronous State in Cortical Circuits"](https://doi.org/10.1126/science.1179850)
(*Science* 327:587-590, 2010). Originally targeted [BrainPy](https://brainpy.readthedocs.io/)
and [JAX](https://docs.jax.dev/) — see **Implementation backend** below for why the
models ended up as vectorized NumPy instead.

## Status

**All model/metrics modules implemented, full test suite green.** `pytest tests/ -v`:
29 passed. Implementation proceeded part by part (each part's tests green before the
next), matching the dependency order:

1. `asyncstate.calibration` + `asyncstate.metrics.*` (shared by everything downstream)
2. `asyncstate.inputs.correlated_poisson`
3. `asyncstate.models.fig1_feedforward_lif`
4. `asyncstate.models.fig2_binary_network`
5. `asyncstate.models.fig3_coba_network` (incl. the Fig. 3C-D voltage-clamp variant)

`pytest tests/ -m "not slow"` skips the slower statistical/smoke tests (full suite
runs in ~20s either way). **Not yet implemented**: the `scripts/run_fig*.py` CLIs are
still placeholders (`raise NotImplementedError`) — they need to sweep each model across
its config's parameter grid and produce the actual Fig. 1/2/3-style plots, which was
out of scope for this pass (model correctness + tests, not plotting/report generation).

## Implementation backend

The `jax`/`jaxlib` version resolved by this environment's package index (**0.11.1**,
the newest available here — a very early JAX release) makes `jax.lax.scan` over a long
sequential recursion impractically slow: a plain scalar-carry scan showed roughly
**quadratic** wall-clock scaling with sequence length (100k steps: ~4s; 300k steps:
~39s; 1M steps: did not finish in 5 minutes). Since every model here needs
1M-10M-step sequential time loops, this made `bp.DSRunner`/`jax.lax.scan` unusable at
the scales the tests need. All three models are instead implemented as **plain NumPy**
loops (vectorized across neurons/synapses within a single timestep, sequential only
over time) — the same 1M-step recursion that hung indefinitely under `lax.scan`
completes in well under a second in NumPy on this machine. `jax`/`brainpy` remain
listed in `requirement.txt`/`pyproject.toml` as intended dependencies; if you run this
on an environment with a modern `jaxlib`, the sequential loops in
`src/asyncstate/models/*.py` (each isolated behind a small internal helper, not spread
across the public API) are the natural place to swap back to `jax.lax.scan`/BrainPy.

## What's reproduced, and what isn't

| Figure | Model | Status |
|---|---|---|
| Fig. 1 | Feed-forward CUBA LIF pair, shared/correlated Poisson inputs | implemented + tested |
| Fig. 2 | Binary recurrent E/I/X network, correlation-vs-N scaling | implemented + tested |
| Fig. 3 (A-B) | Spiking COBA E/I recurrent network | implemented + tested |
| Fig. 3 (C-D) | Voltage-clamp variant, membrane-potential CCGs | implemented, not covered by the test suite (see module docstring) |
| Fig. 4 | In-vivo rat cortex recordings | **not reproduced** — no dataset in this repo |

The shared correlation/CCG analysis code (`asyncstate.metrics`) is written generically
enough to apply to real spike-train data later if a Fig. 4-equivalent dataset is ever
added, but no such script exists yet.

## Parameter provenance

Every numeric parameter in `configs/*.yaml` is transcribed from the paper's
[Supporting Online Material](docs/) (`docs/Supporting Online Material.pdf`, section 2,
"Materials and Methods") and cross-checked against the actual PDF page images, with the
one documented exception of the Fig. 3C-D `I_app` current-injection grid: the SOM's own
list of values is explicitly elided ("...") and isn't a clean arithmetic/geometric
sequence, so it can't be reconstructed exactly — see the caveat comment in
`configs/fig3_coba_network.yaml` (`voltage_clamp`) for how that grid is instead derived.

## Repo layout

```
configs/                   one YAML per figure, all SOM-sourced parameters
src/asyncstate/
  calibration.py            PSP-peak-amplitude -> synaptic weight solver
  metrics/                  correlation coefficient, jitter correction, CCG (SOM 2.3)
  inputs/                   mother-train / shared-input correlated Poisson generators
  models/                   one module per figure (fig1_*, fig2_*, fig3_*)
scripts/                    run_fig1.py / run_fig2.py / run_fig3.py CLIs (not yet implemented)
tests/                      pytest suite, written before any implementation
results/                    generated figures/data (gitignored)
```

## Design notes

- **Fig. 2's binary network** uses a Gillespie-style asynchronous single-neuron update
  rule (pick 1 of 3N neurons at random each step), not a fixed-dt clocked ODE — this
  doesn't fit BrainPy's clocked-update abstractions regardless of the NumPy-vs-JAX
  question above.
- Full-paper simulation lengths (e.g. Fig. 1's `L=10,000 s`, Fig. 2's `200,000 tau` x 50
  repeats) are impractical for tests/CI; every config exposes a short `dev` override,
  and the tests themselves run at even smaller scales than `dev`.
- Fig. 3's per-synapse conductances/delays are dense `(N_post, N_pre)` NumPy matrices —
  fine at the `dev` scale the tests use (N ~ 100), but this would not scale to the
  paper's full N_E=4000/N_I=1000/N_X=4000 network in this NumPy backend; a full-scale
  run needs either the JAX backend (once feasible) or a sparse-connectivity rewrite.

## Setup

```bash
pip install -e ".[dev]"
pytest tests/ -v
```
