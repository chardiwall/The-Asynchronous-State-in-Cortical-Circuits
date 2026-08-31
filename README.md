# The Asynchronous State in Cortical Circuits

Reproduction of Renart, de la Rocha, Bartho, Hollender, Parga, Reyes & Harris,
["The Asynchronous State in Cortical Circuits"](https://doi.org/10.1126/science.1179850)
(*Science* 327:587-590, 2010). Originally targeted [BrainPy](https://brainpy.readthedocs.io/)
and [JAX](https://docs.jax.dev/) — see **Implementation backend** below for why the
models ended up as vectorized NumPy instead.

## Status

The repo is organized around 5 numbered **experiments** (see
[EXPERIMENTS.md](EXPERIMENTS.md)), matching the paper's actual narrative arc rather
than its figure numbering 1:1 (Experiments 3 and 4 both come from the paper's Fig. 3,
split by operating mode — spiking vs. voltage-clamp).

**All model/metrics modules implemented, full test suite green.** `pytest tests/ -v`.
Implementation proceeded part by part (each part's tests green before the next),
matching the dependency order:

1. `asyncstate.calibration` + `asyncstate.metrics.*` (shared by everything downstream)
2. `asyncstate.inputs.correlated_poisson`
3. `asyncstate.models.pairwise_lif` (Experiment 1)
4. `asyncstate.models.binary_network` (Experiment 2)
5. `asyncstate.models.coba_network` (backs Experiment 3's spiking panels and
   Experiment 4's voltage-clamp panels)

`pytest tests/ -m "not slow and not dataset"` skips the slower statistical/smoke
tests and the real-`tonic` dataset-integration tests (full suite runs in under a
minute either way). **`experiments/experiment{1,2,3,4}_*.py` are also
implemented** — each sweeps its model across a config parameter grid and writes the
corresponding plots to `results/`. See [EXPERIMENTS.md](EXPERIMENTS.md) for what each
experiment's output shows, how to interpret it, and how to experiment with it.

Experiments 2/3/4 additionally support `--input-source {random, nmnist, dvsgesture}`
— driving the network with real event-camera data instead of synthetic Poisson/
Bernoulli input (requires the `datasets` extra: `pip install -e ".[datasets]"`). See
EXPERIMENTS.md's `--input-source` section for the full narrative.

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

| Experiment | Paper figure | Model | Status |
|---|---|---|---|
| 1 — Pairwise correlation vs. shared input | Fig. 1 | `pairwise_lif` | implemented + tested |
| 2 — Binary recurrent network decorrelation | Fig. 2 | `binary_network` | implemented + tested |
| 3 — Spiking network raster/correlation | Fig. 3A-B | `coba_network` (spiking mode) | implemented + tested |
| 4 — Voltage-clamp cancellation test | Fig. 3C-D | `coba_network` (voltage-clamp mode) | implemented, not covered by the test suite (see module docstring) |
| 5 — In-vivo rat cortex recordings | Fig. 4 | none | **not implemented** — no dataset in this repo |

The shared correlation/CCG analysis code (`asyncstate.metrics`) is written generically
enough to apply to real spike-train data later if an Experiment-5-equivalent dataset
is ever added — see `experiments/experiment5_in_vivo_recordings.py` for what that
would need.

## Parameter provenance

Every numeric parameter in `configs/*.yaml` is transcribed from the paper's
[Supporting Online Material](docs/) (`docs/Supporting Online Material.pdf`, section 2,
"Materials and Methods") and cross-checked against the actual PDF page images, with the
one documented exception of the Experiment 4 (Fig. 3C-D) `I_app` current-injection
grid: the SOM's own list of values is explicitly elided ("...") and isn't a clean
arithmetic/geometric sequence, so it can't be reconstructed exactly — see the caveat
comment in `configs/coba_network.yaml` (`voltage_clamp`) for how that
grid is instead derived.

## Repo layout

```
configs/                   one YAML per experiment, all SOM-sourced parameters
                            (coba_network.yaml is shared by Experiments 3 and 4 --
                            named after the model it parameterizes, not either
                            experiment)
src/asyncstate/
  calibration.py            PSP-peak-amplitude -> synaptic weight solver
  metrics/                  correlation coefficient, jitter correction, CCG (SOM 2.3)
  inputs/                   mother-train / shared-input correlated Poisson generators
                             (correlated_poisson.py, synthetic), plus real
                             event-camera dataset support (dataset_spikes.py, pure
                             logic; tonic_loader.py, the tonic-dependent seam)
  models/                   one module per underlying model (pairwise_lif, binary_network,
                             coba_network -- coba_network backs both Experiments 3 and 4)
experiments/                experiment1-5_*.py CLIs (see EXPERIMENTS.md), plus
                             _reservoir_diagnostics.py/_dataset_input.py (shared
                             glue for --reservoir/--input-source, not experiments
                             themselves)
scripts/                    explain_reservoir.py -- cross-cutting diagnostic, not an experiment
tests/                      pytest suite, written before any implementation
data/                       tonic dataset cache (N-MNIST/DVS Gesture, gitignored)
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

For real event-camera dataset input (`--input-source nmnist`/`dvsgesture` on
Experiments 2/3/4), also install the `datasets` extra:

```bash
pip install -e ".[dev,datasets]"
```
