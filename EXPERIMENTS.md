# Reproduction experiments: what they show and how to use them

This document covers the five numbered experiments in `experiments/` (four
implemented, one a documented stub), each reproducing a set of panels from
Renart et al. 2010, *"The Asynchronous State in Cortical Circuits"*. Read
[README.md](README.md) first for repo layout and the NumPy-vs-JAX backend note;
this document is about the science each experiment demonstrates and how to poke at it.

**The five experiments tell one connected story:**
1. **Experiment 1** (Fig. 1) — a naive pair of neurons: shared/correlated input
   creates correlated (even amplified) output. This is the "problem."
2. **Experiment 2** (Fig. 2) — an idealized recurrent network: dense connectivity and
   shared input would predict the same problem, but strong recurrent coupling actively
   cancels it, and the cancellation gets *better* as the network gets bigger.
   This is the "mechanism."
3. **Experiment 3** (Fig. 3A-B) — the same mechanism in a network of realistic spiking
   neurons. This is the "biological plausibility" check.
4. **Experiment 4** (Fig. 3C-D) — a specific experimentally testable signature (a
   voltage-clamp sweep) that makes Experiment 3's mechanism directly falsifiable: does
   a real cortical circuit show the predicted V-shaped correlation-vs-holding-potential
   curve? This is the "prediction."
5. **Experiment 5** (Fig. 4) — where that prediction would be checked against real
   cortical tissue. **Not implemented here** — no dataset available (see its section
   below for what running it would need).

Experiments 1-4 share the same CLI shape:
```bash
python experiments/experiment1_pairwise_correlation.py [--config PATH] [--full] [--out DIR] [--seed N]
```
- `--config`: path to the YAML config (defaults to the matching file in `configs/`).
- `--full`: use the paper-exact parameters instead of the fast `dev` scale. For all
  four scripts this is **not practically runnable** in this repo's plain-NumPy
  backend (documented in each script's module docstring) — it exists for parameter
  fidelity/reference, not as something to wait for.
- `--out`: output directory for the PNGs (defaults to `results/experiment1`,
  `experiment2`, `experiment3`, `experiment4`).
- `--seed`: override the RNG seed for a different random realization; omit it to use
  the config's own seed (reproducible by default).

To experiment, either pass a modified copy of the config (`--config my_config.yaml`)
or edit the YAML in place — every number the scripts use comes from `configs/*.yaml`,
nothing is hardcoded in the scripts themselves except the small `dev`-mode
compensations noted below.

---

## Experiment 1 — shared input in a feed-forward pair (Fig. 1)

**Objective.** Take the simplest possible case — two independent leaky
integrate-and-fire neurons, no recurrence — and ask: if they share some of their
input, or their inputs are statistically correlated, how correlated does their
*output* spiking become?

**What it communicates.** Two things, both making correlation transfer look
*dangerous*: (1) output correlation grows roughly linearly with the fraction of
literally-shared inputs (panel B); (2) output correlation grows explosively with
even a *tiny* amount of input correlation once you have ~250 inputs, because the
gain is proportional to the number of inputs (`c ≈ p + N·r_in`, the paper's own
eq. 1) — panel E's "E inputs only" curve is already near-saturated by `r_in=0.025`.
Panels C/F show what the underlying synaptic currents and membrane potential look
like for one example trial of each case.

**How to interpret the output:**
- `fig1B_shared_fraction.png`, `fig1E_input_correlation.png`: x-axis is the swept
  parameter (`p` or `r_in`); dashed line is `c` (correlation of the net synaptic
  drive into the two cells), circles are `r_out` (correlation of the two cells'
  output spike trains). They should track each other and rise together.
- `fig1E...`: **two** curves are overlaid, "E inputs only" (green) and "E and I"
  (purple). The paper's real figure shows E-only saturating much faster than E+I
  (inhibition suppresses the amplification) — in this reproduction the two curves
  saturate at a similar rate (documented gap: this model's E and I input pools are
  each internally correlated but not correlated *with each other*; see the script's
  module docstring).
- `fig1C_example_E_only.png`, `fig1F_example_E_and_I.png`: top = input raster,
  middle = synaptic drive (green=E, red=I, black=total), bottom = membrane voltage.
  Note panel C's E-only example is in a saturated, near-continuous-firing regime
  (a real consequence of the literal SOM parameters with no inhibition to balance
  them — also documented in the script) — panel F (E+I) is the more realistic-looking
  one of the pair.

**Experimenting.** In `configs/experiment1_pairwise_lif.yaml`:
- `panel_b.shared_fraction_p` / `panel_cef.r_in_values`: the swept x-axis values —
  add points, extend the range, etc.
- `synapse.epsp_peak_mV` / `ipsp_peak_mV`: the single-spike PSP calibration target;
  making these bigger pushes the pair toward the same saturated regime panel C is
  already in (try `1.5`/`-1.5` to see it happen at a smaller `p`/`r_in`).
- `panel_cef.input_rate_hz`: lowering this (e.g. to `10`) should pull panel C's
  E-only example out of saturation into sparser, more irregular firing.
- `simulation.dev.length_s` (`20.0` by default): longer runs give less noisy
  `c`/`r_out` estimates at the cost of runtime — scales roughly linearly, so `100.0`
  should take ~5x as long as the default.

**Implications.** This is the paper's motivating puzzle: naive feed-forward
summation of shared/correlated presynaptic activity should make nearby cortical
neurons strongly correlated, which would be bad for population coding. Experiments 2
and 3 exist to show that recurrent circuits don't actually work this way.

---

## Experiment 2 — decorrelation in an idealized recurrent network (Fig. 2)

**Objective.** Build a network where excitatory, inhibitory, and external neurons
are *densely* connected (connection probability independent of network size `N`,
so every pair still shares a fixed fraction of input even as `N→∞`) and *strongly*
coupled, then ask whether recurrence can undo the Experiment 1 problem as the network
grows.

**What it communicates.** Population-averaged firing correlation `r` and total
current correlation `c` both **decrease with N** (`c ~ 1/√N`, `r ~ 1/N`, panel C) —
the opposite of what Experiment 1's naive picture would predict for shared input.
Panel G shows the *distribution* behind that average: individual pairwise
correlations are still widely spread (some clearly positive, some negative), it's
specifically the *population average* that's small. Panel D shows the mechanism in
action: excitatory, inhibitory, and external population activity track each other
more and more tightly as `N` grows — recurrent inhibition is "cancelling"
fluctuations in excitation almost as fast as they happen.

**How to interpret the output:**
- `fig2C_correlation_vs_N.png`: log-log axes. Filled squares (`c`) should sit above
  open squares (`r`) and both should trend downward with `N`, roughly parallel to
  the grey `1/√N`/`1/N` reference lines (anchored to the data at the smallest `N`,
  not derived from the theory — see the script's docstring). At `dev` scale the
  trend is directionally correct but visibly noisier than a clean power law: the
  correlation *estimate* itself has sampling noise that shrinks with more samples,
  not with `N` — `--full`, if it were runnable, would show a cleaner curve.
- `fig2G_correlation_histogram.png`: should look wide and roughly symmetric around
  a small mean (printed in the console output) — this is the paper's
  "`σ_r ≫ r̄`" point.
- `fig2D_population_tracking.png`: two stacked panels, small `N` (top) vs. large
  `N` (bottom), z-scored population activity for E/I/X. Compare how tightly the
  green/red/black traces overlap in the two panels — tighter overlap = better
  tracking = stronger decorrelation.

**Experimenting.** In `configs/experiment2_binary_network.yaml`:
- `network_sizes.dev.N`: the swept sizes — add a point, or push the top of the
  range up (runtime grows faster than linearly with `N`, since each elementary
  update is an O(N) dot product and total updates also scale with N).
- `couplings.j_EI` / `j_II` (inhibitory couplings, currently `-10`/`-9`): weaken
  these (move toward `0`) and re-run — the network should lose its ability to
  track/decorrelate, and `r`/`c` in panel C should stop decreasing with `N` (or
  even start increasing) as the excitation/inhibition balance breaks down.
  This is a good way to *feel* why the balance matters, not just read about it.
- `architecture.p` (connection probability, `0.2`): the theory's dense-network
  regime assumes this stays fixed as `N` grows, which the script already does;
  changing it changes the *absolute* correlation level in panel C without
  necessarily breaking the scaling trend.
- `simulation.dev.n_tau` (the script floors this at 1000 for panels C/G — see its
  docstring): raising the floor in the script, or just accepting a longer run,
  reduces the sampling-noise floor discussed above.

**Implications.** This is the paper's core theoretical claim: a network can be
simultaneously *densely connected* (lots of shared input, the Experiment 1 danger
condition) and *asynchronous* (weakly correlated output), as long as it's also
*strongly coupled* — the same strong coupling that makes fluctuations big enough to
matter is what lets inhibition track and cancel them. It's a genuinely
counter-intuitive result: more shared input, but not more correlated output.

---

## Experiment 3 — the same mechanism in a realistic spiking network (Fig. 3A-B)

**Objective.** Replace the idealized binary neurons of Experiment 2 with
conductance-based spiking integrate-and-fire neurons (synaptic delays, realistic
time constants, Poisson external drive) — closer to an actual cortical circuit — and
ask: does the same decorrelation still happen?

**What it communicates.** Panels A/B are the spiking-network analogue of
Experiment 2's result: irregular, asynchronous-looking firing (panel A) with a
correlation distribution centered near zero (panel B).

**How to interpret the output:**
- `fig3A_raster_and_rates.png`: top = raster (I red, E green, sorted by rate),
  bottom = instantaneous population rate. Console output prints mean E/I rates —
  compare to the paper's own ~1 spk/s (E) / ~3.6 spk/s (I). Watch for the E and I
  rate traces rising and falling together — that's the same tracking phenomenon as
  Experiment 2's panel D, now in a spiking network.
- `fig3B_correlation_histogram.png`: like Experiment 2's panel G, but for
  spike-count correlations in this network. At `dev` scale (`N_E=100` vs. the
  paper's `4000`) the mean is noticeably above the paper's near-zero result —
  expected, since decorrelation strengthens with `N` (Experiment 2's own point), and
  dev scale has 40x less network to work with.

**Experimenting.** In `configs/coba_network.yaml` (also used by
Experiment 4, see its section below):
- `synapse.g_EI_nS` / `g_II_nS` (inhibitory conductances, `40.0` each): as with
  Experiment 2's `j_EI`/`j_II`, weakening these should degrade the asynchronous
  firing in panel B.
- `external_input.rate_hz` (`2.5`): raising this drives the network harder —
  watch panel A's rates climb and panel B's correlation distribution shift.
- Note: `experiment3_spiking_network.py` automatically multiplies the config's
  synapse conductances by a fixed factor (`DEV_CONDUCTANCE_SCALE = 7`, defined near
  the top of the script) whenever `--full` is *not* passed. This compensates for the
  paper's conductances being calibrated for `N_E=4000`; at `dev` scale's `N_E=100`
  (40x fewer synapses per neuron) the literal values leave the network completely
  silent (verified: 0 spikes). If you change
  `simulation.dev.N_E`/`N_I`/`N_X`, you may need to re-tune this constant — the value
  was found by a small manual search, not derived.

**Implications.** Confirms the Experiment 2 mechanism isn't an artifact of the
binary-neuron simplification — it survives in a network of neurons with real
membrane dynamics, conductance-based synapses, and transmission delays.

---

## Experiment 4 — the voltage-clamp cancellation test (Fig. 3C-D)

**Objective.** In the *same* network as Experiment 3 (spiking disabled instead),
directly test the theory's cancellation mechanism: if E and I currents are actively
cancelling at rest, then holding a cell pair away from rest — toward the inhibitory
reversal potential (isolating EPSPs) or the excitatory reversal potential (isolating
IPSPs) — should *unmask* much larger correlations than you see at rest.

**Note on shared config.** `experiment4_voltage_clamp.py` imports the same model
module (`asyncstate.models.coba_network`) and the same config file
(`configs/coba_network.yaml`) as Experiment 3 — it's genuinely one
network, just run in a different mode (constant-current injection, no spiking,
instead of free-running spiking dynamics), so neither the model nor the config is
owned by a single experiment number.

**What it communicates.** Panel D's V-shaped curve (minimum at rest, rising toward
both reversal potentials) is exactly the cancellation prediction, made testable with
an intracellular electrode: correlated EPSPs and correlated IPSPs are each
individually large, but they cancel at rest and get unmasked as you clamp away from
it.

**How to interpret the output:**
- `fig3D_ccg_peak_vs_holding_potential.png`: x-axis is holding potential (mV),
  dotted vertical lines mark the I reversal (-80 mV), rest (-70 mV), and E reversal
  (0 mV). Look for the minimum sitting at/near rest and the curve rising on both
  sides — that V-shape *is* the result.
- `fig3C_membrane_ccg_examples.png`: the actual cross-correlogram (not just its
  peak) at three of those holding potentials, lag on the x-axis. All three should
  peak near zero lag; compare their heights against panel D's numbers at the same
  potentials.

**Experimenting.** In `configs/coba_network.yaml`:
- `voltage_clamp.target_holding_potentials_mV`: the full paper grid is 9 points;
  `--full` uses all of them, `dev` mode uses a 5-point subset defined directly in
  the script (`_load_config`) — edit that list there for a finer/coarser dev sweep.

**Implications.** This closes the loop from theory (Experiment 2/3) to something
falsifiable: the paper isn't just claiming cortical circuits *could* work this way,
it's proposing a specific intracellular-recording experiment that would show a
V-shaped correlation-vs-holding-potential curve if they do, and a flat one if they
don't. Experiment 5 is where that prediction would be checked against real tissue.

---

## Experiment 5 — in vivo rat cortex recordings (Fig. 4)

**Status: not implemented — no dataset available.**

**Objective.** Test the model's predictions (Experiments 1-4) experimentally, by
checking whether real cortical spike trains show the same near-zero-mean,
widely-distributed pairwise correlation the mechanism predicts.

**What the paper did.** Multi-electrode (silicon probe) recordings of ~100
simultaneous neurons in somatosensory and auditory cortex of urethane-anesthetized
rats, comparing "activated" (ACT, REM-sleep-like) and "inactivated" (InACT,
slow-wave-sleep-like) brain states, across 11 recording sessions in 9 rats. During
ACT states, spiking correlations were very low on average but widely distributed
(many negative); InACT states showed an artificially positive bias driven by global
up/down-state modulation, which disappeared once that shared modulation was
corrected for (their "Up-St" analysis).

**What running this would need.** A dataset of simultaneously-recorded spike trains
from cortex, ideally with an ACT/InACT (or comparable behavioral-state) label per
recording (e.g. a public resource such as CRCNS — none is vendored or referenced in
this repo); spike sorting if starting from raw traces; ACT/InACT state
classification per the paper's SOM criteria; and an Up-state-correction analysis
(regressing out shared global-activity modulation before computing pairwise
correlations).

**What's already reusable.** `asyncstate.metrics.correlation`,
`asyncstate.metrics.ccg`, and `asyncstate.metrics.activity` all operate on plain
NumPy arrays of spike times or binary spike trains — they don't assume the data came
from a simulation, so no changes would be needed there to consume real recordings.
Only the data-loading/state-classification/Up-state-correction layer above them is
missing. Run `python experiments/experiment5_in_vivo_recordings.py` for this same
explanation on the command line.

---

## `--reservoir` — is this network a good reservoir-computing substrate?

Available on Experiment 2 (`experiment2_binary_network.py`) and Experiments 3/4
(`experiment3_spiking_network.py`/`experiment4_voltage_clamp.py`) — not Experiment 1,
which has no recurrent network to replace. Replaces the input pathway (X→E, X→I)
with a dense, classic-ESN-style `W_in` — every external neuron connects to every
recurrent neuron — instead of the paper's own sparse (p=0.2), population-structured
input projection. **The recurrent E-E/E-I/I-E/I-I network and the neuron/synapse
dynamics are completely untouched** — same connectivity probability, same weights,
same binary/LIF update rule. Per-synapse input weight is rescaled so the *aggregate*
expected input drive per neuron is unchanged, isolating "structure of input wiring"
as the only manipulated variable.

**Objective.** Reservoir computing needs a fixed, untrained, richly-varying
recurrent substrate whose activity a trained linear readout can decode — which
means it needs *low redundancy* between units (see participation ratio, below).
This mode asks: does this paper's decorrelation mechanism — which the whole rest of
this repo is about — survive being used that way? And it happens to be a stringent
test: dense input wiring means every neuron shares 100% of its input instead of
20%, which is exactly the "shared input fraction" Experiment 1's panel B showed
drives naive output correlation *up*. If the paper's mechanism is as robust as
claimed, this is close to the hardest condition it should still handle.

**How to interpret the output.** Both scripts write a second, `_reservoir`-suffixed
set of the same panels described above, plus a printed **participation ratio** (PR)
— effective dimensionality of population activity: `PR≈1` means one shared mode
(redundant, poor reservoir), `PR≈N` means variance spread evenly across all neurons
(maximally diverse, ideal for a linear readout). Run the script once with and once
without `--reservoir` into the same `--out`, then compare the two PNG sets and the
two PR numbers directly.

**Results so far.** Experiment 2 (binary network): the correlation-vs-N trend, the
wide near-zero histogram, and the population-tracking illustration all persist under
`--reservoir` almost unchanged (PR ~310-325/1024 in both modes) — the decorrelation
mechanism does not depend on the paper's specific sparse input structure. Experiment
3 (COBA network): Experiment 4's panels C/D (voltage-clamp, no spiking) look
comparable between modes, but Experiment 3's panels A/B go **silent** (0 spikes) at
`dev` scale under `--reservoir` — diagnosed, not a bug: the input-weight rescale
preserves *mean* input drive but not its *variance* (which falls with the density
increase), and `DEV_CONDUCTANCE_SCALE` already sits at a fragile,
fluctuation-dependent operating point (see that constant's docstring). Run
`python scripts/explain_reservoir.py --model coba` to see the exact
mean-preserved/variance-dropped numbers behind this. The Experiment 2 result is the
more reliable evidence for the underlying question; the Experiment 3 finding is
best read as "the dev-scale rate-calibration hack is fragile to this manipulation,"
not "dense input breaks the mechanism" — `--full`'s unscaled parameters may not
share this fragility, but aren't runnable here to check.

**Relevance to reservoir optimization / task classification.** A network that stays
asynchronous is, by construction, a high-effective-dimensionality substrate — the
property that lets a linear readout extract many independent, non-redundant
features (the standard "separation property" argument in reservoir computing).
That dense ESN-style input wiring doesn't collapse this (at least for Experiment 2)
is a directly usable result for anyone building a spiking reservoir with this kind
of E/I architecture: input encoding can be simple/dense without sacrificing
representational diversity, because the recurrent dynamics do the decorrelating
work. A full trained-readout classification demo (e.g. decode which input condition
drove the network from a snapshot of population activity) would be the natural next
step to turn "high PR" into a directly measured task-performance number, but isn't
built here — participation ratio is used as the concrete, standard proxy instead.

**Experimenting.**
- `python scripts/explain_reservoir.py --model binary` / `--model coba`: prints a
  detailed, numeric walkthrough of exactly what changes and what doesn't (recurrent
  connectivity identity check, input density/weight/drive comparison, the
  shared-input-fraction argument in concrete numbers, and the headline diagnostics)
  — read this first if the summary above raises questions.
- The rescale is deliberately a *design choice*, not derived from the paper: try
  changing `build_connectivity`/`build_network`'s `input_p` rescale from
  mean-preserving (`p / input_p`) to something else (e.g. variance-preserving,
  `sqrt(p / input_p)`) and see how the Experiment 3 silencing changes — the
  mean-vs-variance tradeoff is fundamental (a single scalar rescale can preserve one
  or the other, not both), so this is a real, informative knob, not just a bug
  workaround.

---

## `--input-source` — real event-camera data instead of synthetic input

Available on Experiment 2 (`experiment2_binary_network.py`) and Experiments 3/4
(`experiment3_spiking_network.py`/`experiment4_voltage_clamp.py`) — not Experiment 1,
whose entire design *is* the synthetic parametric sweep over shared-input-fraction
`p`/input-correlation `r_in`, which a fixed real recording has no equivalent of.
Replaces the X (external) population's drive with real spike data from N-MNIST or
DVS Gesture (via the [`tonic`](https://tonic.readthedocs.io/) library), instead of
the paper's synthetic Poisson/Bernoulli process — orthogonal to `--reservoir` (which
only changes X's *wiring* density, not its *content*; the two flags can be
combined). **The recurrent E-E/E-I/I-E/I-I network and neuron/synapse dynamics are
completely untouched**, exactly as with `--reservoir`.

**Objective.** Every other manipulation in this repo asks "does the decorrelation
mechanism survive *structural* stress" (dense wiring, network size). This asks a
different question: does it survive when the driving statistics themselves aren't
the idealized, stationary Poisson process the theory assumes, but the messy,
bursty, spatiotemporally structured statistics of a real event camera?

**Setup.** Requires the `datasets` extra installed (`pip install -e ".[datasets]"`)
— on this repo's environment this resolved `tonic==1.4.3` without touching numpy
(no published `tonic` version's numpy constraint was actually enforced by pip's
resolver here; if yours differs, the numpy version tonic pulls in is worth a
sanity-check `pytest tests/ -v` afterward). First run of a given dataset downloads
it via `tonic` to `--dataset-root` (default `data/`, gitignored) — N-MNIST is
~1.1GB, DVS Gesture is multi-GB; point `--dataset-root` at a pre-downloaded copy to
avoid a redownload (see `tests/test_dataset_spikes_tonic_integration.py`'s module
docstring for tonic's own offline-detection behavior).

**Known, diagnosed effect on Experiment 2's N-sweep**: with `--input-source` set,
panel C's network goes completely silent (r/c collapse to 0, participation ratio 0)
above some N (empirically, ~256 with DVS Gesture at dev `n_tau`). This is not a bug,
and not a sign of decorrelation succeeding -- it's a genuine statistical mismatch,
diagnosed as follows. `binary_network`'s elementary step `dt = tau/(3N)` shrinks as
N grows, so `m_X`'s implied instantaneous rate (`m_X / dt`, the density an X
neuron's real substitute would need to match) scales *up* proportionally with N (at
N=1024, dev `tau_ms=10`, that's ~30,720 Hz). A real DVS Gesture recording's actual
per-channel event rate is fixed by the camera and recording, independent of
whatever N you choose to pool it down to -- nowhere near enough to keep pace at
large N. Per `--rate-mode normalize`'s design (never fabricate events to inflate a
rate), nothing compensates for this gap, so the pooled channels simply are that
sparse, and the network has too little drive to sustain any activity. The script
prints an explicit `[network silent -- ...]` warning on any panel C row where this
happens, rather than letting a misleadingly-clean `r=0.0000` be read as evidence of
decorrelation. This is specific to Experiment 2's `dt`-scales-with-N architecture;
Experiments 3/4's `coba_network` uses a fixed `dt` (from `configs/coba_network.yaml`)
independent of N_X, so they don't share this failure mode.

**Four hyperparameters**, each with a `random`-safe default (unused when
`--input-source random`, the default):
- `--channel-mapping {pool, native}` (default `pool`): `pool` spatially groups the
  dataset's raw pixel×polarity channels into exactly `N_X` bins (contiguous 2D
  sensor blocks, not scrambled — a real camera's spatial structure is part of what's
  being tested); `native` instead overrides `N_X` to the dataset's full raw channel
  count (2,312 for N-MNIST, 32,768 for DVS Gesture). **Experiment 2 only supports
  `pool`** — its binary network structurally couples N_E=N_I=N_X=N (the paper's own
  symmetric 3N construction, SOM p.18), so an independently-sized N_X isn't
  representable there without deviating from the paper's model; Experiments 3/4's
  `coba_network` already takes independent N_E/N_I/N_X (matching the paper's own
  asymmetric Fig. 3 parameters), so both modes work there. `native` mode's dense
  `(N_post, 32768)` connectivity matrices are correspondingly much slower — expect
  minutes rather than seconds, especially at `--full` scale.
- `--rate-mode {normalize, native}` (default `normalize`): `normalize` thins each
  pooled channel's real events down toward the config's target external rate when
  the empirical rate exceeds it (never fabricates events to pad a rate *up*);
  `native` uses real event timing/rate completely as-is.
- `--duration-mode {concatenate, truncate}` (default `concatenate`): `concatenate`
  chains distinct dataset samples until the simulation's target duration is reached,
  then truncates the tail to fit exactly; `truncate` instead shortens the
  simulation to one sample's own native length (N-MNIST ~300ms/sample; DVS Gesture
  ranges from a couple of seconds up to several).
- `--dataset-root PATH` (default `data/`): where `tonic` reads/caches dataset files.

**Sample selection** is seed-deterministic (same `--seed` always picks the same
sample(s)) and drawn from the dataset's train split only, across any/all classes —
not restricted to one digit/gesture.

**Results directory.** Output lands in a subdirectory per input source:
`results/experimentN/{random,nmnist,dvsgesture}/` — the existing `_reservoir`
filename suffix still applies within each.

**Implementation.** `src/asyncstate/inputs/dataset_spikes.py` holds the pure
pooling/rate-normalization/duration-assembly/binning logic (no `tonic` dependency —
tested with synthetic event arrays, `tests/test_inputs_dataset_spikes.py`);
`src/asyncstate/inputs/tonic_loader.py` is the one module that actually imports
`tonic` (tested against real data, `@pytest.mark.dataset`,
`tests/test_dataset_spikes_tonic_integration.py`); `experiments/_dataset_input.py`
is the shared CLI-layer glue connecting them to `coba_network`/`binary_network`'s
new `external_activity` parameter. `--input-source random` never imports `tonic` at
all.
