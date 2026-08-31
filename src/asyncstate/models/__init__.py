"""Simulated models backing the repo's 5 experiments (see EXPERIMENTS.md).

- `pairwise_lif`: feed-forward CUBA LIF pair. SOM p.19. Backs Experiment 1
  (`experiments/experiment1_pairwise_correlation.py`), Fig. 1 in the paper.
- `binary_network`: binary recurrent network, asynchronous Gillespie-style update.
  SOM p.18. Backs Experiment 2 (`experiments/experiment2_binary_network.py`),
  Fig. 2 in the paper.
- `coba_network`: spiking COBA E/I recurrent network, incl. the voltage-clamp
  variant. SOM p.20-21. Backs both Experiment 3
  (`experiments/experiment3_spiking_network.py`, Fig. 3A-B) and Experiment 4
  (`experiments/experiment4_voltage_clamp.py`, Fig. 3C-D) -- one network, two
  operating modes (spiking vs. constant-current voltage clamp).

All three are implemented as vectorized NumPy simulations rather than BrainPy/JAX
(`bp.DSRunner`/`jax.lax.scan`): the `jax`/`jaxlib` version resolved by this
environment's package index (0.11.1) showed pathological wall-clock scaling for
sequential `lax.scan` recursions at the lengths needed here -- see each module's
"Implementation note" for the measurements. `jax`/`brainpy` remain listed as project
dependencies for a future run on a newer jaxlib.

Experiment 5 (in-vivo rat recordings, Fig. 4 in the paper) has no simulated model --
it is real experimental data not included in this repo; see
`experiments/experiment5_in_vivo_recordings.py` for what reproducing it would need.
"""
