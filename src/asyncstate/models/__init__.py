"""Simulated models from the paper, one module per main-text figure.

- `fig1_feedforward_lif`: feed-forward CUBA LIF pair. SOM p.19.
- `fig2_binary_network`: binary recurrent network, asynchronous Gillespie-style update.
  SOM p.18.
- `fig3_coba_network`: spiking COBA E/I recurrent network, incl. the Fig. 3C-D
  voltage-clamp variant. SOM p.20-21.

All three are implemented as vectorized NumPy simulations rather than BrainPy/JAX
(`bp.DSRunner`/`jax.lax.scan`): the `jax`/`jaxlib` version resolved by this
environment's package index (0.11.1) showed pathological wall-clock scaling for
sequential `lax.scan` recursions at the lengths needed here -- see each module's
"Implementation note" for the measurements. `jax`/`brainpy` remain listed as project
dependencies for a future run on a newer jaxlib.

Fig. 4 (in-vivo rat recordings) has no simulated model -- it is real experimental data
not included in this repo.
"""
