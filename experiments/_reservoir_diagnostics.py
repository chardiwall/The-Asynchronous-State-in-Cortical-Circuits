"""Shared `--reservoir` diagnostic helper for the `coba_network` experiments
(`experiment3_spiking_network.py`, `experiment4_voltage_clamp.py`) -- both operate on
the same underlying network (`asyncstate.models.coba_network`) and need the same
input-drive comparison print. Factored out after a code review flagged the two
scripts' independent copies of this block as duplication that had already begun to
drift (experiment3's copy was more detailed than experiment4's).

Leading underscore: an internal helper shared between experiment scripts, not itself
an experiment entry point -- same convention as each script's own `_load_config`,
`_plot_panel_*` helpers.
"""
from __future__ import annotations

import numpy as np

from asyncstate.models import coba_network as model


def print_reservoir_input_drive_diagnostic(
    config: dict, rng: np.random.Generator, input_p: float
) -> dict:
    """Print the `--reservoir` input-drive comparison -- mean aggregate drive (which
    the weight rescale preserves) vs. mean sum-of-squares (which sets fluctuation
    size and is NOT preserved; see `coba_network.build_network`'s docstring) -- and
    return the built reservoir-mode network, so the caller can pass it to
    `model.simulate` as `net=...` instead of building an equivalent network a second
    time for the actual run.

    Builds both a default (`input_p=None`) and reservoir (`input_p=input_p`) network
    by consuming `rng` directly (same as `build_network` normally would), so the
    printed diagnostic numbers reflect the actual network this run's seed produces,
    not an arbitrary fixed reference seed.
    """
    p = config["connectivity"]["p"]
    print(
        f"Reservoir mode: input connectivity density {p:g} -> 1.0 "
        f"(shared-input fraction {p:g} -> 1.0, the maximal/most adversarial "
        "condition for the decorrelation mechanism -- see experiment3_spiking_network.py's module docstring)."
    )
    net_default = model.build_network(config, rng, input_p=None)
    net_reservoir = model.build_network(config, rng, input_p=input_p)
    g_default = net_default["proj"][("E", "X")]["g_uS"]
    g_reservoir = net_reservoir["proj"][("E", "X")]["g_uS"]
    print(
        f"  input drive to E cells -- mean(sum): default={g_default.sum(axis=1).mean():.4f}  "
        f"reservoir={g_reservoir.sum(axis=1).mean():.4f}  (should match: mean drive preserved)"
    )
    print(
        f"  input drive to E cells -- mean(sum of squares, sets fluctuation size): "
        f"default={(g_default**2).sum(axis=1).mean():.5f}  reservoir={(g_reservoir**2).sum(axis=1).mean():.5f}  "
        f"(will NOT match -- expect roughly a {p:g}x reduction; if the run below shows "
        f"near-zero rates, this is why)"
    )
    return net_reservoir
