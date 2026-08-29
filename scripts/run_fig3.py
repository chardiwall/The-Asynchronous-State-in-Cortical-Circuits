"""CLI entry point for the Fig. 3 reproduction.

    python scripts/run_fig3.py --config configs/fig3_coba_network.yaml [--dev]

Not runnable yet: `asyncstate.models.fig3_coba_network` is still a stub (see the plan
file -- implementation is a deliberately separate, follow-up pass). This script wires
up config loading, the model calls, and plotting so it "just works" once those
functions are implemented.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from asyncstate.models import fig3_coba_network as model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fig3_coba_network.yaml"))
    parser.add_argument("--dev", action="store_true", help="use the short dev-length simulation")
    parser.add_argument("--out", type=Path, default=Path("results/fig3"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    # TODO(implementation pass): run model.simulate (panels A-B: raster + rate traces +
    # spike-count correlation histogram via asyncstate.metrics), then sweep
    # model.derive_voltage_clamp_currents via model.simulate_voltage_clamp and
    # asyncstate.metrics.ccg for the panels C-D membrane-potential CCG analysis.
    # Compare mean rates against the paper's reported ~1 spk/s (E) / ~3.6 spk/s (I).
    raise NotImplementedError("asyncstate.models.fig3_coba_network is not implemented yet")


if __name__ == "__main__":
    main()
