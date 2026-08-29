"""CLI entry point for the Fig. 2 reproduction.

    python scripts/run_fig2.py --config configs/fig2_binary_network.yaml [--dev]

Not runnable yet: `asyncstate.models.fig2_binary_network` is still a stub (see the plan
file -- implementation is a deliberately separate, follow-up pass). This script wires
up config loading, the model calls, and plotting so it "just works" once those
functions are implemented.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from asyncstate.models import fig2_binary_network as model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fig2_binary_network.yaml"))
    parser.add_argument("--dev", action="store_true", help="use the short dev-length simulation")
    parser.add_argument("--out", type=Path, default=Path("results/fig2"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    # TODO(implementation pass): sweep config["network_sizes"]["N"] via model.simulate,
    # compute population-averaged correlation and total/component current correlations
    # with asyncstate.metrics.correlation, and plot the Fig. 2C-equivalent
    # correlation-vs-N curve to `args.out`.
    raise NotImplementedError("asyncstate.models.fig2_binary_network is not implemented yet")


if __name__ == "__main__":
    main()
