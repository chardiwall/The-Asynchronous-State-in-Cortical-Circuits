"""CLI entry point for the Fig. 1 reproduction.

    python scripts/run_fig1.py --config configs/fig1_feedforward_lif.yaml [--dev]

Not runnable yet: `asyncstate.models.fig1_feedforward_lif` is still a stub (see the
plan file -- implementation is a deliberately separate, follow-up pass). This script
wires up config loading, the model calls, and plotting so it "just works" once those
functions are implemented.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from asyncstate.models import fig1_feedforward_lif as model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fig1_feedforward_lif.yaml"))
    parser.add_argument("--dev", action="store_true", help="use the short dev-length simulation")
    parser.add_argument("--out", type=Path, default=Path("results/fig1"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    # TODO(implementation pass): sweep config["panel_b"]["shared_fraction_p"] via
    # model.simulate_pair_shared_fraction and config["panel_cef"]["r_in_values"] via
    # model.simulate_pair_input_correlation, score each with
    # asyncstate.metrics.correlation, and plot Fig. 1B / 1C,E,F equivalents to `args.out`.
    raise NotImplementedError("asyncstate.models.fig1_feedforward_lif is not implemented yet")


if __name__ == "__main__":
    main()
