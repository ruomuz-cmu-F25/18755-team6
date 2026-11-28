"""Render structural-connectivity curves from a saved disruption experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from transnet.visualization import save_disruption_plot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/experiment_summary.csv", type=Path)
    parser.add_argument("--output", default="outputs/figures/disruption_comparison.png", type=Path)
    args = parser.parse_args()
    save_disruption_plot(pd.read_csv(args.input), args.output)


if __name__ == "__main__":
    main()
