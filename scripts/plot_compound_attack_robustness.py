"""Plot held-out compound airport-and-route attack robustness across severities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LEVELS = (1, 5, 10)


def load_results(run: Path) -> dict:
    return json.loads((run / "test_results.json").read_text())


def metric(result: dict, failure_type: str, level: int, policy: str, name: str) -> float:
    values = result["by_disruption_and_intensity"][f"compound_{failure_type}_{level}pct"][policy]
    if name == "utility_ratio":
        return 100 * values["mean_operational_utility"] / result["by_disruption_and_intensity"][f"compound_{failure_type}_{level}pct"]["teacher"]["mean_objective"]
    return values["service_rate"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--failure-type", choices=("random", "targeted"), default="random")
    args = parser.parse_args()
    results = [load_results(run) for run in args.runs]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    policies = (("student", "2-hop student", "#2a6fbb"), ("greedy", "Local greedy", "#ed9f40"), ("teacher", "Full-information teacher", "#4a9d5d"))
    for policy, label, color in policies:
        service = np.array([[metric(result, args.failure_type, level, policy, "service") for level in LEVELS] for result in results])
        axes[0].errorbar(LEVELS, service.mean(axis=0), yerr=service.std(axis=0), marker="o", capsize=3, linewidth=2.2, color=color, label=label)
        if policy == "teacher":
            utility = np.full((len(results), len(LEVELS)), 100.0)
        else:
            utility = np.array([[metric(result, args.failure_type, level, policy, "utility_ratio") for level in LEVELS] for result in results])
        axes[1].errorbar(LEVELS, utility.mean(axis=0), yerr=utility.std(axis=0), marker="o", capsize=3, linewidth=2.2, color=color, label=label)
    axes[0].set(title="Service retained under compound attacks", xlabel="Compound attack level (%)", ylabel="Passenger service rate", ylim=(0, 1.05))
    axes[1].set(title="Routing quality under compound attacks", xlabel="Compound attack level (%)", ylabel="Utility relative to teacher (%)", ylim=(0, 110))
    for axis in axes:
        axis.set_xticks(LEVELS)
        axis.grid(alpha=.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    attack_label = "random" if args.failure_type == "random" else "centrality-targeted"
    figure.suptitle(f"Unseen {attack_label} compound airport-and-route failures", y=1.03, fontsize=13)
    figure.text(.5, .01, "At level p, p% of airports and p% of routes are removed. No-rerouting serves 0% in every condition.", ha="center", fontsize=8, color="#4b5563")
    figure.tight_layout(rect=(0, .05, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
