"""Create presentation-ready plots from a formal airline run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run); figures = run / "figures"; figures.mkdir(exist_ok=True)
    history = json.loads((run / "validation_history.json").read_text())
    results = json.loads((run / "test_results.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    episodes = [row["episode"] for row in history]
    axes[0].plot(episodes, [row["mean_operational_utility"] for row in history], marker="o")
    axes[0].set(xlabel="Training episode", ylabel="Validation routing utility", title="Learning curve")
    axes[1].plot(episodes, [row["service_rate"] for row in history], marker="o")
    axes[1].set(xlabel="Training episode", ylabel="Validation service rate", title="Service coverage")
    for axis in axes:
        axis.grid(alpha=.25)
    figure.tight_layout(); figure.savefig(figures / "training_curve.png", dpi=180); plt.close(figure)
    policies = [name for name in ("student", "greedy", "no_rerouting", "teacher") if name in results]
    labels = ["GNN-RL student", "Local greedy", "No rerouting", "MILP teacher"]
    service = [results[name]["service_rate"] for name in policies]
    utility = [results[name].get("mean_operational_utility", results[name].get("mean_objective")) for name in policies]
    colors = ["#2a6fbb", "#ed9f40", "#9b9b9b", "#4a9d5d"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, service, color=colors[:len(policies)])
    axes[0].set(ylabel="Passenger service rate", ylim=(0, 1), title="Held-out service coverage")
    axes[1].bar(labels, utility, color=colors[:len(policies)])
    axes[1].set(ylabel="Mean operational utility", title="Held-out routing utility")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
    figure.tight_layout(); figure.savefig(figures / "policy_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
