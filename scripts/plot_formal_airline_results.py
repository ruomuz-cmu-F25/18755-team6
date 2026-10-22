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
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot([row["episode"] for row in history], [row["mean_reward"] for row in history], marker="o")
    axis.set(xlabel="Training episode", ylabel="Validation mean reward", title="Formal airline training curve")
    axis.grid(alpha=.25); figure.tight_layout(); figure.savefig(figures / "training_curve.png", dpi=180); plt.close(figure)
    policies = [name for name in ("student", "greedy", "no_rerouting") if name in results]
    values = [results[name]["mean_reward"] for name in policies]
    figure, axis = plt.subplots(figsize=(6, 4)); axis.bar(policies, values, color=["#2a6fbb", "#ed9f40", "#9b9b9b"][:len(policies)])
    axis.set(ylabel="Mean reward", title="Same-scenario airline policy comparison"); figure.tight_layout(); figure.savefig(figures / "policy_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
