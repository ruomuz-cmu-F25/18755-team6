"""Compare validation learning curves for RL-only and teacher-guided students."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_history(run: Path) -> list[dict[str, float]]:
    return json.loads((run / "validation_history.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-only", required=True, type=Path)
    parser.add_argument("--guided", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rl_only = load_history(args.rl_only)
    guided = load_history(args.guided)
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    for label, history, color in (
        ("RL-only student", rl_only, "#d95f02"),
        ("Teacher-guided student", guided, "#1b6ca8"),
    ):
        axis.plot(
            [row["episode"] for row in history],
            [row["mean_operational_utility"] for row in history],
            marker="o",
            linewidth=2.2,
            label=label,
            color=color,
        )

    axis.axvline(500, color="#777777", linewidth=1, linestyle="--", alpha=0.7)
    axis.annotate("Early validation", xy=(500, -541.5), xytext=(850, 400),
                  arrowprops={"arrowstyle": "->", "color": "#555555"}, fontsize=10)
    axis.set(
        title="Validation learning dynamics: RL-only vs. teacher-guided",
        xlabel="Training episode",
        ylabel="Mean routing utility",
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
