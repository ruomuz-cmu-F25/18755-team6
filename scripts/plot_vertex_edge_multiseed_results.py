"""Summarize multi-seed held-out vertex/edge disruption experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


CONDITIONS = ("edge_random", "edge_targeted", "vertex_random", "vertex_targeted")
LABELS = ("Random\nroute", "Targeted\nroute", "Random\nairport", "Targeted\nairport")


def load_results(run: Path) -> dict:
    return json.loads((run / "test_results.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = [load_results(run) for run in args.runs]

    student_service = np.array([
        [result["by_disruption"][condition]["student"]["service_rate"] for condition in CONDITIONS]
        for result in results
    ])
    teacher_service = np.array([
        results[0]["by_disruption"][condition]["teacher"]["service_rate"] for condition in CONDITIONS
    ])
    student_utility = np.array([
        [result["by_disruption"][condition]["student"]["mean_operational_utility"] for condition in CONDITIONS]
        for result in results
    ])
    teacher_utility = np.array([
        results[0]["by_disruption"][condition]["teacher"]["mean_objective"] for condition in CONDITIONS
    ])
    utility_ratio = 100 * student_utility / teacher_utility

    positions = np.arange(len(CONDITIONS))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].bar(positions - 0.18, student_service.mean(axis=0), width=0.36,
                yerr=student_service.std(axis=0), capsize=3, color="#2a6fbb", label="2-hop student")
    axes[0].bar(positions + 0.18, teacher_service, width=0.36,
                color="#4a9d5d", label="Full-information teacher")
    axes[0].set(
        xticks=positions,
        xticklabels=LABELS,
        ylim=(0, 1.05),
        ylabel="Passenger service rate",
        title="Recovery on held-out disruptions",
    )
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].text(0.5, 0.04, "No rerouting: 0% in every condition", transform=axes[0].transAxes,
                 ha="center", fontsize=8.5, color="#555555")

    means, deviations = utility_ratio.mean(axis=0), utility_ratio.std(axis=0)
    for position, mean, deviation, condition in zip(positions, means, deviations, CONDITIONS):
        color = "#c63d2f" if condition == "vertex_targeted" else "#98a2ad"
        axes[1].plot([mean, 100], [position, position], color=color, linewidth=3, zorder=1)
        axes[1].errorbar(mean, position, xerr=deviation, color="#2a6fbb", capsize=3, fmt="none", zorder=2)
        axes[1].scatter(mean, position, color="#2a6fbb", s=80, zorder=3)
        axes[1].scatter(100, position, color="#4a9d5d", s=80, zorder=3)
        axes[1].text(mean - 2 if mean > 15 else mean + 3, position - .16, f"{mean:.1f}%",
                     ha="right" if mean > 15 else "left", va="center", fontsize=9, fontweight="bold")
    axes[1].set(
        yticks=positions,
        yticklabels=LABELS,
        xlim=(0, 108),
        xlabel="Routing utility relative to teacher (%)",
        title="Local-to-global utility gap",
    )
    axes[1].invert_yaxis()
    axes[1].legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2a6fbb", markersize=8, label="2-hop student"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#4a9d5d", markersize=8, label="Full-information teacher"),
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    axes[1].grid(axis="x", alpha=0.22)
    figure.suptitle("Held-out vertex-and-edge disruption test (3 independent training seeds)", y=1.03, fontsize=13)
    figure.text(
        .5,
        .01,
        "Markers/bars: mean across seeds 42, 43, and 44; black error bars: +/- 1 standard deviation. "
        "All policies use the same 20 held-out scenarios.",
        ha="center",
        fontsize=7.8,
        color="#4b5563",
    )
    figure.tight_layout(rect=(0, .045, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
