"""Milestone teacher-student prototype on the airline graph.

A global shortest-path teacher gives demonstrations; a tabular Q student routes
using only its current airport's outgoing routes. Superseded by
robust_learning.py for the final transfer study.
"""
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .disruptions import random_node_removal, targeted_node_removal
from .metrics import airport_importance, sample_od_pairs


def route_cost(_: str, __: str, attributes: dict[str, float]) -> float:
    """Composite edge cost used by the milestone teacher (networkx weight callback).

    cost = distance/1000 + max(arrival delay, 0)/60 + 1/frequency, so long, late and
    infrequent routes are penalized. The two unused arguments are the edge endpoints.
    """
    return (float(attributes.get("mean_distance", 0.0)) / 1000
            + max(float(attributes.get("mean_arrival_delay", 0.0)), 0.0) / 60
            + 1 / max(float(attributes.get("frequency", 1.0)), 1.0))


def teacher_path(graph: nx.DiGraph, source: str, destination: str) -> list[str] | None:
    """Full-information teacher: minimum composite-cost path on the disrupted graph.

    Returns the node list from ``source`` to ``destination``, or None if no path exists.
    """
    try:
        return nx.shortest_path(graph, source, destination, weight=route_cost)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


class LocalQStudent:
    """Tabular Q learner that selects only among locally visible outgoing routes."""

    def __init__(self, alpha: float = 0.2, discount: float = 0.9, seed: int = 42) -> None:
        self.alpha = alpha
        self.discount = discount
        self.rng = np.random.default_rng(seed)
        self.values: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        self.demonstrations: defaultdict[tuple[str, str, str], float] = defaultdict(float)

    def choose_action(self, graph: nx.DiGraph, current: str, destination: str, epsilon: float) -> str | None:
        """Epsilon-greedy choice among the current airport's surviving outgoing routes.

        Score = Q value + 2 x teacher demonstration count for (current, destination,
        next hop); ties break uniformly at random. Returns None at a dead end.
        """
        actions = list(graph.successors(current)) if current in graph else []
        if not actions:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice(actions))
        values = np.array([
            self.values[(current, destination, action)] + 2.0 * self.demonstrations[(current, destination, action)]
            for action in actions
        ])
        return actions[int(self.rng.choice(np.flatnonzero(values == values.max())))]

    def imitate(self, graph: nx.DiGraph, od_pairs: list[tuple[str, str]]) -> None:
        """Count teacher next hops on each OD pair's teacher path (the demonstration table)."""
        for source, destination in od_pairs:
            path = teacher_path(graph, source, destination)
            if path is not None:
                for current, next_hop in zip(path, path[1:]):
                    self.demonstrations[(current, destination, next_hop)] += 1.0

    def train(self, graph: nx.DiGraph, od_pairs: list[tuple[str, str]], episodes: int = 4_000) -> None:
        """Tabular Q-learning: reward = -edge cost, +10 on arrival, at most 12 hops.

        Exploration decays linearly from 0.25 to 0.05 over ``episodes``.
        """
        for episode in range(episodes):
            source, destination = od_pairs[episode % len(od_pairs)]
            current = source
            epsilon = max(0.05, 0.25 * (1 - episode / episodes))
            for _ in range(12):
                action = self.choose_action(graph, current, destination, epsilon)
                if action is None:
                    break
                reward = -route_cost(current, action, graph[current][action]) + (10.0 if action == destination else 0.0)
                future = max((self.values[(action, destination, candidate)] for candidate in graph.successors(action)), default=0.0)
                key = (current, destination, action)
                self.values[key] += self.alpha * (reward + self.discount * future - self.values[key])
                current = action
                if current == destination:
                    break

    def route(self, graph: nx.DiGraph, source: str, destination: str, max_hops: int = 12) -> list[str] | None:
        """Greedy rollout (epsilon 0); returns the path, or None on dead end, loop or 12-hop limit."""
        path, current, visited = [source], source, {source}
        for _ in range(max_hops):
            action = self.choose_action(graph, current, destination, epsilon=0.0)
            if action is None or action in visited:
                return None
            path.append(action)
            if action == destination:
                return path
            visited.add(action)
            current = action
        return None


def path_cost(graph: nx.DiGraph, path: list[str]) -> float:
    """Sum of ``route_cost`` over consecutive nodes of ``path``."""
    return sum(route_cost(source, target, graph[source][target]) for source, target in zip(path, path[1:]))


def evaluate_policies(graph: nx.DiGraph, od_pairs: list[tuple[str, str]], student: LocalQStudent) -> list[dict[str, float | str]]:
    """Compare teacher and student on one disrupted graph.

    served_fraction uses OD pairs whose endpoints survived as denominator. Mean
    cost is also reported on jointly served pairs so the two policies are compared
    on the same trips.
    """
    paths_by_policy: dict[str, dict[tuple[str, str], list[str]]] = {}
    eligible_by_policy: dict[str, int] = {}
    for name, planner in (("global_teacher", teacher_path), ("local_student", student.route)):
        served_paths: dict[tuple[str, str], list[str]] = {}
        eligible = 0
        for source, destination in od_pairs:
            if source not in graph or destination not in graph:
                continue
            eligible += 1
            path = planner(graph, source, destination)
            if path is not None:
                served_paths[(source, destination)] = path
        paths_by_policy[name] = served_paths
        eligible_by_policy[name] = eligible

    jointly_served = set(paths_by_policy["global_teacher"]) & set(paths_by_policy["local_student"])
    rows = []
    for name, served_paths in paths_by_policy.items():
        costs = [path_cost(graph, path) for path in served_paths.values()]
        shared_costs = [path_cost(graph, served_paths[pair]) for pair in jointly_served]
        eligible = eligible_by_policy[name]
        rows.append({"policy": name, "eligible_od_pairs": eligible, "served_fraction": len(served_paths) / eligible if eligible else 0.0,
                     "mean_route_cost": float(np.mean(costs)) if costs else float("nan"),
                     "jointly_served_od_pairs": len(jointly_served),
                     "mean_route_cost_jointly_served": float(np.mean(shared_costs)) if shared_costs else float("nan")})
    return rows


def run_teacher_student_experiment(graph: nx.DiGraph, output_dir: str | Path = "outputs", seed: int = 42, random_replicates: int = 5) -> pd.DataFrame:
    """Distill global shortest-path demonstrations into a local Q-learning policy."""
    output = Path(output_dir)
    od_pairs = sample_od_pairs(graph, sample_size=800, seed=seed)
    student = LocalQStudent(seed=seed)
    student.imitate(graph, od_pairs)
    student.train(graph, od_pairs)
    rows: list[dict[str, float | str | int]] = []
    ranking = [row["airport"] for row in airport_importance(graph)]
    for intensity in (0.01, 0.05, 0.10, 0.15):
        for replicate in range(random_replicates):
            scenario_seed = seed + 1_000 + round(intensity * 10_000) + replicate
            disrupted, _ = random_node_removal(graph, intensity=intensity, seed=scenario_seed)
            for row in evaluate_policies(disrupted, od_pairs, student):
                rows.append({"scenario_seed": scenario_seed, "replicate": replicate, "disruption": "random_node_failure", "intensity": intensity, **row})
        disrupted, _ = targeted_node_removal(graph, intensity=intensity, ranking=ranking)
        for row in evaluate_policies(disrupted, od_pairs, student):
            rows.append({"scenario_seed": -1, "replicate": 0, "disruption": "targeted_betweenness_failure", "intensity": intensity, **row})
    results = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "teacher_student_summary.csv", index=False)
    summary = results.groupby(["disruption", "policy", "intensity"], as_index=False).agg(
        served_fraction_mean=("served_fraction", "mean"),
        served_fraction_std=("served_fraction", "std"),
        jointly_served_cost_mean=("mean_route_cost_jointly_served", "mean"),
        runs=("replicate", "count"),
    )
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "teacher_student_aggregated.csv", index=False)
    _write_teacher_student_findings(tables / "teacher_student_findings.md", summary)
    _save_teacher_student_plot(results, output / "figures" / "teacher_student_comparison.png")
    return results


def _save_teacher_student_plot(results: pd.DataFrame, output_path: Path) -> None:
    summary = results.groupby(["disruption", "policy", "intensity"], as_index=False).agg(
        served_fraction=("served_fraction", "mean"),
        mean_route_cost_jointly_served=("mean_route_cost_jointly_served", "mean"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    figure.suptitle("Teacher-student routing under airport disruptions", fontsize=14)
    colors = {"global_teacher": "#1f77b4", "local_student": "#ff7f0e"}
    styles = {"random_node_failure": "-", "targeted_betweenness_failure": "--"}
    short_names = {
        ("global_teacher", "random_node_failure"): "Teacher / random",
        ("local_student", "random_node_failure"): "Student / random",
        ("global_teacher", "targeted_betweenness_failure"): "Teacher / targeted",
        ("local_student", "targeted_betweenness_failure"): "Student / targeted",
    }
    for (disruption, policy), group in summary.groupby(["disruption", "policy"]):
        group = group.sort_values("intensity")
        label = short_names[(policy, disruption)]
        axes[0].plot(group["intensity"] * 100, group["served_fraction"], marker="o", color=colors[policy], linestyle=styles[disruption], label=label)
        axes[1].plot(group["intensity"] * 100, group["mean_route_cost_jointly_served"], marker="o", color=colors[policy], linestyle=styles[disruption], label=label)
    axes[0].set(title="Service under airport disruptions", xlabel="Airports removed (%)", ylabel="Mean served OD fraction", ylim=(0, 1.05))
    axes[1].set(title="Cost on jointly served OD pairs", xlabel="Airports removed (%)", ylabel="Mean composite cost")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _write_teacher_student_findings(output_path: Path, summary: pd.DataFrame) -> None:
    random = summary[summary["disruption"] == "random_node_failure"].set_index(["policy", "intensity"])
    targeted = summary[summary["disruption"] == "targeted_betweenness_failure"].set_index(["policy", "intensity"])
    intensity = 0.15
    random_gap = random.loc[("global_teacher", intensity), "served_fraction_mean"] - random.loc[("local_student", intensity), "served_fraction_mean"]
    targeted_gap = targeted.loc[("global_teacher", intensity), "served_fraction_mean"] - targeted.loc[("local_student", intensity), "served_fraction_mean"]
    random_retention = random.loc[("local_student", intensity), "served_fraction_mean"] / random.loc[("global_teacher", intensity), "served_fraction_mean"]
    targeted_retention = targeted.loc[("local_student", intensity), "served_fraction_mean"] / targeted.loc[("global_teacher", intensity), "served_fraction_mean"]
    text = (
        "# Teacher-student preliminary findings\n\n"
        f"- **Random 15% failure:** The global teacher serves {random.loc[('global_teacher', intensity), 'served_fraction_mean']:.3f} of eligible OD pairs versus {random.loc[('local_student', intensity), 'served_fraction_mean']:.3f} for the local Q student (gap {random_gap:.3f}).\n"
        f"- **Targeted 15% failure:** The teacher serves {targeted.loc[('global_teacher', intensity), 'served_fraction_mean']:.3f} versus {targeted.loc[('local_student', intensity), 'served_fraction_mean']:.3f} for the student (gap {targeted_gap:.3f}).\n"
        f"- **Interpretation:** The absolute gap shrinks under severe targeted failure because both policies lose service, but the student retains only {targeted_retention:.1%} of teacher service versus {random_retention:.1%} under random failure. This suggests global disruption information is especially valuable when hub failures change feasible routes. This is a preliminary tabular-Q result, not a cross-network generalization claim.\n"
    )
    output_path.write_text(text, encoding="utf-8")


def main() -> None:
    """CLI: load a pickled airline graph and write teacher-student tables and a figure."""
    parser = argparse.ArgumentParser(description="Run the teacher-student local-Q routing prototype.")
    parser.add_argument("--graph", default="data/processed/airline_graph.gpickle")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    with Path(arguments.graph).open("rb") as graph_file:
        graph = pickle.load(graph_file)
    results = run_teacher_student_experiment(graph, arguments.output_dir, arguments.seed)
    print(f"Completed {len(results)} teacher-student evaluation rows.")


if __name__ == "__main__":
    main()
