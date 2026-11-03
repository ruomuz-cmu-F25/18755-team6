"""Measure centrality-sensitive connectivity loss under compound airport-and-route attacks."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from transnet.graph_builder import build_graph
from transnet.metrics import evaluate_graph, sample_od_pairs


def compound_attack(graph: nx.DiGraph, level: float, seed: int, failure_type: str) -> nx.DiGraph:
    """Remove airport and route fractions using random or centrality-targeted selection."""
    rng = np.random.default_rng(seed)
    disrupted = graph.copy()
    airport_count = max(1, round(graph.number_of_nodes() * level))
    if failure_type == "random":
        failed_airports = rng.choice(list(graph.nodes), size=airport_count, replace=False)
    elif failure_type == "targeted":
        centrality = nx.betweenness_centrality(graph, normalized=True)
        failed_airports = sorted(centrality, key=centrality.get, reverse=True)[:airport_count]
    else:
        raise ValueError("failure_type must be 'random' or 'targeted'.")
    disrupted.remove_nodes_from(failed_airports)
    route_count = max(1, round(graph.number_of_edges() * level))
    remaining_routes = list(disrupted.edges)
    if failure_type == "random":
        indices = rng.choice(len(remaining_routes), size=min(route_count, len(remaining_routes)), replace=False)
        failed_routes = [remaining_routes[int(index)] for index in indices]
    else:
        centrality = nx.edge_betweenness_centrality(disrupted, normalized=True)
        failed_routes = sorted(centrality, key=centrality.get, reverse=True)[:route_count]
    disrupted.remove_edges_from(failed_routes)
    return disrupted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", default="data/processed/routes.csv", type=Path)
    parser.add_argument("--output-dir", default="outputs", type=Path)
    parser.add_argument("--replicates", default=30, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    graph = build_graph(pd.read_csv(args.routes))
    baseline_frequency = sum(data["frequency"] for _, _, data in graph.edges(data=True))
    od_pairs = sample_od_pairs(graph, sample_size=500, seed=args.seed)
    rows: list[dict[str, float]] = []
    for failure_type in ("random", "targeted"):
        for level in (0.01, 0.05, 0.10):
            for replicate in range(args.replicates):
                disrupted = compound_attack(graph, level, args.seed + replicate + round(level * 10_000), failure_type)
                rows.append({"failure_type": failure_type, "attack_level": level, "replicate": replicate, **evaluate_graph(disrupted, baseline_frequency, od_pairs)})
    output = args.output_dir
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(tables / "compound_attack_resilience.csv", index=False)
    summary = results.groupby(["failure_type", "attack_level"], as_index=False).agg(
        component_mean=("largest_weak_component_fraction", "mean"),
        component_std=("largest_weak_component_fraction", "std"),
        reachability_mean=("reachability_fraction", "mean"),
        reachability_std=("reachability_fraction", "std"),
        frequency_loss_mean=("frequency_fraction", lambda values: 1 - values.mean()),
    )
    summary.to_csv(tables / "compound_attack_resilience_summary.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharex=True)
    specifications = (
        (axes[0], "component_mean", "component_std", "Largest weak component fraction", "Network connectivity"),
        (axes[1], "reachability_mean", "reachability_std", "Reachable OD fraction", "Origin-destination reachability"),
    )
    styles = {"random": ("Random compound attack", "#2a6fbb"), "targeted": ("Centrality-targeted compound attack", "#c63d2f")}
    for axis, mean_name, std_name, ylabel, title in specifications:
        for failure_type, (label, color) in styles.items():
            subset = summary[summary.failure_type.eq(failure_type)]
            levels = subset.attack_level * 100
            axis.plot(levels, subset[mean_name], marker="o", linewidth=2.5, color=color, label=label)
            if failure_type == "random":
                ci = 1.96 * subset[std_name] / np.sqrt(args.replicates)
                axis.fill_between(levels, (subset[mean_name] - ci).clip(lower=0), (subset[mean_name] + ci).clip(upper=1), color=color, alpha=.18)
        axis.set(xlabel="Compound attack level (%)", ylabel=ylabel, ylim=(0, 1.05), title=title)
        axis.set_xticks((1, 5, 10))
        axis.grid(alpha=.25)
    axes[1].legend(frameon=False, fontsize=8)
    figure.suptitle("Structural resilience under random and centrality-targeted compound attacks", y=1.03, fontsize=13)
    figure.text(.5, .01, "At level p, p% of airports and p% of routes are removed. Targeted failures rank airports and remaining routes by betweenness centrality.", ha="center", fontsize=8, color="#4b5563")
    figure.tight_layout(rect=(0, .05, 1, 1))
    figure.savefig(figures / "compound_attack_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
