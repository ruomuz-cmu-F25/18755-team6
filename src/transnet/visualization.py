"""Matplotlib figures for the milestone airline analysis (network, disruption, recovery)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def save_network_plot(graph: nx.DiGraph, output_path: str | Path, top_nodes: int = 45, top_edges: int = 120) -> None:
    """Draw a readable high-traffic backbone rather than the full dense route graph."""
    component = max(nx.weakly_connected_components(graph), key=len) if graph else set()
    subgraph = graph.subgraph(component).copy()
    if subgraph.number_of_nodes() > top_nodes:
        ranked = sorted(subgraph.nodes, key=lambda node: subgraph.degree(node, weight="frequency"), reverse=True)[:top_nodes]
        subgraph = subgraph.subgraph(ranked).copy()
    ranked_edges = sorted(subgraph.edges(data=True), key=lambda edge: edge[2].get("frequency", 0), reverse=True)[:top_edges]
    backbone = nx.DiGraph()
    backbone.add_edges_from(ranked_edges)
    figure, axis = plt.subplots(figsize=(12, 9))
    positions = nx.spring_layout(backbone.to_undirected(), seed=42, weight="frequency")
    traffic = np.array([backbone.degree(node, weight="frequency") for node in backbone], dtype=float)
    node_sizes = 100 + 650 * np.log1p(traffic) / np.log1p(max(traffic.max(), 1))
    edge_frequency = np.array([attributes.get("frequency", 0) for _, _, attributes in backbone.edges(data=True)], dtype=float)
    edge_widths = 0.3 + 2.2 * np.log1p(edge_frequency) / np.log1p(max(edge_frequency.max(), 1))
    nx.draw_networkx_edges(backbone, positions, ax=axis, edge_color="#8aa3b8", alpha=0.38, width=edge_widths,
                           arrows=True, arrowsize=9, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_nodes(backbone, positions, ax=axis, node_size=node_sizes, node_color="#2a78c7",
                           edgecolors="white", linewidths=0.6, alpha=0.95)
    labels = {node: node for node in backbone}
    nx.draw_networkx_labels(backbone, positions, labels=labels, ax=axis, font_size=7, font_weight="bold")
    figure.suptitle(f"U.S. airline backbone: top {backbone.number_of_nodes()} airports and {backbone.number_of_edges()} busiest routes", fontsize=16)
    axis.text(0.01, 0.01, "Node size: total observed flights  |  Edge width: route flight count\nLabels: all airports in this backbone view",
              transform=axis.transAxes, fontsize=9, color="#34495e", va="bottom")
    axis.axis("off")
    _save(figure, output_path)


def save_disruption_plot(results: pd.DataFrame, output_path: str | Path) -> None:
    """Plot LWCC and OD reachability vs. removed airports (mean with 95% normal CI)."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    subset = results[results["phase"] == "disruption"]
    metrics = (
        ("largest_weak_component_fraction", "Largest weak component fraction", "Connected component retention"),
        ("reachability_fraction", "Reachable OD fraction", "Directed OD reachability"),
    )
    for axis, (metric, ylabel, title) in zip(axes, metrics):
        summary = _mean_and_ci(subset, ["scenario", "intensity"], metric)
        for scenario, group in summary.groupby("scenario"):
            group = group.sort_values("intensity")
            x_values = group["intensity"] * 100
            label = "Random airport failure" if scenario == "random_failure" else "Targeted central-airport failure"
            axis.plot(x_values, group["mean"], marker="o", linewidth=2, label=label)
            axis.fill_between(x_values, (group["mean"] - group["ci95"]).clip(lower=0),
                              (group["mean"] + group["ci95"]).clip(upper=1), alpha=0.16)
        axis.set(xlabel="Airports removed (%)", ylabel=ylabel, ylim=(0, 1.05), title=title)
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("Structural resilience under airport failures", fontsize=14)
    _save(figure, output_path)


def save_recovery_plot(results: pd.DataFrame, output_path: str | Path) -> None:
    """Plot reachability after repairing 50% of removed airports, per repair strategy."""
    figure, axis = plt.subplots(figsize=(8, 5))
    subset = results[results["phase"] == "recovery"]
    summary = _mean_and_ci(subset, ["strategy", "intensity"], "reachability_fraction")
    for strategy, group in summary.groupby("strategy"):
        group = group.sort_values("intensity")
        x_values = group["intensity"] * 100
        axis.plot(x_values, group["mean"], marker="o", label=strategy.replace("_", " ").title())
        axis.fill_between(x_values, (group["mean"] - group["ci95"]).clip(lower=0), (group["mean"] + group["ci95"]).clip(upper=1), alpha=0.16)
    axis.set(xlabel="Airports initially removed (%)", ylabel="Reachability after repair", ylim=(0, 1.05), title="50% airport-repair comparison")
    axis.legend()
    axis.grid(alpha=0.25)
    _save(figure, output_path)


def save_bottleneck_plot(importance: pd.DataFrame, output_path: str | Path, top_count: int = 10) -> None:
    """Horizontal bar chart of the top airports by betweenness centrality."""
    top = importance.nlargest(top_count, "betweenness").sort_values("betweenness")
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.barh(top["airport"], top["betweenness"], color="#2a78c7")
    axis.set(title="Top airport bottlenecks by betweenness", xlabel="Normalized betweenness centrality", ylabel="Airport")
    axis.grid(axis="x", alpha=0.2)
    _save(figure, output_path)


def _mean_and_ci(frame: pd.DataFrame, group_columns: list[str], metric: str) -> pd.DataFrame:
    summary = frame.groupby(group_columns, as_index=False)[metric].agg(["mean", "std", "count"]).reset_index()
    summary["ci95"] = 1.96 * summary["std"].fillna(0) / np.sqrt(summary["count"])
    return summary


def _save(figure: plt.Figure, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=180)
    plt.close(figure)
