"""Compute structural properties of a transportation graph.

Reports size and density, degree/strength distributions (with an approximate
power-law fit), connectivity and the largest connected components, clustering,
path lengths and diameter, assortativity, k-core depth, robustness indicators
(articulation points, bridges), and the most central nodes. Clustering and path
length are compared with an Erdos-Renyi random graph of the same size and density.

Accepts the same inputs as ``visualize_graph.py`` (gpickle, route CSV, edge
table, or raw BTS file). Writes a JSON summary, a per-node CSV, and a figure.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from visualize_graph import load_graph

SERIES = {"in": "#2a78d6", "out": "#eb6834", "total": "#1baf7a"}
INK, MUTED, GRID = "#1f2328", "#5f6368", "#e3e3e0"


def describe(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(values.mean()), "std": float(values.std()), "min": float(values.min()),
            "median": float(np.median(values)), "p90": float(np.percentile(values, 90)), "max": float(values.max())}


def power_law_fit(degrees: np.ndarray, min_tail: int = 20) -> dict[str, float] | None:
    """Discrete power-law MLE with k_min chosen by minimum KS distance (Clauset et al., 2009).

    Uses the continuous-approximation estimator, so the exponent is indicative only.
    """
    degrees = np.sort(degrees[degrees > 0])
    best = None
    for k_min in np.unique(degrees):
        tail = degrees[degrees >= k_min]
        if len(tail) < min_tail or k_min < 2:
            continue
        alpha = 1 + len(tail) / np.sum(np.log(tail / (k_min - 0.5)))
        empirical = np.arange(1, len(tail) + 1) / len(tail)
        fitted = 1 - (tail / k_min) ** (1 - alpha)
        ks = float(np.max(np.abs(empirical - fitted)))
        if best is None or ks < best["ks_distance"]:
            best = {"alpha": float(alpha), "k_min": int(k_min), "tail_nodes": int(len(tail)), "ks_distance": ks}
    return best


def path_lengths(graph: nx.Graph | nx.DiGraph) -> Counter:
    counts: Counter = Counter()
    for _, lengths in nx.all_pairs_shortest_path_length(graph):
        counts.update(length for length in lengths.values() if length > 0)
    return counts


def analyze(graph: nx.DiGraph, top: int) -> tuple[dict, pd.DataFrame, dict]:
    undirected = graph.to_undirected()
    n, m, m_undirected = graph.number_of_nodes(), graph.number_of_edges(), undirected.number_of_edges()
    in_degree = np.array([d for _, d in graph.in_degree()], dtype=float)
    out_degree = np.array([d for _, d in graph.out_degree()], dtype=float)
    total_degree = np.array([d for _, d in undirected.degree()], dtype=float)
    strength = np.array([d for _, d in graph.degree(weight="frequency")], dtype=float)

    weak = sorted(nx.weakly_connected_components(graph), key=len, reverse=True)
    strong = sorted(nx.strongly_connected_components(graph), key=len, reverse=True)
    lcc = undirected.subgraph(weak[0]).copy()
    lscc = graph.subgraph(strong[0]).copy()

    clustering = nx.clustering(undirected)
    average_clustering = float(np.mean(list(clustering.values())))
    lcc_paths = path_lengths(lcc)
    lscc_paths = path_lengths(lscc)
    lcc_pairs = sum(lcc_paths.values())
    average_path = sum(length * count for length, count in lcc_paths.items()) / lcc_pairs
    directed_average_path = sum(length * count for length, count in lscc_paths.items()) / sum(lscc_paths.values())

    # Erdos-Renyi baseline with the same node count and undirected density.
    p_random = 2 * m_undirected / (n * (n - 1))
    mean_degree = total_degree.mean()
    clustering_random = p_random
    path_random = np.log(n) / np.log(mean_degree)

    betweenness = nx.betweenness_centrality(graph)
    closeness = nx.closeness_centrality(graph)
    pagerank = nx.pagerank(graph, weight="frequency")
    core = nx.core_number(undirected)
    articulation = set(nx.articulation_points(lcc))
    weights = np.array([d.get("frequency", 1.0) for _, _, d in graph.edges(data=True)], dtype=float)

    nodes = pd.DataFrame({
        "node": list(graph.nodes),
        "in_degree": in_degree.astype(int), "out_degree": out_degree.astype(int), "degree": total_degree.astype(int),
        "strength": strength, "clustering": [clustering[v] for v in graph], "betweenness": [betweenness[v] for v in graph],
        "closeness": [closeness[v] for v in graph], "pagerank": [pagerank[v] for v in graph],
        "k_core": [core[v] for v in graph], "articulation_point": [v in articulation for v in graph],
    }).sort_values("strength", ascending=False)

    def leaders(column: str) -> list[dict[str, float]]:
        return [{"node": row.node, column: round(float(getattr(row, column)), 4)} for row in nodes.nlargest(top, column).itertuples()]

    summary = {
        "size": {"nodes": n, "directed_edges": m, "undirected_edges": m_undirected, "self_loops": nx.number_of_selfloops(graph),
                 "density_directed": nx.density(graph), "density_undirected": nx.density(undirected),
                 "reciprocity": nx.reciprocity(graph), "total_edge_weight": float(weights.sum())},
        "degree_distribution": {"in_degree": describe(in_degree), "out_degree": describe(out_degree),
                                "total_degree_undirected": describe(total_degree), "strength_weighted": describe(strength),
                                "edge_weight": describe(weights), "degree_heterogeneity_k2_over_k_sq": float((total_degree ** 2).mean() / mean_degree ** 2),
                                "power_law_fit_total_degree": power_law_fit(total_degree),
                                "top10_share_of_strength": float(np.sort(strength)[::-1][:10].sum() / strength.sum())},
        "connectivity": {"weakly_connected_components": len(weak), "strongly_connected_components": len(strong),
                         "lcc_nodes": len(weak[0]), "lcc_fraction": len(weak[0]) / n,
                         "largest_scc_nodes": len(strong[0]), "largest_scc_fraction": len(strong[0]) / n,
                         "is_strongly_connected": nx.is_strongly_connected(graph),
                         "node_connectivity_lcc": nx.node_connectivity(lcc), "edge_connectivity_lcc": nx.edge_connectivity(lcc),
                         "articulation_points_lcc": len(articulation), "bridges_lcc": sum(1 for _ in nx.bridges(lcc)),
                         "max_k_core": int(max(core.values())), "nodes_in_max_k_core": sum(1 for v in core.values() if v == max(core.values()))},
        "clustering": {"average_clustering": average_clustering, "transitivity_global": nx.transitivity(undirected),
                       "random_graph_expected": clustering_random, "ratio_to_random": average_clustering / clustering_random},
        "paths": {"diameter_lcc_undirected": max(lcc_paths), "radius_lcc_undirected": nx.radius(lcc),
                  "average_shortest_path_lcc_undirected": average_path,
                  "diameter_largest_scc_directed": max(lscc_paths), "average_shortest_path_largest_scc_directed": directed_average_path,
                  "global_efficiency": nx.global_efficiency(undirected), "random_graph_expected_path": float(path_random),
                  "small_world_sigma": float((average_clustering / clustering_random) / (average_path / path_random))},
        "mixing": {"degree_assortativity": nx.degree_assortativity_coefficient(undirected),
                   "out_in_assortativity": nx.degree_assortativity_coefficient(graph, x="out", y="in")},
        "top_nodes": {"strength": leaders("strength"), "degree": leaders("degree"), "betweenness": leaders("betweenness"),
                      "closeness": leaders("closeness"), "pagerank": leaders("pagerank")},
    }
    distributions = {"in": in_degree, "out": out_degree, "total": total_degree, "strength": strength, "weights": weights,
                     "lcc_paths": lcc_paths, "clustering": nodes[["degree", "clustering"]]}
    return summary, nodes, distributions


def ccdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(values[values > 0])
    unique, first = np.unique(values, return_index=True)
    return unique, 1 - first / len(values)


def style(axis: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_title(title, fontsize=11, color=INK, loc="left")
    axis.set_xlabel(xlabel, color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.tick_params(colors=MUTED, labelsize=8)
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color(GRID)


def plot(summary: dict, distributions: dict, output: Path, title: str) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    axis = axes[0, 0]
    # In- and out-degree coincide on near-fully reciprocal networks, so draw them only when they differ.
    symmetric = summary["size"]["reciprocity"] > 0.99
    for key in ("total",) if symmetric else ("in", "out", "total"):
        x, y = ccdf(distributions[key])
        label = "degree (in = out, reciprocal links)" if symmetric else f"{key} degree"
        axis.loglog(x, y, marker="o", markersize=3, linewidth=1.5, color=SERIES[key], label=label)
    fit = summary["degree_distribution"]["power_law_fit_total_degree"]
    if fit:
        x, y = ccdf(distributions["total"])
        tail = x >= fit["k_min"]
        anchor = y[tail][0]
        axis.loglog(x[tail], anchor * (x[tail] / fit["k_min"]) ** (1 - fit["alpha"]), linestyle="--", color=MUTED, linewidth=1,
                    label=f"power-law fit, α≈{fit['alpha']:.2f}")
    axis.legend(frameon=False, fontsize=8)
    style(axis, "Degree distribution (CCDF)", "Degree k", "P(K ≥ k)")

    axis = axes[0, 1]
    x, y = ccdf(distributions["strength"])
    axis.loglog(x, y, marker="o", markersize=3, linewidth=1.5, color=SERIES["in"])
    style(axis, "Node strength (CCDF)", "Total flights at node", "P(S ≥ s)")

    axis = axes[0, 2]
    weights = distributions["weights"]
    # Integer-aligned log bins avoid empty bins between small whole-number weights.
    bins = np.unique(np.round(np.logspace(0, np.log10(weights.max() + 1), 30))) - 0.5
    axis.hist(weights, bins=bins, color=SERIES["in"], edgecolor="white", linewidth=1)
    axis.set_xscale("log")
    style(axis, "Edge weight distribution", "Flights on link", "Links")

    axis = axes[1, 0]
    frame = distributions["clustering"]
    axis.scatter(frame["degree"], frame["clustering"], s=14, color=SERIES["in"], alpha=0.6, edgecolors="white", linewidths=0.4)
    binned = frame[frame.degree > 1].groupby(pd.cut(frame.degree[frame.degree > 1], np.logspace(0, np.log10(frame.degree.max() + 1), 12)), observed=True)
    means = binned.agg(degree=("degree", "mean"), clustering=("clustering", "mean"))
    axis.plot(means.degree, means.clustering, color=SERIES["out"], linewidth=2, label="binned mean")
    axis.axhline(summary["clustering"]["random_graph_expected"], color=MUTED, linestyle="--", linewidth=1, label="random graph")
    axis.set_xscale("log")
    axis.legend(frameon=False, fontsize=8)
    style(axis, "Clustering vs degree", "Degree k (log)", "Local clustering C(k)")

    axis = axes[1, 1]
    lengths = distributions["lcc_paths"]
    keys = sorted(lengths)
    total = sum(lengths.values())
    axis.bar(keys, [lengths[k] / total for k in keys], color=SERIES["in"], edgecolor="white", linewidth=2, width=0.8)
    axis.axvline(summary["paths"]["average_shortest_path_lcc_undirected"], color=SERIES["out"], linewidth=2,
                 label=f"mean = {summary['paths']['average_shortest_path_lcc_undirected']:.2f}")
    axis.legend(frameon=False, fontsize=8)
    style(axis, "Shortest-path length (LCC)", "Hops", "Fraction of node pairs")

    axis = axes[1, 2]
    leaders = summary["top_nodes"]["betweenness"][::-1]
    axis.barh([row["node"] for row in leaders], [row["betweenness"] for row in leaders], color=SERIES["in"], edgecolor="white", linewidth=2)
    style(axis, "Top nodes by betweenness", "Betweenness centrality", "")

    figure.suptitle(title, fontsize=14, color=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=180)
    plt.close(figure)


def report(summary: dict) -> str:
    size, degree, connectivity = summary["size"], summary["degree_distribution"], summary["connectivity"]
    clustering, paths, mixing = summary["clustering"], summary["paths"], summary["mixing"]
    fit = degree["power_law_fit_total_degree"]
    lines = [
        f"Nodes {size['nodes']}, directed edges {size['directed_edges']} ({size['undirected_edges']} undirected), "
        f"density {size['density_directed']:.4f}, reciprocity {size['reciprocity']:.3f}",
        f"Degree: mean {degree['total_degree_undirected']['mean']:.1f}, median {degree['total_degree_undirected']['median']:.0f}, "
        f"max {degree['total_degree_undirected']['max']:.0f}, <k^2>/<k>^2 {degree['degree_heterogeneity_k2_over_k_sq']:.2f}, "
        f"top-10 strength share {degree['top10_share_of_strength']:.1%}",
        f"Power-law fit (approx.): " + (f"alpha {fit['alpha']:.2f} for k >= {fit['k_min']} ({fit['tail_nodes']} nodes, KS {fit['ks_distance']:.3f})" if fit else "insufficient tail"),
        f"Components: {connectivity['weakly_connected_components']} weak, {connectivity['strongly_connected_components']} strong; "
        f"LCC {connectivity['lcc_nodes']} ({connectivity['lcc_fraction']:.1%}), largest SCC {connectivity['largest_scc_nodes']} ({connectivity['largest_scc_fraction']:.1%})",
        f"Robustness: node connectivity {connectivity['node_connectivity_lcc']}, edge connectivity {connectivity['edge_connectivity_lcc']}, "
        f"{connectivity['articulation_points_lcc']} articulation points, {connectivity['bridges_lcc']} bridges, max k-core {connectivity['max_k_core']} "
        f"({connectivity['nodes_in_max_k_core']} nodes)",
        f"Clustering: average {clustering['average_clustering']:.3f}, transitivity {clustering['transitivity_global']:.3f}, "
        f"random {clustering['random_graph_expected']:.3f} ({clustering['ratio_to_random']:.1f}x)",
        f"Paths: diameter {paths['diameter_lcc_undirected']} (directed {paths['diameter_largest_scc_directed']}), radius {paths['radius_lcc_undirected']}, "
        f"mean {paths['average_shortest_path_lcc_undirected']:.2f} (directed {paths['average_shortest_path_largest_scc_directed']:.2f}, random {paths['random_graph_expected_path']:.2f}), "
        f"efficiency {paths['global_efficiency']:.3f}, small-world sigma {paths['small_world_sigma']:.1f}",
        f"Assortativity: degree {mixing['degree_assortativity']:.3f}, out->in {mixing['out_in_assortativity']:.3f}",
    ]
    for measure in ("strength", "betweenness", "pagerank"):
        lines.append(f"Top {measure}: " + ", ".join(f"{row['node']} {row[measure]:.3g}" for row in summary["top_nodes"][measure]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/processed/airline_graph.gpickle")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--prefix", default="graph", help="File-name prefix for the outputs.")
    parser.add_argument("--title", default="Network structural properties")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    graph = load_graph(Path(args.input))
    summary, nodes, distributions = analyze(graph, args.top)
    output = Path(args.output_dir)
    (output / "tables").mkdir(parents=True, exist_ok=True)
    (output / "tables" / f"{args.prefix}_properties.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    nodes.to_csv(output / "tables" / f"{args.prefix}_node_metrics.csv", index=False)
    plot(summary, distributions, output / "figures" / f"{args.prefix}_properties.png", args.title)
    print(report(summary))
    print(f"\nWrote {output / 'tables' / f'{args.prefix}_properties.json'}, {args.prefix}_node_metrics.csv, and figures/{args.prefix}_properties.png")


if __name__ == "__main__":
    main()
