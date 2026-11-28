"""Visualize a transportation graph, drawing a readable subgraph when it is large.

Accepted inputs:
- a pickled NetworkX graph (``data/processed/airline_graph.gpickle``);
- a route table with ``ORIGIN``/``DEST`` columns (``data/processed/routes.csv``);
- a domain edge table with ``origin``/``destination`` columns (e.g. TfL tube edges);
- a raw BTS on-time CSV or ZIP, which is aggregated into routes first.

Subgraph selection when the graph exceeds ``--max-nodes``:
- ``top``: the busiest nodes by weighted degree in the largest component;
- ``ego``: the neighbourhood of ``--center`` within ``--radius`` hops.
``--mode full`` always draws every node and link. ``--edge A B`` highlights one
link and prints its attributes as a worked example.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import networkx as nx
import numpy as np
import pandas as pd

from transnet.data_pipeline import load_and_aggregate_routes
from transnet.graph_builder import build_graph

WEIGHT_COLUMNS = ("capacity", "flights", "volume", "load")


def load_graph(path: Path) -> nx.DiGraph:
    if path.suffix.lower() in {".gpickle", ".pickle", ".pkl"}:
        with path.open("rb") as handle:
            return pickle.load(handle)
    if path.suffix.lower() == ".zip":
        return build_graph(load_and_aggregate_routes(path))
    header = pd.read_csv(path, nrows=0).columns
    if {"ORIGIN", "DEST", "flights"} <= set(header):
        return build_graph(pd.read_csv(path))
    if {"ORIGIN", "DEST"} <= set(header):
        return build_graph(load_and_aggregate_routes(path))
    if {"origin", "destination"} <= set(header):
        return edge_table_graph(pd.read_csv(path))
    raise ValueError(f"Cannot infer the graph format of {path}; expected ORIGIN/DEST or origin/destination columns.")


def edge_table_graph(edges: pd.DataFrame) -> nx.DiGraph:
    """Collapse parallel edges (e.g. several Tube lines) into one weighted link."""
    weight = next((column for column in WEIGHT_COLUMNS if column in edges), None)
    edges = edges.assign(capacity=edges[weight].astype(float) if weight else 1.0)
    graph = nx.DiGraph()
    for row in edges.groupby(["origin", "destination"], as_index=False)["capacity"].sum().itertuples(index=False):
        graph.add_edge(str(row.origin), str(row.destination), capacity=float(row.capacity))
    for column, node_column in (("origin_name", "origin"), ("destination_name", "destination")):
        if column in edges:
            nx.set_node_attributes(graph, dict(zip(edges[node_column].astype(str), edges[column])), "label")
    return graph


def select_subgraph(graph: nx.DiGraph, max_nodes: int, max_edges: int, mode: str, center: str | None, radius: int) -> nx.DiGraph:
    if mode == "ego":
        if center not in graph:
            raise ValueError(f"Center node {center!r} is not in the graph.")
        nodes = nx.ego_graph(graph, center, radius=radius, undirected=True).nodes
        ranked = sorted(nodes, key=lambda node: (node != center, -graph.degree(node, weight="capacity")))
        subgraph = graph.subgraph(ranked[:max_nodes]).copy()
    else:
        component = max(nx.weakly_connected_components(graph), key=len) if graph else set()
        subgraph = graph.subgraph(component)
        ranked = sorted(subgraph.nodes, key=lambda node: subgraph.degree(node, weight="capacity"), reverse=True)
        subgraph = subgraph.subgraph(ranked[:max_nodes]).copy()
    if mode != "ego":
        center = None
    if subgraph.number_of_edges() > max_edges:
        # In ego mode, links touching the center are kept before the busiest remaining links.
        kept = sorted(subgraph.edges(data=True), key=lambda edge: (center not in edge[:2], -edge[2].get("capacity", 1.0)))[:max_edges]
        trimmed = nx.DiGraph()
        trimmed.add_nodes_from(subgraph.nodes(data=True))
        trimmed.add_edges_from(kept)
        subgraph = trimmed
    subgraph.remove_nodes_from([node for node in list(subgraph) if subgraph.degree(node) == 0])
    return subgraph


def describe_edge(graph: nx.DiGraph, origin: str, destination: str) -> str:
    if not graph.has_edge(origin, destination):
        raise ValueError(f"The graph has no link {origin} -> {destination}.")
    attributes = graph.edges[origin, destination]
    lines = [f"Example link: {origin} -> {destination}"]
    lines += [f"  {key}: {value:,.1f}" if isinstance(value, float) else f"  {key}: {value}" for key, value in attributes.items()]
    return "\n".join(lines)


def draw(graph: nx.DiGraph, full: nx.DiGraph, output: Path, title: str, label_count: int, center: str | None = None,
         example: tuple[str, str] | None = None) -> None:
    figure, axis = plt.subplots(figsize=(12, 9))
    # Dense views (e.g. the full airline graph) use thin straight links and an unweighted
    # layout so hubs do not collapse into a single point.
    dense = graph.number_of_edges() > 1000
    positions = nx.spring_layout(graph.to_undirected(), seed=42, weight=None if dense else "capacity",
                                 k=(3.0 if dense else 1.5) / np.sqrt(max(len(graph), 1)), iterations=100)
    traffic = np.array([graph.degree(node, weight="capacity") for node in graph], dtype=float)
    scale = np.log1p(traffic) / np.log1p(max(traffic.max(), 1))
    capacity = np.array([data.get("capacity", 1.0) for _, _, data in graph.edges(data=True)], dtype=float)
    widths = (0.1 if dense else 0.3) + (0.9 if dense else 2.2) * np.log1p(capacity) / np.log1p(max(capacity.max(), 1))
    if dense:
        nx.draw_networkx_edges(graph, positions, ax=axis, edge_color="#8aa3b8", alpha=0.12, width=widths, arrows=False)
    else:
        nx.draw_networkx_edges(graph, positions, ax=axis, edge_color="#8aa3b8", alpha=0.35, width=widths,
                               arrows=True, arrowsize=8, connectionstyle="arc3,rad=0.08")
    # Dense views size nodes by sqrt of traffic so the many small airports stay small.
    sizes = 4 + 400 * np.sqrt(traffic / max(traffic.max(), 1)) if dense else 60 + 700 * scale
    nodes = nx.draw_networkx_nodes(graph, positions, ax=axis, node_size=sizes, node_color=traffic, cmap="viridis",
                                   edgecolors="white", linewidths=0.3 if dense else 0.6)
    nodes.set_norm(LogNorm(vmin=max(traffic.min(), 1), vmax=max(traffic.max(), 2)))
    top = sorted(graph, key=lambda node: graph.degree(node, weight="capacity"), reverse=True)[:label_count]
    if center in graph:
        nx.draw_networkx_nodes(graph, positions, nodelist=[center], ax=axis, node_size=900, node_color="none", edgecolors="#d62728", linewidths=2.5)
        top = [center, *(node for node in top if node != center)]
    if example is not None:
        nx.draw_networkx_edges(graph, positions, edgelist=[example], ax=axis, edge_color="#d62728", width=2.5,
                               arrows=True, arrowsize=18, connectionstyle="arc3,rad=0.15")
        nx.draw_networkx_nodes(graph, positions, nodelist=list(example), ax=axis, node_size=250, node_color="none",
                               edgecolors="#d62728", linewidths=2)
        top = [*example, *(node for node in top if node not in example)]
        # Figure coordinates keep the box clear of nodes, below the colour bar.
        figure.text(0.985, 0.03, describe_edge(graph, *example), fontsize=9, family="monospace", va="bottom", ha="right",
                    bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#d62728"})
    labels = {node: graph.nodes[node].get("label", node) for node in top}
    label_box = {"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.7} if dense else None
    nx.draw_networkx_labels(graph, positions, labels=labels, ax=axis, font_size=7, font_weight="bold", bbox=label_box)
    figure.colorbar(nodes, ax=axis, shrink=0.6, label="Weighted degree (total link capacity, log scale)")
    shown = f"Showing {graph.number_of_nodes()} of {full.number_of_nodes()} nodes, {graph.number_of_edges()} of {full.number_of_edges()} links"
    axis.set_title(f"{title}\n{shown}", fontsize=14)
    axis.text(0.01, 0.01, "Node size/colour: weighted degree  |  Edge width: link capacity", transform=axis.transAxes, fontsize=9, color="#34495e")
    axis.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/processed/airline_graph.gpickle")
    parser.add_argument("--output", default="outputs/figures/graph_view.png")
    parser.add_argument("--title", default="Transportation network")
    parser.add_argument("--mode", choices=("top", "ego", "full"), default="top")
    parser.add_argument("--center", help="Node ID for --mode ego, e.g. ATL.")
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--max-nodes", type=int, default=50)
    parser.add_argument("--max-edges", type=int, default=150)
    parser.add_argument("--labels", type=int, default=30, help="Label only the N busiest nodes shown.")
    parser.add_argument("--edge", nargs=2, metavar=("ORIGIN", "DEST"), help="Highlight and describe one link, e.g. --edge ATL RIC.")
    args = parser.parse_args()
    graph = load_graph(Path(args.input))
    small = graph.number_of_nodes() <= args.max_nodes and graph.number_of_edges() <= args.max_edges
    if args.mode == "full" or (small and args.mode == "top"):
        view = graph.copy()
    else:
        view = select_subgraph(graph, args.max_nodes, args.max_edges, args.mode, args.center, args.radius)
    example = tuple(args.edge) if args.edge else None
    if example is not None:
        print(describe_edge(graph, *example))
        view.add_edge(*example, **graph.edges[example])
    draw(view, graph, Path(args.output), args.title, args.labels, args.center if args.mode == "ego" else None, example)
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} links -> drew {view.number_of_nodes()} nodes, "
          f"{view.number_of_edges()} links to {args.output}")


if __name__ == "__main__":
    main()
