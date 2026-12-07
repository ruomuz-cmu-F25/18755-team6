"""Turn the aggregated route table into a networkx.DiGraph weighted by flight frequency."""
from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx
import pandas as pd


def build_graph(routes: pd.DataFrame) -> nx.DiGraph:
    """Construct a directed route graph with observed flight frequency as weight."""
    graph = nx.DiGraph()
    for route in routes.to_dict("records"):
        origin, destination = route.pop("ORIGIN"), route.pop("DEST")
        graph.add_edge(origin, destination, frequency=float(route.pop("flights")), **route)
    return graph


def save_graph(graph: nx.DiGraph, output_path: str | Path) -> None:
    """Pickle the graph (used by the milestone teacher-student CLI)."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
