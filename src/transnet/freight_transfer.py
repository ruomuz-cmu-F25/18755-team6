"""Verified freight topology adapter and bounded observation cache.

The published graph's link definition is preserved. These links must not be
called immediate nonstop voyages or observed spare-capacity measurements.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import random
import weakref

import networkx as nx
import pandas as pd

from . import topology_transfer as topology


class BoundedCache(OrderedDict):
    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > 24:
            self.popitem(last=False)


class BoundedObservationCaches(weakref.WeakKeyDictionary):
    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = BoundedCache()
        return self[key]


def install_bounded_cache():
    # Cache eviction changes storage only; the original observation is reused.
    topology._OBSERVATIONS = BoundedObservationCaches()


def freight_graph(root):
    folder = Path(root) / "data/raw/freight_glsn_2018"
    manifest = json.loads((folder / "download_manifest.json").read_text())
    for record in manifest["files"]:
        path = folder / record["local_name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Freight source checksum mismatch: {path}")
    edges = pd.read_excel(folder / "Edge 2018_with great circle distance (GC) and weight.xlsx")
    ports = pd.read_excel(folder / "port 2018.xlsx")
    if edges.isna().any().any() or ports.isna().any().any():
        raise ValueError("Missing source fields")
    if edges.duplicated(["port1", "port2"]).any() or ports.port.duplicated().any():
        raise ValueError("Duplicate source identifiers")
    records = {(row.port1, row.port2): (row.GC, row.weight) for row in edges.itertuples(index=False)}
    if any(a == b or records.get((b, a)) != value for (a, b), value in records.items()):
        raise ValueError("Expected identical reciprocal records and no self loops")
    if (set(edges.port1) | set(edges.port2)) != set(ports.port):
        raise ValueError("Port metadata and edge endpoints do not match")
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(ports.port.astype(str)))
    graph.add_edges_from(sorted(records))
    return graph, folder / "Edge 2018_with great circle distance (GC) and weight.xlsx"


def load_freight(root):
    graph, path = freight_graph(root)
    return topology.make_network("freight", graph, str(path))


def attack(network, scope, kind, fraction, seed):
    if network.name != "freight" or scope != "edge":
        return topology.attack(network, scope, kind, fraction, seed)
    if kind not in ("random", "targeted") or not 0 <= fraction <= 1:
        raise ValueError("Invalid freight edge attack")
    # One published undirected link is one failure unit, not two arcs.
    links = sorted({tuple(sorted(edge)) for edge in network.graph.edges()})
    count = int(fraction * len(links))
    if kind == "random":
        selected = random.Random(seed).sample(links, count)
    else:
        order = {}
        for a, b in network.edge_ranking:
            order.setdefault(tuple(sorted((a, b))), len(order))
        selected = sorted(links, key=lambda link: order[link])[:count]
    graph = network.graph.copy()
    graph.remove_edges_from([(a, b) for a, b in selected] + [(b, a) for a, b in selected])
    return graph
