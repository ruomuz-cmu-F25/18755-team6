"""Two-real-network benchmark for frozen-policy transfer under graph failures.

This is a topology/hop-routing task, not a flight timetable or a claim about
observed rail capacity. Nominal distances are an explicitly declared offline
routing prior; the current failure map is visible only inside the ego graph.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import weakref

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURES = (
    "is_current", "is_destination", "nominal_hop_progress",
    "nominal_out_degree", "nominal_in_degree",
    "visible_outgoing_fraction", "outgoing_observed",
)
SCHEMA = "topology-transfer-v1"
_OBSERVATIONS = weakref.WeakKeyDictionary()


@dataclass
class TransportNetwork:
    name: str
    graph: nx.DiGraph
    distances: dict[str, dict[str, int]]
    node_ranking: list[str]
    edge_ranking: list[tuple[str, str]]
    splits: dict[str, list[tuple[str, str]]]
    source_path: str
    source_sha256: str
    degree_features: dict[str, tuple[float, float]]


def make_network(name: str, graph: nx.DiGraph, source_path: str = "") -> TransportNetwork:
    graph = nx.relabel_nodes(graph, {u: str(u) for u in graph}, copy=True)
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    # Keep the entire observed network, including nodes isolated by an attack.
    distances = {
        target: dict(nx.single_source_shortest_path_length(graph.reverse(copy=False), target))
        for target in sorted(graph)
    }
    pairs = [
        (origin, target) for target in sorted(graph)
        for origin, distance in distances[target].items() if distance >= 2
    ]
    pairs.sort(key=lambda pair: hashlib.sha256(f"{pair[0]}>{pair[1]}".encode()).hexdigest())
    n_train, n_validation = int(.70 * len(pairs)), int(.85 * len(pairs))
    splits = {"train": pairs[:n_train], "validation": pairs[n_train:n_validation],
              "test": pairs[n_validation:]}
    if not all(splits.values()):
        raise ValueError("The benchmark needs nonempty disjoint OD splits.")
    node_score = nx.betweenness_centrality(graph, normalized=True)
    edge_score = nx.edge_betweenness_centrality(graph, normalized=True)
    node_ranking = sorted(graph, key=lambda u: (-node_score[u], u))
    edge_ranking = sorted(graph.edges(), key=lambda edge: (-edge_score[edge], edge))
    source = Path(source_path)
    return TransportNetwork(
        name, graph, distances, node_ranking, edge_ranking, splits, source_path,
        hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else "",
        {u: (float(np.log1p(graph.out_degree(u)) / np.log1p(max(1, len(graph)-1))),
             float(np.log1p(graph.in_degree(u)) / np.log1p(max(1, len(graph)-1)))) for u in graph},
    )


def load_networks(root: Path) -> dict[str, TransportNetwork]:
    airline_path = root / "data/processed/routes.csv"
    rail_path = root / "data/processed/tfl/tube_edges.csv"
    airline = pd.read_csv(airline_path)
    rail = pd.read_csv(rail_path)
    a = nx.DiGraph()
    a.add_edges_from((str(row.ORIGIN), str(row.DEST)) for row in airline.itertuples()
                     if row.flights > 0)
    r = nx.DiGraph()
    r.add_edges_from((str(row.origin), str(row.destination)) for row in rail.itertuples())
    return {"airline": make_network("airline", a, str(airline_path)),
            "rail": make_network("rail", r, str(rail_path))}


def attack(network: TransportNetwork, scope: str, kind: str, fraction: float, seed: int) -> nx.DiGraph:
    if scope not in ("node", "edge") or kind not in ("random", "targeted"):
        raise ValueError("Unknown attack.")
    if not 0 <= fraction <= 1:
        raise ValueError("Attack fraction must be in [0, 1].")
    graph = network.graph.copy()
    elements = sorted(graph.nodes()) if scope == "node" else sorted(graph.edges())
    count = int(fraction * len(elements))
    if kind == "random":
        chosen = random.Random(seed).sample(elements, count)
    else:
        ranking = network.node_ranking if scope == "node" else network.edge_ranking
        chosen = ranking[:count]
    if scope == "node":
        graph.remove_nodes_from(chosen)
    else:
        graph.remove_edges_from(chosen)
    return graph


def sample_pairs(network: TransportNetwork, split: str, count: int, seed: int) -> list[tuple[str, str]]:
    pairs = network.splits[split]
    return random.Random(seed).sample(pairs, min(count, len(pairs)))


def topology_metrics(network: TransportNetwork, graph: nx.DiGraph,
                     pairs: list[tuple[str, str]]) -> dict[str, float]:
    baseline_n = len(network.graph)
    largest = max((len(c) for c in nx.weakly_connected_components(graph)), default=0)
    strongest = max((len(c) for c in nx.strongly_connected_components(graph)), default=0)
    needed = {origin for origin, destination in pairs if origin in graph}
    distances = {origin: nx.single_source_shortest_path_length(graph, origin) for origin in needed}
    reachable = sum(destination in distances.get(origin, {}) for origin, destination in pairs)
    return {
        "largest_weak_component_fraction": largest / baseline_n,
        "largest_strong_component_fraction": strongest / baseline_n,
        "reachable_od_fraction": reachable / len(pairs),
        "retained_edge_fraction": graph.number_of_edges() / network.graph.number_of_edges(),
    }


def observation(network: TransportNetwork, graph: nx.DiGraph, current: str, target: str,
                visited: set[str], radius: int = 2, mask_prior: bool = False):
    if radius not in (1, 2):
        raise ValueError("radius must be 1 or 2")
    # Attack snapshots are immutable during an evaluation. Weak keys release
    # cached observations when the scenario graph is discarded.
    cache = _OBSERVATIONS.setdefault(graph, {})
    key = (current, target, frozenset(visited), radius, mask_prior)
    if key in cache:
        return cache[key]
    actions = sorted(v for v in graph.successors(current) if v not in visited)
    if not actions:
        cache[key] = None
        return None
    seen = {current}
    frontier = {current}
    arcs = []
    outgoing_counts = {}
    scanned = set()
    for _ in range(radius):
        next_frontier = set()
        for u in sorted(frontier):
            scanned.add(u)
            available = [v for v in graph.successors(u) if v not in visited]
            outgoing_counts[u] = len(available)
            for v in available:
                arcs.append((u, v))
                seen.add(v)
                next_frontier.add(v)
        frontier = next_frontier - scanned
    nodes = [current] + sorted(seen - {current})
    index = {u: i for i, u in enumerate(nodes)}
    baseline = network.graph
    nominal = network.distances[target]
    before = nominal.get(current, len(baseline))
    features = []
    for u in nodes:
        after = nominal.get(u, before + 2)
        progress = max(-2, min(2, before - after)) / 2
        out_degree, in_degree = network.degree_features[u]
        fraction = outgoing_counts.get(u, 0) / max(1, baseline.out_degree(u)) if u in scanned else 0.
        features.append([float(u == current), float(u == target), 0. if mask_prior else progress,
                         out_degree, in_degree, fraction, float(u in scanned)])
    arcs = sorted(set(arcs))
    edge_index = np.array([(index[u], index[v]) for u, v in arcs], dtype=np.int64).T
    result = (torch.from_numpy(np.array(features, dtype=np.float32)),
              torch.from_numpy(edge_index),
              torch.tensor([index[v] for v in actions], dtype=torch.long),
              actions, len(seen) / len(baseline))
    cache[key] = result
    return result


class GraphRoutingPolicy(nn.Module):
    """Shared successor-message network; raw node IDs never enter the model."""
    def __init__(self, hidden: int = 24, message_steps: int = 2):
        super().__init__()
        self.hidden_size, self.message_steps = hidden, message_steps
        self.encoder = nn.Linear(len(FEATURES), hidden)
        self.self_update = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(message_steps))
        self.neighbor_update = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(message_steps))
        self.scorer = nn.Sequential(nn.Linear(2 * hidden + len(FEATURES), hidden),
                                    nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data):
        features, arcs, candidates, _, _ = data
        h = torch.relu(self.encoder(features))
        for self_layer, neighbor_layer in zip(self.self_update, self.neighbor_update):
            aggregate = torch.zeros_like(h)
            counts = torch.zeros((len(h), 1), dtype=h.dtype)
            aggregate.index_add_(0, arcs[0], h[arcs[1]])
            counts.index_add_(0, arcs[0], torch.ones((arcs.shape[1], 1), dtype=h.dtype))
            aggregate = aggregate / counts.clamp_min(1.)
            h = torch.relu(self_layer(h) + neighbor_layer(aggregate))
        center = h[0].unsqueeze(0).expand(len(candidates), -1)
        return self.scorer(torch.cat((center, h[candidates], features[candidates]), dim=1)).squeeze(1)

    def save(self, path: Path, metadata: dict):
        torch.save({"schema": SCHEMA, "features": FEATURES, "hidden": self.hidden_size,
                    "message_steps": self.message_steps, "state_dict": self.state_dict(),
                    "metadata": metadata}, path)

    @classmethod
    def load(cls, path: Path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != SCHEMA or tuple(payload.get("features", ())) != FEATURES:
            raise ValueError("Checkpoint has a different architecture or feature schema.")
        model = cls(payload["hidden"], payload["message_steps"])
        model.load_state_dict(payload["state_dict"])
        return model


@torch.no_grad()
def route(model: GraphRoutingPolicy | None, network: TransportNetwork, graph: nx.DiGraph,
          origin: str, target: str, policy: str = "student", radius: int = 2,
          mask_prior: bool = False, max_steps: int = 64, seed: int = 0):
    if origin not in graph or target not in graph:
        return False, 0, 0.
    if policy == "static_route":
        path = nx.shortest_path(network.graph, origin, target)
        success = all(graph.has_edge(u, v) for u, v in zip(path, path[1:]))
        return success and len(path) - 1 <= max_steps, len(path) - 1, 0.
    if policy == "teacher":
        try:
            steps = nx.shortest_path_length(graph, origin, target)
            return steps <= max_steps, steps, 1.
        except nx.NetworkXNoPath:
            return False, 0, 1.
    current, visited = origin, {origin}
    rng = random.Random(seed)
    visible = []
    for step in range(1, max_steps + 1):
        actions = sorted(v for v in graph.successors(current) if v not in visited)
        if not actions:
            return False, step - 1, float(np.mean(visible)) if visible else 0.
        if policy == "student":
            data = observation(network, graph, current, target, visited, radius, mask_prior)
            visible.append(data[4])
            choice = int(torch.argmax(model(data)).item())
        elif policy == "random":
            choice = rng.randrange(len(actions))
        elif policy in ("nominal_greedy", "two_hop_greedy"):
            nominal = network.distances[target]
            if policy == "nominal_greedy":
                scores = [nominal.get(v, 10_000) for v in actions]
            else:
                scores = []
                for v in actions:
                    available = [w for w in graph.successors(v) if w not in visited and w != v]
                    score = (0 if v == target else
                             min((1 + nominal.get(w, 10_000) for w in available), default=10_000))
                    scores.append(score)
            choice = min(range(len(actions)), key=lambda k: (scores[k], actions[k]))
        else:
            raise ValueError(policy)
        current = actions[choice]
        if current == target:
            return True, step, float(np.mean(visible)) if visible else 0.
        visited.add(current)
    return False, max_steps, float(np.mean(visible)) if visible else 0.


def evaluate(model, network, graph, pairs, policy="student", radius=2, mask_prior=False, include_details=False):
    rows = [route(model, network, graph, u, v, policy, radius, mask_prior, seed=i)
            for i, (u, v) in enumerate(pairs)]
    served = [steps for success, steps, visibility in rows if success]
    result = {
        "service_rate": float(np.mean([success for success, steps, visibility in rows])),
        "mean_hops_when_served": float(np.mean(served)) if served else None,
        "mean_visible_node_fraction": float(np.mean([visibility for success, steps, visibility in rows])),
    }
    if include_details:
        result["od_success"] = [int(success) for success, steps, visibility in rows]
        result["od_steps"] = [int(steps) for success, steps, visibility in rows]
    return result


def validation_score(model, network, graphs, pairs):
    scores = [evaluate(model, network, graph, pairs)["service_rate"] for graph in graphs]
    return float(np.mean(scores))


def train_policy(network: TransportNetwork, episodes: int, seed: int, output: Path,
                 initial: GraphRoutingPolicy | None = None, evaluation_interval: int = 250):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = initial if initial is not None else GraphRoutingPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    pairs = network.splits["train"]
    val_pairs = sample_pairs(network, "validation", 24, 57001)
    validation_graphs = [
        attack(network, "edge", "random", .10, 1000002),
        attack(network, "node", "targeted", .10, 1000003),
    ]
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1.
    trained_steps = 0
    for episode in range(1, episodes + 1):
        scope = rng.choice(["node", "edge"])
        kind = "random" if rng.random() < .75 else "targeted"
        fraction = rng.choice([0., .05, .10, .20])
        graph = attack(network, scope, kind, fraction, rng.randrange(1000000))
        origin, target = pairs[rng.randrange(len(pairs))]
        if origin in graph and target in graph:
            try:
                expert_path = nx.shortest_path(graph, origin, target)
            except nx.NetworkXNoPath:
                expert_path = []
            visited = {origin}
            for current, next_node in zip(expert_path, expert_path[1:]):
                data = observation(network, graph, current, target, visited)
                label = torch.tensor([data[3].index(next_node)], dtype=torch.long)
                loss = nn.functional.cross_entropy(model(data).unsqueeze(0), label)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                trained_steps += 1
                visited.add(next_node)
        if episode % evaluation_interval == 0 or episode == episodes:
            score = validation_score(model, network, validation_graphs, val_pairs)
            row = {"episode": episode, "validation_service_rate": score, "training_steps": trained_steps}
            history.append(row)
            print(json.dumps({"network": network.name, "seed": seed, **row}), flush=True)
            if score > best:
                best = score
                model.save(output / "best_policy.pt",
                           {"train_domain": network.name, "seed": seed,
                            "episodes": episode, "trained_steps": trained_steps,
                            "nominal_routing_prior": True, "training": "teacher_imitation"})
            (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return GraphRoutingPolicy.load(output / "best_policy.pt"), history
