"""Train the same local-neighbourhood Q student on a selected transport domain.

This is an interface smoke/training runner, not a claim of cross-domain
generalization.  Train and held-out evaluation OD pairs are deterministically
separated and metrics are saved for later comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

from transnet.freight_domain import FreightDomain
from transnet.local_policy import LocalNeighborhoodQStudent
from transnet.tfl_domain import TfLTubeDomain


def reachable_pairs(edges: pd.DataFrame) -> list[tuple[str, str]]:
    graph = nx.from_pandas_edgelist(edges, source="origin", target="destination", create_using=nx.DiGraph)
    return [(str(source), str(target)) for source in graph for target in graph if source != target and nx.has_path(graph, source, target)]


def make_domain(domain_type: str, edges: pd.DataFrame, pairs: list[tuple[str, str]], rng: np.random.Generator):
    origin, destination = pairs[int(rng.integers(len(pairs)))]
    domain_class = TfLTubeDomain if domain_type == "tfl" else FreightDomain
    return domain_class(edges, origin, destination)


def evaluate(student: LocalNeighborhoodQStudent, domain_type: str, edges: pd.DataFrame, pairs: list[tuple[str, str]], seeds: list[int], failure_type: str, intensity: float) -> dict[str, float]:
    rewards, served = [], []
    for seed in seeds:
        domain = make_domain(domain_type, edges, pairs, np.random.default_rng(seed))
        domain.reset()
        domain.apply_disruption(seed, failure_type, intensity)
        observation = domain.current_observation()
        total = 0.0
        completed = False
        for _ in range(32):
            action = student.choose(observation)
            observation, reward, done, info = domain.step(action)
            total += reward
            if done:
                served.append(info["served"])
                completed = True
                break
            if observation is None:
                break
        rewards.append(total)
        if not completed:
            served.append(0.0)
    return {"mean_reward": float(np.mean(rewards)), "service_rate": float(np.mean(served or [0.0])), "episodes": len(seeds)}


def evaluate_baseline(domain_type: str, edges: pd.DataFrame, pairs: list[tuple[str, str]], seeds: list[int], failure_type: str, intensity: float, policy: str) -> dict[str, float]:
    served, costs = [], []
    for seed in seeds:
        domain = make_domain(domain_type, edges, pairs, np.random.default_rng(seed))
        domain.reset()
        domain.apply_disruption(seed, failure_type, intensity)
        observation = domain.current_observation()
        if policy == "no_rerouting":
            served.append(0.0)
            continue
        episode_cost = 0.0
        for _ in range(32):
            if policy == "greedy":
                action = max(observation.local_edges, key=lambda edge: (edge.destination_progress, -edge.normalized_cost), default=None)
                action_id = None if action is None else action.edge_id
            elif policy == "teacher":
                graph = nx.from_pandas_edgelist(domain.edges[domain.edges.available], source="origin", target="destination", edge_attr="normalized_cost", create_using=nx.DiGraph)
                try:
                    path = nx.shortest_path(graph, domain.current, domain.destination, weight="normalized_cost")
                    next_node = str(path[1])
                    action_id = next(edge.edge_id for edge in observation.local_edges if edge.destination == next_node)
                except (nx.NetworkXNoPath, nx.NodeNotFound, IndexError, StopIteration):
                    action_id = None
            else:
                raise ValueError(f"Unknown policy: {policy}")
            observation, _, done, info = domain.step(action_id)
            if action_id is not None:
                episode_cost += float(domain.edges.loc[int(action_id), "normalized_cost"])
            if done:
                served.append(info["served"])
                if info["served"]:
                    costs.append(episode_cost)
                break
            if observation is None:
                served.append(0.0)
                break
        else:
            served.append(0.0)
    return {"service_rate": float(np.mean(served)), "mean_cost_when_served": float(np.mean(costs)) if costs else None, "episodes": len(seeds)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--edges", default="data/processed/tfl/tube_edges.csv")
    parser.add_argument("--domain", choices=("tfl", "freight"), default="tfl")
    parser.add_argument("--episodes", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/unified_tfl_local")
    args = parser.parse_args()
    edges = pd.read_csv(args.edges)
    pairs = reachable_pairs(edges)
    if not pairs:
        raise ValueError("The edge table contains no reachable origin-destination pairs.")
    rng = np.random.default_rng(args.seed)
    student = LocalNeighborhoodQStudent(seed=args.seed)
    for episode in range(args.episodes):
        domain = make_domain(args.domain, edges, pairs, rng)
        domain.reset()
        domain.apply_disruption(int(rng.integers(0, 2**31 - 1)), "targeted" if rng.random() < 0.5 else "random", float(rng.choice([0.01, 0.05, 0.10])))
        student.train_episode(domain, epsilon=max(0.03, 0.25 * (1 - episode / args.episodes)), reset=False)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "student.npz", hidden=student.hidden, output=student.output)
    results = {}
    for label, seeds, failure_type in (("random_5pct", list(range(10_000, 10_100)), "random"), ("targeted_5pct", list(range(20_000, 20_100)), "targeted")):
        results[label] = {
            "student": evaluate(student, args.domain, edges, pairs, seeds, failure_type, 0.05),
            "teacher": evaluate_baseline(args.domain, edges, pairs, seeds, failure_type, 0.05, "teacher"),
            "greedy": evaluate_baseline(args.domain, edges, pairs, seeds, failure_type, 0.05, "greedy"),
            "no_rerouting": evaluate_baseline(args.domain, edges, pairs, seeds, failure_type, 0.05, "no_rerouting"),
        }
    (output / "heldout_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
