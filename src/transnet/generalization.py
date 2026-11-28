"""Cross-network training and evaluation of the local student.

Train on one or more networks, then evaluate on held-out OD pairs of the
training networks and on networks never seen in training.  Every network uses
the shared edge-table schema (see ``edge_tables``) and the same environment
(``StaticFlowDomain``), so the student never sees node IDs or a domain label.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .local_policy import LocalGraphQStudent
from .static_flow_domain import StaticFlowDomain

EDGE_TABLES = {
    "airline": Path("data/processed/airline/airline_edges.csv"),
    "tfl": Path("data/processed/tfl/tube_edges.csv"),
    "freight": Path("data/processed/freight/freight_edges.csv"),
}
FAILURE_TYPES = ("random", "targeted")
INTENSITIES = (0.05, 0.10, 0.20)
# Network performance objective: served demand minus routing cost, delay, and congestion.
OBJECTIVE_WEIGHTS = {"cost": 0.25, "delay": 0.25, "congestion": 0.25}


@dataclass
class ExperimentConfig:
    train_domains: tuple[str, ...] = ("airline",)
    test_domains: tuple[str, ...] = ("airline", "tfl", "freight")
    guidance: str | None = "soft"  # None, "margin", or "soft"
    observation_radius: int = 1
    feature_mask: tuple[int, ...] = ()
    info_delay: int = 0
    dynamic_rate: float = 0.05
    flow_per_request: float = 0.05
    requests_per_episode: int = 10
    episodes: int = 2_000
    validation_interval: int = 500
    evaluation_scenarios: int = 20
    seed: int = 42
    edge_tables: dict[str, str] = field(default_factory=lambda: {name: str(path) for name, path in EDGE_TABLES.items()})


def od_split(origin: str, destination: str) -> str:
    bucket = int(hashlib.sha256(f"{origin}>{destination}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


class NetworkTask:
    """One network: its environment plus OD sampling restricted to a split."""

    def __init__(self, name: str, edges: pd.DataFrame, config: ExperimentConfig) -> None:
        self.name = name
        graph = nx.from_pandas_edgelist(edges, source="origin", target="destination", create_using=nx.DiGraph)
        self.nodes = sorted(max(nx.strongly_connected_components(graph), key=len))
        self.domain = StaticFlowDomain(
            edges, self.nodes[0], self.nodes[1],
            flow_per_request=config.flow_per_request, dynamic_rate=config.dynamic_rate, info_delay=config.info_delay,
            observation_radius=config.observation_radius, feature_mask=config.feature_mask, seed=config.seed,
        )

    def requests(self, split: str, count: int, rng: np.random.Generator) -> list[tuple[str, str]]:
        result = []
        while len(result) < count:
            origin, destination = rng.choice(self.nodes, size=2, replace=False)
            if od_split(origin, destination) == split:
                result.append((str(origin), str(destination)))
        return result

    def start(self, requests: list[tuple[str, str]], seed: int, failure_type: str | None, intensity: float) -> StaticFlowDomain:
        self.domain.set_requests(requests)
        self.domain.reset(seed)
        if failure_type is not None:
            self.domain.apply_disruption(seed, failure_type, intensity)
        return self.domain


def load_tasks(names: tuple[str, ...], config: ExperimentConfig) -> dict[str, NetworkTask]:
    tasks = {}
    for name in names:
        path = Path(config.edge_tables[name])
        if path.exists():
            tasks[name] = NetworkTask(name, pd.read_csv(path), config)
        else:
            print(f"Skipping {name}: {path} not found.")
    return tasks


def run_policy(domain: StaticFlowDomain, policy: str, student: LocalGraphQStudent | None = None) -> list[dict[str, float]]:
    observation = domain.current_observation()
    for _ in range(len(domain.requests) * domain.max_steps + 1):
        if policy == "student":
            action = student.choose(observation)
        elif policy == "teacher":
            action = domain.teacher_next_action()
        elif policy == "greedy":
            best = max(observation.local_edges, key=lambda edge: (edge.destination_progress, -edge.normalized_cost), default=None)
            action = None if best is None else best.edge_id
        else:
            raise ValueError(f"Unknown policy: {policy}")
        observation, _, done, _ = domain.step(action)
        if done:
            break
    return domain.records


def summarize(records: list[dict[str, float]]) -> dict[str, float]:
    frame = pd.DataFrame(records)
    served = frame[frame.served > 0]
    per_hop = lambda column: float((served[column] / served.hops).mean()) if len(served) else 0.0
    metrics = {
        "service_rate": float(frame.served.mean()),
        "mean_cost": float(served.cost.mean()) if len(served) else 0.0,
        "mean_delay": float(served.delay.mean()) if len(served) else 0.0,
        "mean_congestion": per_hop("congestion"),
    }
    metrics["objective"] = metrics["service_rate"] - sum(weight * metrics[f"mean_{name}"] for name, weight in OBJECTIVE_WEIGHTS.items())
    return metrics


def evaluate(task: NetworkTask, split: str, scenarios: int, policies: dict[str, LocalGraphQStudent | None], requests_per_episode: int, seed: int) -> list[dict[str, object]]:
    conditions = [("none", None, 0.0)] + [(f"{kind}_{int(level * 100)}pct", kind, level) for kind in FAILURE_TYPES for level in INTENSITIES]
    rows = []
    for condition_index, (label, kind, level) in enumerate(conditions):
        for policy, student in policies.items():
            records = []
            for scenario in range(scenarios):
                scenario_seed = seed + 1_000 * condition_index + scenario
                requests = task.requests(split, requests_per_episode, np.random.default_rng(scenario_seed))
                records += run_policy(task.start(requests, scenario_seed, kind, level), policy, student)
            rows.append({"network": task.name, "split": split, "condition": label, "policy": policy, **summarize(records)})
    baseline = {(row["policy"]): row["service_rate"] for row in rows if row["condition"] == "none"}
    for row in rows:
        row["recovery_ratio"] = row["service_rate"] / baseline[row["policy"]] if baseline[row["policy"]] else 0.0
    return rows


def train(config: ExperimentConfig, tasks: dict[str, NetworkTask]) -> LocalGraphQStudent:
    rng = np.random.default_rng(config.seed)
    student = LocalGraphQStudent(seed=config.seed)
    best, best_weights = -np.inf, None
    names = sorted(tasks)
    for episode in range(1, config.episodes + 1):
        task = tasks[names[int(rng.integers(len(names)))]]
        requests = task.requests("train", config.requests_per_episode, rng)
        domain = task.start(requests, int(rng.integers(2**31 - 1)), str(rng.choice(FAILURE_TYPES)), float(rng.choice(INTENSITIES)))
        epsilon = max(0.03, 0.25 * (1 - episode / config.episodes))
        student.train_episode(domain, epsilon=epsilon, max_steps=len(requests) * domain.max_steps, reset=False, guidance=config.guidance)
        if episode % config.validation_interval == 0 or episode == config.episodes:
            score = np.mean([
                summarize(run_policy(task.start(task.requests("validation", config.requests_per_episode, np.random.default_rng(9_000 + index)), 9_000 + index, "random", 0.10), "student", student))["objective"]
                for task in tasks.values() for index in range(5)
            ])
            if score > best:
                best, best_weights = score, (student.encoder.copy(), student.message.copy(), student.output.copy())
    student.encoder, student.message, student.output = best_weights
    return student


def run_experiment(config: ExperimentConfig) -> tuple[LocalGraphQStudent, list[dict[str, object]]]:
    train_tasks = load_tasks(config.train_domains, config)
    if not train_tasks:
        raise ValueError("No training network edge table found; run the build_*_edges scripts first.")
    student = train(config, train_tasks)
    rows = []
    for name, task in load_tasks(config.test_domains, config).items():
        split = "test" if name in train_tasks else "unseen_network"
        evaluation_split = "test" if name in train_tasks else "train"  # unseen network: every OD pair is new
        for row in evaluate(task, evaluation_split, config.evaluation_scenarios, {"student": student, "teacher": None, "greedy": None}, config.requests_per_episode, 100_000):
            rows.append({**row, "split": split, "trained_on": "+".join(sorted(train_tasks)), **{key: str(value) for key, value in asdict(config).items() if key not in ("edge_tables", "train_domains", "test_domains")}})
    return student, rows


def _run_named(item: tuple[str, ExperimentConfig, str]) -> list[dict[str, object]]:
    name, config, output = item
    student, rows = run_experiment(config)
    np.savez(Path(output) / f"{name}.npz", encoder=student.encoder, message=student.message, output=student.output)
    return [{"run": name, **row} for row in rows]


def run_grid(configs: dict[str, ExperimentConfig], output: str | Path, workers: int | None = None) -> pd.DataFrame:
    """Run named configurations in parallel processes and save all rows to results.csv."""
    from concurrent.futures import ProcessPoolExecutor

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    items = [(name, config, str(output)) for name, config in configs.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(_run_named, items) for row in result]
    results = pd.DataFrame(rows)
    results.to_csv(output / "results.csv", index=False)
    return results
