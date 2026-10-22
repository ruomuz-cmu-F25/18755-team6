"""Formal fixed-split training protocol for TfL or real freight lane tables."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_unified_local_policy import evaluate, evaluate_baseline, make_domain, reachable_pairs
from transnet.local_policy import LocalNeighborhoodQStudent


def split_pairs(pairs: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    ordered = sorted(pairs, key=lambda pair: hashlib.sha256(f"{pair[0]}>{pair[1]}".encode()).hexdigest())
    train_end, validation_end = int(len(ordered) * 0.70), int(len(ordered) * 0.85)
    result = {"train": ordered[:train_end], "validation": ordered[train_end:validation_end], "test": ordered[validation_end:]}
    if not all(result.values()):
        raise ValueError("Not enough reachable OD pairs for a disjoint train/validation/test split.")
    return result


def save_student(student: LocalNeighborhoodQStudent, path: Path) -> None:
    np.savez(path, hidden=student.hidden, output=student.output)


def load_student(student: LocalNeighborhoodQStudent, path: Path) -> None:
    checkpoint = np.load(path)
    student.hidden, student.output = checkpoint["hidden"], checkpoint["output"]


def validation_score(student: LocalNeighborhoodQStudent, domain: str, edges: pd.DataFrame, pairs: list[tuple[str, str]], scenario_count: int) -> float:
    scores = []
    for failure_type in ("random", "targeted"):
        for intensity in (0.01, 0.05, 0.10):
            seeds = list(range(30_000 + len(scores) * scenario_count, 30_000 + (len(scores) + 1) * scenario_count))
            scores.append(evaluate(student, domain, edges, pairs, seeds, failure_type, intensity)["service_rate"])
    return float(np.mean(scores))


def final_results(student: LocalNeighborhoodQStudent, domain: str, edges: pd.DataFrame, pairs: list[tuple[str, str]], scenario_count: int) -> dict[str, object]:
    results: dict[str, object] = {}
    for failure_type in ("random", "targeted"):
        for intensity in (0.01, 0.05, 0.10):
            seeds = list(range(50_000 + len(results) * scenario_count, 50_000 + (len(results) + 1) * scenario_count))
            label = f"{failure_type}_{intensity:.0%}"
            results[label] = {
                "student": evaluate(student, domain, edges, pairs, seeds, failure_type, intensity),
                "teacher": evaluate_baseline(domain, edges, pairs, seeds, failure_type, intensity, "teacher"),
                "greedy": evaluate_baseline(domain, edges, pairs, seeds, failure_type, intensity, "greedy"),
                "no_rerouting": evaluate_baseline(domain, edges, pairs, seeds, failure_type, intensity, "no_rerouting"),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--edges", default="data/processed/tfl/tube_edges.csv")
    parser.add_argument("--domain", choices=("tfl", "freight"), default="tfl")
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-scenarios", type=int, default=30)
    parser.add_argument("--test-scenarios", type=int, default=50)
    parser.add_argument("--output", default="outputs/formal_tfl_local")
    args = parser.parse_args()
    if args.episodes < args.checkpoint_interval:
        raise ValueError("episodes must be at least checkpoint-interval.")
    edges = pd.read_csv(args.edges)
    splits = split_pairs(reachable_pairs(edges))
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps({"domain": args.domain, "seed": args.seed, "episodes": args.episodes, "checkpoint_interval": args.checkpoint_interval, "od_split_counts": {key: len(value) for key, value in splits.items()}, "train_disruptions": {"failure_types": ["random", "targeted"], "intensities": [0.01, 0.05, 0.10]}, "validation_scenarios_per_condition": args.validation_scenarios, "test_scenarios_per_condition": args.test_scenarios}, indent=2), encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    student = LocalNeighborhoodQStudent(seed=args.seed)
    history, best_score = [], -np.inf
    for episode in range(1, args.episodes + 1):
        domain = make_domain(args.domain, edges, splits["train"], rng)
        domain.reset()
        domain.apply_disruption(int(rng.integers(0, 2**31 - 1)), "targeted" if rng.random() < 0.5 else "random", float(rng.choice([0.01, 0.05, 0.10])))
        student.train_episode(domain, epsilon=max(0.03, 0.25 * (1 - episode / args.episodes)), reset=False)
        if episode % args.checkpoint_interval == 0:
            score = validation_score(student, args.domain, edges, splits["validation"], args.validation_scenarios)
            history.append({"episode": episode, "validation_service_rate": score})
            save_student(student, output / f"student_episode_{episode}.npz")
            if score > best_score:
                best_score = score
                save_student(student, output / "best_student.npz")
            (output / "validation_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(json.dumps(history[-1]), flush=True)
    load_student(student, output / "best_student.npz")
    (output / "test_results.json").write_text(json.dumps(final_results(student, args.domain, edges, splits["test"], args.test_scenarios), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
