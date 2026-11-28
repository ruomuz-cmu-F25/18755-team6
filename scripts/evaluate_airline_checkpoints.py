"""Evaluate saved local airline policies on a fixed held-out scenario manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_formal_airline_training import evaluate_baseline, evaluate_student, evaluate_teacher
from transnet.airline_experiments import BTSOperationalData
from transnet.local_policy import LocalGraphQStudent


def load_student(checkpoint_path: Path, seed: int) -> LocalGraphQStudent:
    checkpoint = np.load(checkpoint_path)
    student = LocalGraphQStudent(seed=seed)
    student.encoder = checkpoint["encoder"]
    student.message = checkpoint["message"]
    student.output = checkpoint["output"]
    return student


def evaluate_policy_set(student: LocalGraphQStudent, data: BTSOperationalData, scenarios: list[dict[str, object]], args: argparse.Namespace) -> dict[str, object]:
    return {
        "student": evaluate_student(student, data, scenarios, args.requests, args.airport_slots_per_hour, args.observation_radius, ()),
        "greedy": evaluate_baseline(data, scenarios, args.requests, args.airport_slots_per_hour, "greedy"),
        "no_rerouting": evaluate_baseline(data, scenarios, args.requests, args.airport_slots_per_hour, "no_rerouting"),
        "teacher": evaluate_teacher(data, scenarios, min(args.requests, 30), args.airport_slots_per_hour),
    }


def label(scenario: dict[str, object]) -> str:
    return f"{scenario['failure_scope']}_{scenario['failure_type']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--airport-slots-per-hour", type=int, default=30)
    parser.add_argument("--observation-radius", type=int, choices=(1, 2), default=2)
    parser.add_argument("--test-scenarios", type=int, default=54)
    parser.add_argument("--conditions", nargs="*", help="Optional labels to retain, e.g. compound_targeted.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    scenarios = manifest["test"][:args.test_scenarios]
    if args.conditions:
        scenarios = [scenario for scenario in scenarios if label(scenario) in args.conditions]
    if not scenarios:
        raise ValueError("No test scenarios matched the requested conditions.")
    data = BTSOperationalData()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, checkpoint_path in enumerate(args.checkpoints):
        student = load_student(checkpoint_path, 10_000 + index)
        results = evaluate_policy_set(student, data, scenarios, args)
        labels = sorted({label(scenario) for scenario in scenarios})
        results["by_disruption"] = {
            condition: evaluate_policy_set(student, data, [scenario for scenario in scenarios if label(scenario) == condition], args)
            for condition in labels
        }
        results["by_disruption_and_intensity"] = {
            f"{condition}_{int(100 * fraction)}pct": evaluate_policy_set(student, data, [
                scenario for scenario in scenarios
                if label(scenario) == condition and float(scenario["failure_fraction"]) == fraction
            ], args)
            for condition in labels
            for fraction in sorted({float(scenario["failure_fraction"]) for scenario in scenarios if label(scenario) == condition})
        }
        results["protocol_note"] = "Test-only evaluation of a saved student. Teacher is exact only for the enumerated fixed-timetable, seat-constrained assignment problem."
        run_output = args.output_dir / checkpoint_path.parent.name
        run_output.mkdir(parents=True, exist_ok=True)
        (run_output / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(run_output / "test_results.json")


if __name__ == "__main__":
    main()
