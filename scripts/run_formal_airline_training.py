"""Cross-month fixed-scenario training on real BTS-derived airline episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from transnet.airline_domain import AirlineDomainAdapter
from transnet.airline_experiments import AirlineScenario, BTSOperationalData
from transnet.local_policy import LocalGraphQStudent
from transnet.operational_resilience import SequentialFlightReroutingEnv, solve_global_teacher


def make_environment(data: BTSOperationalData, payload: dict[str, object], requests: int, slots: int, airport_limit: int = 12) -> tuple[SequentialFlightReroutingEnv, list, list]:
    scenario = AirlineScenario(**payload)
    flights, demand, _ = data.build_episode(scenario, requests_per_episode=requests, airport_limit=airport_limit, departure_slots_per_hour=slots)
    return SequentialFlightReroutingEnv(flights, demand), flights, demand


def evaluate_student(student: LocalGraphQStudent, data: BTSOperationalData, scenarios: list[dict[str, object]], requests: int, slots: int, radius: int, mask: tuple[int, ...]) -> dict[str, float]:
    served, requested, reward, utility = [], [], [], []
    for payload in scenarios:
        environment, _, demand = make_environment(data, payload, requests, slots)
        adapter = AirlineDomainAdapter(environment, observation_radius=radius, feature_mask=mask)
        observation = adapter.reset()
        total = 0.0
        served_episode = requested_episode = 0.0
        while observation is not None:
            action = student.choose(observation)
            observation, step_reward, done, info = adapter.step(action)
            total += step_reward
            utility.append(info["raw_reward"])
            served_episode += info["served_passengers"]
            requested_episode += info["requested_passengers"]
            if done:
                break
        served.append(served_episode)
        requested.append(requested_episode)
        reward.append(total)
    return {"mean_reward": float(np.mean(reward)), "mean_operational_utility": float(sum(utility) / len(scenarios)), "service_rate": float(sum(served) / max(sum(requested), 1.0)), "served_passengers": float(sum(served)), "requested_passengers": float(sum(requested))}


def evaluate_baseline(data: BTSOperationalData, scenarios: list[dict[str, object]], requests: int, slots: int, strategy: str) -> dict[str, float]:
    rewards, served, requested, utility = [], [], [], []
    for payload in scenarios:
        environment, _, _ = make_environment(data, payload, requests, slots)
        adapter = AirlineDomainAdapter(environment)
        observation = adapter.reset()
        total = 0.0
        served_episode = requested_episode = 0.0
        while observation is not None:
            if strategy == "no_rerouting":
                action = None
            elif strategy == "greedy":
                direct = [edge for edge in observation.local_edges if edge.destination_progress > 0]
                candidates = direct or list(observation.local_edges)
                action = min(candidates, key=lambda edge: (edge.normalized_cost, edge.normalized_delay)).edge_id if candidates else None
            else:
                raise ValueError(f"Unknown baseline strategy: {strategy}")
            observation, reward, done, info = adapter.step(action)
            total += reward
            utility.append(info["raw_reward"])
            served_episode += info["served_passengers"]
            requested_episode += info["requested_passengers"]
            if done:
                break
        rewards.append(total)
        served.append(served_episode); requested.append(requested_episode)
    return {"mean_reward": float(np.mean(rewards)), "mean_operational_utility": float(sum(utility) / len(scenarios)), "service_rate": float(sum(served) / max(sum(requested), 1.0)), "served_passengers": float(sum(served)), "requested_passengers": float(sum(requested))}


def evaluate_teacher(data: BTSOperationalData, scenarios: list[dict[str, object]], requests: int, slots: int) -> dict[str, float]:
    objectives, optimal, served, requested = [], [], [], []
    for payload in scenarios:
        _, flights, demand = make_environment(data, payload, requests, slots)
        solution = solve_global_teacher(flights, demand)
        objectives.append(solution.objective_value)
        optimal.append(float(solution.is_optimal))
        served.append(sum(request.passengers for request in demand if solution.assignments[request.request_id] is not None))
        requested.append(sum(request.passengers for request in demand))
    return {"mean_objective": float(np.mean(objectives)), "optimal_fraction": float(np.mean(optimal)), "service_rate": float(sum(served) / max(sum(requested), 1.0)), "served_passengers": float(sum(served)), "requested_passengers": float(sum(requested))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--checkpoint-interval", type=int, default=2_000)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--airport-limit", type=int, default=12)
    parser.add_argument("--airport-slots-per-hour", type=int, default=30)
    parser.add_argument("--validation-scenarios", type=int, default=40)
    parser.add_argument("--test-scenarios", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation-radius", type=int, choices=(1, 2), default=1)
    parser.add_argument("--mask-features", default="", help="Comma-separated core feature indices to hide, e.g. 1,2.")
    parser.add_argument("--teacher-probability", type=float, default=0.10)
    parser.add_argument("--warm-start-episodes", type=int, default=1_000)
    parser.add_argument("--manifest", default="data/processed/2025_q2/operational_scenarios.json")
    parser.add_argument("--output", default="outputs/formal_airline_v1")
    args = parser.parse_args()
    mask = tuple(int(value) for value in args.mask_features.split(",") if value != "")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    data = BTSOperationalData()
    student, rng = LocalGraphQStudent(seed=args.seed), np.random.default_rng(args.seed)
    history, best = [], -np.inf
    validation = manifest["validation"][:args.validation_scenarios]
    for episode in range(1, args.episodes + 1):
        payload = manifest["train"][int(rng.integers(len(manifest["train"]))) ]
        environment, flights, demand = make_environment(data, payload, args.requests, args.airport_slots_per_hour, args.airport_limit)
        adapter = AirlineDomainAdapter(environment, observation_radius=args.observation_radius, feature_mask=mask)
        adapter.reset()
        teacher_actions = None
        if episode <= args.warm_start_episodes or rng.random() < args.teacher_probability:
            solution = solve_global_teacher(flights, demand)
            teacher_actions = {request_id: itinerary.flight_ids for request_id, itinerary in solution.assignments.items() if itinerary is not None}
        student.train_episode(adapter, epsilon=max(0.03, 0.25 * (1 - episode / args.episodes)), reset=False, teacher_actions=teacher_actions, max_steps=max(32, len(demand) * (args.airport_limit + 1)))
        if episode % args.checkpoint_interval == 0:
            metrics = evaluate_student(student, data, validation, args.requests, args.airport_slots_per_hour, args.observation_radius, mask)
            metrics["episode"] = episode
            history.append(metrics)
            np.savez(output / f"student_episode_{episode}.npz", encoder=student.encoder, message=student.message, output=student.output)
            if metrics["mean_reward"] > best:
                best = metrics["mean_reward"]
                np.savez(output / "best_student.npz", encoder=student.encoder, message=student.message, output=student.output)
            (output / "validation_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(json.dumps(metrics), flush=True)
    checkpoint = np.load(output / "best_student.npz")
    student.encoder, student.message, student.output = checkpoint["encoder"], checkpoint["message"], checkpoint["output"]
    test = manifest["test"][:args.test_scenarios]
    def evaluate_policy_set(scenarios: list[dict[str, object]]) -> dict[str, object]:
        return {
            "student": evaluate_student(student, data, scenarios, args.requests, args.airport_slots_per_hour, args.observation_radius, mask),
            "greedy": evaluate_baseline(data, scenarios, args.requests, args.airport_slots_per_hour, "greedy"),
            "no_rerouting": evaluate_baseline(data, scenarios, args.requests, args.airport_slots_per_hour, "no_rerouting"),
            "teacher": evaluate_teacher(data, scenarios, args.requests, args.airport_slots_per_hour),
        }

    results = evaluate_policy_set(test)
    def scenario_label(scenario: dict[str, object]) -> str:
        return f"{scenario.get('failure_scope', 'vertex')}_{scenario['failure_type']}"

    labels = sorted({scenario_label(scenario) for scenario in test})
    results["by_disruption"] = {
        label: evaluate_policy_set([scenario for scenario in test if scenario_label(scenario) == label])
        for label in labels
    }
    results["by_disruption_and_intensity"] = {
        f"{label}_{int(100 * fraction)}pct": evaluate_policy_set([
            scenario for scenario in test
            if scenario_label(scenario) == label and float(scenario["failure_fraction"]) == fraction
        ])
        for label in labels
        for fraction in sorted({float(scenario["failure_fraction"]) for scenario in test if scenario_label(scenario) == label})
    }
    results["protocol_note"] = "Teacher is exact only for the enumerated fixed-timetable, seat-constrained assignment problem."
    (output / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
