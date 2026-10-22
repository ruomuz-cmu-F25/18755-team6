"""Run a controlled multi-request training check for the operational RL stack."""

from __future__ import annotations

import json
from pathlib import Path

from transnet.operational_resilience import (
    Flight,
    LocalLinearQStudent,
    PassengerRequest,
    SequentialFlightReroutingEnv,
    solve_global_teacher,
)


def scenario() -> tuple[list[Flight], list[PassengerRequest]]:
    flights = [
        Flight("AC-direct", "A", "C", 70, 160, seats=2),
        Flight("AB", "A", "B", 60, 100, seats=6),
        Flight("BC", "B", "C", 150, 210, seats=6),
    ]
    requests = [PassengerRequest(f"request-{index}", "A", "C", earliest_departure=0) for index in range(8)]
    return flights, requests


def main() -> None:
    flights, requests = scenario()
    teacher = solve_global_teacher(flights, requests)
    environment = SequentialFlightReroutingEnv(flights, requests)
    student = LocalLinearQStudent(seed=42)
    student.train(environment, episodes=2_000)
    student_reward = student.evaluate(environment)
    assigned = sum(itinerary is not None for itinerary in teacher.assignments.values())
    output = Path("outputs/tables/operational_prototype_training.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "label": "controlled_synthetic_system_check_not_real_airline_result",
        "episodes": 2_000,
        "teacher_is_optimal": teacher.is_optimal,
        "teacher_objective": teacher.objective_value,
        "teacher_served_requests": assigned,
        "student_reward": student_reward,
        "student_weights": student.weights.tolist(),
        "next_requirement": "replace synthetic seats and requests with aligned T-100 seats and time-distributed DB1B demand",
    }, indent=2), encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
