import sys
from pathlib import Path

import pandas as pd
import pytest

from transnet.edge_tables import normalize_edge_table
from transnet.generalization import ExperimentConfig, run_experiment
from transnet.local_policy import LocalGraphQStudent
from transnet.static_flow_domain import StaticFlowDomain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_freight_edges import build_freight_edges  # noqa: E402


def raw(rows):
    return pd.DataFrame([{"origin": o, "destination": d, "capacity": c, "load": 0.0, "cost": cost, "delay": 0.0, "available": True} for o, d, c, cost in rows])


def diamond():
    # a->b->d is cheap, a->c->d is expensive; both directions so the graph is strongly connected.
    rows = [("a", "b", 10, 1), ("b", "d", 10, 1), ("a", "c", 10, 5), ("c", "d", 10, 5)]
    return normalize_edge_table(raw(rows + [(d, o, c, cost) for o, d, c, cost in rows]))


def test_normalization_scales_a_typical_trip_to_one():
    edges = diamond()
    assert edges.normalized_cost.min() > 0
    assert 0.3 < edges.normalized_cost.max() < 3


def test_teacher_prefers_cheapest_route_and_distribution_is_soft():
    domain = StaticFlowDomain(diamond(), "a", "d")
    best = domain.teacher_next_action()
    assert domain.dst[int(best)] == "b"
    probabilities = domain.teacher_action_distribution()
    assert abs(sum(probabilities.values()) - 1) < 1e-9 and probabilities[best] > 0.5


def test_capacity_fills_and_blocks_later_requests():
    domain = StaticFlowDomain(diamond(), "a", "d", requests=[("a", "d")] * 3, flow_per_request=0.6)
    for _ in range(3):
        while domain.teacher_next_action() is not None:
            _, _, done, info = domain.step(domain.teacher_next_action())
            if info.get("request_done"):
                break
    # The cheap route saturates after two requests, so the third must take the expensive one.
    assert [record["cost"] for record in domain.records][0] < domain.records[-1]["cost"]


def test_delayed_information_wastes_a_step_on_a_silently_failed_edge():
    domain = StaticFlowDomain(diamond(), "a", "d", info_delay=1)
    cheap = domain.teacher_next_action()
    domain.available[int(cheap)] = False  # fails after the student's last snapshot
    observation, reward, done, info = domain.step(cheap)
    assert info["wasted"] == 1.0 and reward == -0.1 and not done
    assert observation.current_node == "a"


def test_soft_distillation_moves_student_toward_teacher():
    domain = StaticFlowDomain(diamond(), "a", "d")
    observation, student = domain.current_observation(), LocalGraphQStudent(seed=0)
    teacher = domain.teacher_action_distribution()
    best = max(teacher, key=teacher.get)
    before = student.value(observation, next(e for e in observation.local_edges if e.edge_id == best))
    for _ in range(50):
        student.distill(observation, teacher)
    after = student.value(observation, next(e for e in observation.local_edges if e.edge_id == best))
    assert after > before and student.choose(observation) == best


def test_freight_builder_rejects_regional_summary_without_origins():
    regional = pd.DataFrame({"Destination_Label": ["World"], "rate": [0.1]})
    with pytest.raises(ValueError, match="bilateral"):
        build_freight_edges(regional, "Origin_Label", "Destination_Label", "rate", "volume")


def test_cross_network_experiment_runs_and_marks_unseen_networks(tmp_path):
    ring = lambda prefix: normalize_edge_table(raw([(f"{prefix}{i}", f"{prefix}{(i + 1) % 6}", 10, 1) for i in range(6)] + [(f"{prefix}{(i + 1) % 6}", f"{prefix}{i}", 10, 1) for i in range(6)]))
    tables = {"airline": tmp_path / "a.csv", "tfl": tmp_path / "t.csv", "freight": tmp_path / "missing.csv"}
    ring("A").to_csv(tables["airline"], index=False)
    ring("T").to_csv(tables["tfl"], index=False)
    config = ExperimentConfig(train_domains=("airline",), episodes=4, validation_interval=2, evaluation_scenarios=1, requests_per_episode=2, edge_tables={k: str(v) for k, v in tables.items()})
    _, rows = run_experiment(config)
    splits = {(row["network"], row["split"]) for row in rows}
    assert splits == {("airline", "test"), ("tfl", "unseen_network")}
