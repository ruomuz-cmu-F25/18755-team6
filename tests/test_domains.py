from transnet.domains import LocalEdge, normalize_capacity
from transnet.domains import LocalObservation
from transnet.local_policy import LocalFeaturePolicy
from transnet.local_policy import LocalNeighborhoodQStudent
from transnet.tfl_domain import TfLTubeDomain
from transnet.freight_domain import FreightDomain
from transnet.evaluation import static_network_resilience
from transnet.airline_domain import AirlineDomainAdapter
from transnet.operational_resilience import Flight, PassengerRequest, SequentialFlightReroutingEnv
import pandas as pd


def test_domain_features_are_normalized_and_domain_neutral():
    edge = LocalEdge("e", "next", 1.2, -1, 0.5, 2.0, True)
    assert edge.features().tolist() == [1.0, 0.0, 0.5, 2.0, 1.0, 0.0]
    assert normalize_capacity(5, 10) == 0.5


def test_shared_policy_chooses_an_edge_without_domain_identifiers():
    observation = LocalObservation("any-a", "any-b", (LocalEdge("route", "any-b", 1, 0, 0, 1, True),))
    assert LocalFeaturePolicy().choose(observation) == "route"


def test_partial_information_masks_values_without_changing_actions():
    observation = LocalObservation("a", "b", (LocalEdge("route", "b", 1, 0.5, 0.4, 0.2, True, 1),))
    masked = observation.with_feature_mask((1, 2))
    assert masked.local_edges[0].edge_id == "route"
    assert masked.local_edges[0].features()[1:3].tolist() == [0.0, 0.0]


def test_static_domain_resets_disruptions_and_trains_shared_student():
    edges = pd.DataFrame([
        {"origin": "a", "destination": "b", "remaining_capacity_ratio": 1, "load_ratio": 0, "normalized_delay": 0, "normalized_cost": 0.1, "available": True},
        {"origin": "b", "destination": "c", "remaining_capacity_ratio": 1, "load_ratio": 0, "normalized_delay": 0, "normalized_cost": 0.1, "available": True},
    ])
    domain = TfLTubeDomain(edges, "a", "c")
    domain.apply_disruption(seed=1, failure_type="random", intensity=0.5)
    domain.reset()
    student = LocalNeighborhoodQStudent(seed=1)
    assert student.train_episode(domain) > 0
    assert FreightDomain(edges, "a", "c").reset().current_node == "a"


def test_network_resilience_is_reported_separately_from_policy_metrics():
    edges = pd.DataFrame([
        {"origin": "a", "destination": "b", "available": True},
        {"origin": "b", "destination": "c", "available": False},
    ])
    metrics = static_network_resilience(edges, baseline_edge_count=2)
    assert metrics.retained_edge_fraction == 0.5


def test_airline_observation_exposes_delay_and_explicit_service_status():
    environment = SequentialFlightReroutingEnv(
        [Flight("delayed", "A", "B", 60, 120, seats=2, delay_minutes=90)],
        [PassengerRequest("r", "A", "B", 0, passengers=2)],
    )
    domain = AirlineDomainAdapter(environment)
    observation = domain.reset()
    assert observation.local_edges[0].normalized_delay == 0.25
    _, _, done, info = domain.step("delayed")
    assert done
    assert info["served_passengers"] == 2


def test_airline_teacher_replans_from_the_student_visited_state():
    flights = [
        Flight("to_b", "A", "B", 60, 100, 2),
        Flight("to_c", "A", "C", 60, 100, 2),
        Flight("b_to_d", "B", "D", 150, 200, 2),
        Flight("c_to_d", "C", "D", 150, 200, 2),
    ]
    domain = AirlineDomainAdapter(SequentialFlightReroutingEnv(flights, [PassengerRequest("r", "A", "D", 0)]))
    domain.reset()
    domain.step("to_c")
    assert domain.teacher_next_action() == "c_to_d"


def test_airline_targeted_disruption_removes_multiple_central_airports():
    flights = [
        Flight("ab", "A", "B", 0, 30, 2),
        Flight("bc", "B", "C", 60, 90, 2),
        Flight("cd", "C", "D", 120, 150, 2),
    ]
    domain = AirlineDomainAdapter(SequentialFlightReroutingEnv(flights, [PassengerRequest("r", "A", "D", 0)]))
    domain.apply_disruption(seed=1, failure_type="targeted", intensity=0.5)
    assert domain.base_flights["ab"].cancelled
    assert domain.base_flights["cd"].cancelled


def test_static_targeted_disruption_uses_edge_centrality_not_row_order():
    edges = pd.DataFrame([
        {"origin": "A", "destination": "D", "remaining_capacity_ratio": 1, "load_ratio": 0, "normalized_delay": 0, "normalized_cost": 1, "available": True},
        {"origin": "A", "destination": "B", "remaining_capacity_ratio": 1, "load_ratio": 0, "normalized_delay": 0, "normalized_cost": 1, "available": True},
        {"origin": "B", "destination": "C", "remaining_capacity_ratio": 1, "load_ratio": 0, "normalized_delay": 0, "normalized_cost": 1, "available": True},
        {"origin": "C", "destination": "D", "remaining_capacity_ratio": 1, "load_ratio": 0, "normalized_delay": 0, "normalized_cost": 1, "available": True},
    ])
    domain = FreightDomain(edges, "A", "D")
    domain.apply_disruption(seed=1, failure_type="targeted", intensity=0.25)
    assert not domain.edges.loc[2, "available"]
