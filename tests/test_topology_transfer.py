import copy
import networkx as nx
import numpy as np
import pandas as pd
import pytest
torch = pytest.importorskip("torch")

from transnet.domains import LocalEdge, LocalObservation
from transnet.evaluation import static_network_resilience
from transnet.topology_transfer import (
    GraphRoutingPolicy, attack, make_network, observation, route,
)


def toy():
    return make_network("toy", nx.cycle_graph(8, create_using=nx.DiGraph).to_undirected().to_directed())


def test_od_splits_are_disjoint_and_nontrivial():
    n = toy()
    sets = [set(n.splits[key]) for key in ("train", "validation", "test")]
    assert all(sets)
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert all(n.distances[v][u] >= 2 for group in sets for u, v in group)


def test_zero_attack_preserves_graph_and_full_attack_is_empty():
    n = toy()
    assert set(attack(n, "node", "random", 0, 1)) == set(n.graph)
    assert len(attack(n, "node", "random", 1, 1)) == 0
    assert attack(n, "edge", "targeted", 1, 1).number_of_edges() == 0
    assert n.graph.number_of_edges() == 16


def test_remote_failures_are_hidden_and_two_hop_failures_only_visible_at_two_hops():
    n = toy()
    remote = n.graph.copy()
    remote.remove_edge("2", "3")
    for radius in (1, 2):
        before = observation(n, n.graph, "0", "4", {"0"}, radius)
        after = observation(n, remote, "0", "4", {"0"}, radius)
        assert torch.equal(before[0], after[0])
        assert torch.equal(before[1], after[1])
    near = n.graph.copy()
    near.remove_edge("1", "2")
    before = observation(n, n.graph, "0", "4", {"0"}, 1)
    after = observation(n, near, "0", "4", {"0"}, 1)
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert not torch.equal(observation(n, n.graph, "0", "4", {"0"}, 2)[1],
                           observation(n, near, "0", "4", {"0"}, 2)[1])


def test_prior_mask_removes_prior_from_every_observed_node():
    n = toy()
    data = observation(n, n.graph, "0", "4", {"0"}, 2, True)
    assert torch.count_nonzero(data[0][:, 2]) == 0


def test_message_policy_is_invariant_to_neighbor_row_order():
    n = toy()
    data = observation(n, n.graph, "0", "4", {"0"})
    torch.manual_seed(7)
    model = GraphRoutingPolicy()
    features, arcs, candidates, actions, visibility = data
    permutation = np.array([0] + list(reversed(range(1, len(features)))))
    inverse = np.argsort(permutation)
    permuted = (features[permutation], torch.tensor(inverse[arcs.numpy()]),
                torch.tensor(inverse[candidates.numpy()]), actions, visibility)
    assert torch.allclose(model(data), model(permuted), atol=1e-6)


def test_encoder_receives_training_gradients():
    n = toy()
    data = observation(n, n.graph, "0", "3", {"0"})
    torch.manual_seed(3)
    model = GraphRoutingPolicy()
    loss = torch.nn.functional.cross_entropy(model(data).unsqueeze(0), torch.tensor([0]))
    loss.backward()
    assert model.encoder.weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip_and_schema_guard(tmp_path):
    n = toy()
    data = observation(n, n.graph, "0", "4", {"0"})
    model = GraphRoutingPolicy()
    path = tmp_path / "policy.pt"
    model.save(path, {"train_domain": "toy"})
    recovered = GraphRoutingPolicy.load(path)
    assert torch.equal(model(data), recovered(data))
    torch.save({"schema": "old-schema"}, path)
    with pytest.raises(ValueError, match="schema"):
        GraphRoutingPolicy.load(path)


def test_teacher_uses_current_disrupted_graph_and_evaluation_does_not_learn():
    n = toy()
    graph = n.graph.copy()
    graph.remove_edges_from(list(graph.out_edges("0")))
    assert not route(None, n, graph, "0", "4", policy="teacher")[0]
    model = GraphRoutingPolicy()
    before = copy.deepcopy(model.state_dict())
    route(model, n, n.graph, "0", "4")
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())


def test_disconnected_nominal_regions_do_not_crash_local_route():
    graph = nx.DiGraph()
    graph.add_edges_from([("a", "b"), ("b", "c"), ("c", "a"), ("a", "x"), ("x", "y"), ("y", "x")])
    n = make_network("directed", graph)
    data = observation(n, graph, "x", "b", {"a", "x"})
    assert data is not None and torch.isfinite(data[0]).all()


def test_mask_applies_to_second_hop_as_well_as_first_hop():
    a = LocalEdge("a", "b", 1, .4, .5, .2, True)
    b = LocalEdge("b", "c", 1, .7, .9, .3, True)
    masked = LocalObservation("a", "c", (a,), 2, second_hop_edges=(b,)).with_feature_mask((1, 2))
    assert masked.local_edges[0].features()[1:3].tolist() == [0., 0.]
    assert masked.second_hop_edges[0].features()[1:3].tolist() == [0., 0.]


def test_static_robustness_keeps_isolated_original_nodes_in_denominator():
    edges = pd.DataFrame([
        {"origin": "A", "destination": "B", "available": True},
        {"origin": "B", "destination": "C", "available": False},
    ])
    result = static_network_resilience(edges, 2)
    assert result.largest_weak_component_fraction == pytest.approx(2 / 3)
    assert result.reachable_od_fraction == pytest.approx(1 / 6)


def test_static_route_fails_while_adaptive_global_route_can_recover():
    n = toy()
    graph = n.graph.copy()
    original_path = nx.shortest_path(n.graph, "0", "3")
    graph.remove_edge(original_path[0], original_path[1])
    assert not route(None, n, graph, "0", "3", policy="static_route")[0]
    assert route(None, n, graph, "0", "3", policy="teacher")[0]
