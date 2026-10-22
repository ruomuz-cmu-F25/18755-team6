import networkx as nx

from transnet.disruptions import random_node_removal, targeted_node_removal
from transnet.recovery import restore_nodes


def test_targeted_removal_and_recovery_preserve_baseline():
    graph = nx.DiGraph()
    graph.add_edge("A", "B", capacity=5)
    graph.add_edge("B", "C", capacity=5)
    graph.add_edge("C", "D", capacity=5)
    disrupted, removed = targeted_node_removal(graph, 0.25, ["B", "C", "A", "D"])
    assert removed == ["B"]
    assert "B" not in disrupted
    recovered = restore_nodes(graph, disrupted, removed, "centrality", seed=1)
    assert set(recovered.edges) == set(graph.edges)
    assert set(graph.nodes) == {"A", "B", "C", "D"}


def test_random_removal_is_seedable():
    graph = nx.complete_graph(10, create_using=nx.DiGraph)
    first, first_removed = random_node_removal(graph, 0.1, seed=7)
    second, second_removed = random_node_removal(graph, 0.1, seed=7)
    assert first_removed == second_removed
    assert set(first) == set(second)
