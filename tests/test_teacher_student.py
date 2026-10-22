import networkx as nx

from transnet.teacher_student import LocalQStudent, teacher_path


def test_teacher_and_student_route_on_a_small_network():
    graph = nx.DiGraph()
    graph.add_edge("A", "B", capacity=10, mean_distance=100, mean_arrival_delay=0)
    graph.add_edge("B", "C", capacity=10, mean_distance=100, mean_arrival_delay=0)
    graph.add_edge("A", "C", capacity=1, mean_distance=1000, mean_arrival_delay=60)
    assert teacher_path(graph, "A", "C") == ["A", "B", "C"]
    student = LocalQStudent(seed=1)
    student.imitate(graph, [("A", "C")])
    student.train(graph, [("A", "C")], episodes=100)
    assert student.route(graph, "A", "C") == ["A", "B", "C"]
