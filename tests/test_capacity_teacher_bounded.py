import itertools
import random
import pytest
from transnet.operational_resilience import Flight, PassengerRequest, enumerate_itineraries, solve_global_teacher
from transnet.capacity_teacher_bounded import solve_capacity_conflicts


def test_bounded_teacher_matches_exhaustive_joint_assignments():
    for seed in range(25):
        rng = random.Random(seed)
        flights = []
        for i in range(15):
            u, v = rng.sample(['A', 'B', 'C', 'D'], 2)
            t = rng.randrange(0, 200)
            flights.append(Flight(str(i), u, v, t, t + 20, rng.randrange(1, 4)))
        requests = [PassengerRequest(str(i), 'A', 'D', 0, passengers=rng.randrange(1, 3)) for i in range(3)]
        options = [[None] + enumerate_itineraries(flights, r) for r in requests]
        best = 0.
        for choices in itertools.product(*options):
            used = {}
            for r, path in zip(requests, choices):
                if path is not None:
                    for f in path.flight_ids:
                        used[f] = used.get(f, 0) + r.passengers
            if all(used.get(f.flight_id, 0) <= f.seats for f in flights):
                best = max(best, sum(p.utility for p in choices if p is not None))
        result = solve_capacity_conflicts(flights, requests)
        assert result.is_optimal
        assert result.objective_value == pytest.approx(best)


def test_high_branching_conflict_does_not_enumerate_itineraries(monkeypatch):
    import transnet.operational_resilience as module
    def forbidden(*args, **kwargs):
        raise AssertionError('Exhaustive route materialization must not run')
    monkeypatch.setattr(module, 'enumerate_itineraries', forbidden)
    flights = [Flight(f'{j}-{i}', u, v, t, t + 10, 1)
               for j, (u, v, t) in enumerate([('A', 'B', 0), ('B', 'C', 50), ('C', 'D', 100)])
               for i in range(80)]
    requests = [PassengerRequest(str(i), 'A', 'D', 0) for i in range(2)]
    result = solve_global_teacher(flights, requests)
    assert result.is_optimal and result.objective_value == 1660


def test_search_limit_does_not_return_an_uncertified_teacher():
    flights = [Flight('f', 'A', 'B', 0, 10, 1)]
    requests = [PassengerRequest(str(i), 'A', 'B', 0) for i in range(2)]
    with pytest.raises(RuntimeError, match='limit'):
        solve_capacity_conflicts(flights, requests, max_nodes=0)
