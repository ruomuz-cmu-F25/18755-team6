"""Exact capacity-conflict search without enumerating all flight itineraries.

Individual optimal routes upper-bound each branch. An overloaded set of requests
cannot all keep that flight, so forbidding it for each member covers every
feasible solution. The first feasible best-bound node is globally optimal.
Limits raise an error; they never turn an incomplete search into a teacher label.
"""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count
from time import monotonic


def solve_capacity_conflicts(timetable, demand, minimum_connection=40, max_legs=3,
                             max_nodes=20000, max_frontier=4096, max_seconds=120.):
    from .operational_resilience import best_individual_itinerary, TeacherSolution
    started = monotonic()
    flights = {f.flight_id: f for f in timetable}
    outgoing = {}
    for flight in timetable:
        outgoing.setdefault(flight.origin, []).append(flight)

    @lru_cache(maxsize=4096)
    def individual(index, forbidden):
        options = {airport: [f for f in values if f.flight_id not in forbidden]
                   for airport, values in outgoing.items()}
        return best_individual_itinerary(options, demand[index], minimum_connection, max_legs)

    bans = (frozenset(),) * len(demand)
    routes = tuple(individual(i, bans[i]) for i in range(len(demand)))
    upper = sum(p.utility for p in routes if p is not None)
    serial = count()
    queue = [(-upper, next(serial), bans, routes)]
    seen = {bans}
    expanded = 0
    while queue:
        if expanded >= max_nodes or monotonic() - started > max_seconds:
            raise RuntimeError('Exact capacity teacher reached its search/time limit; no approximate label returned.')
        negative_bound, _, bans, routes = heappop(queue)
        expanded += 1
        occupants = {}
        conflict = None
        for i, route in enumerate(routes):
            if route is None:
                continue
            for flight_id in route.flight_ids:
                indices, used = occupants.get(flight_id, ((), 0))
                indices = indices + (i,)
                used += demand[i].passengers
                occupants[flight_id] = (indices, used)
                if used > flights[flight_id].seats:
                    conflict = (flight_id, indices)
                    break
            if conflict is not None:
                break
        if conflict is None:
            return TeacherSolution({r.request_id: p for r, p in zip(demand, routes)},
                                   float(-negative_bound), True,
                                   f'Exact capacity-conflict search certified optimum after {expanded} nodes.')
        flight_id, indices = conflict
        for index in indices:
            child_bans = list(bans)
            child_bans[index] = bans[index] | {flight_id}
            child_bans = tuple(child_bans)
            if child_bans in seen:
                continue
            if len(seen) >= max_nodes or len(queue) >= max_frontier:
                raise RuntimeError('Exact capacity teacher reached its bounded-memory search limit; no approximate label returned.')
            seen.add(child_bans)
            child = list(routes)
            child[index] = individual(index, child_bans[index])
            bound = sum(p.utility for p in child if p is not None)
            heappush(queue, (-bound, next(serial), child_bans, tuple(child)))
    raise RuntimeError('Exact capacity search ended without a certificate.')
