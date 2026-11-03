"""Flight-level operational resilience primitives.

The teacher is globally optimal only for the explicitly modelled finite-horizon
assignment problem: a fixed disrupted timetable, enumerated feasible itineraries,
fixed seat capacities, and the stated passenger-utility objective.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count
from math import inf
from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class Flight:
    flight_id: str
    origin: str
    destination: str
    scheduled_departure: int
    scheduled_arrival: int
    seats: int
    tail_number: str | None = None
    cancelled: bool = False
    delay_minutes: int = 0


@dataclass(frozen=True)
class PassengerRequest:
    request_id: str
    origin: str
    destination: str
    earliest_departure: int
    passengers: int = 1
    service_value: float = 1_000.0


@dataclass(frozen=True)
class Itinerary:
    request_id: str
    flight_ids: tuple[str, ...]
    arrival_time: int
    utility: float


@dataclass(frozen=True)
class TeacherSolution:
    assignments: dict[str, Itinerary | None]
    objective_value: float
    is_optimal: bool
    solver_message: str


def propagate_tail_delays(
    flights: Iterable[Flight],
    initial_departure_delays: dict[str, int] | None = None,
    minimum_turnaround: int = 45,
) -> list[Flight]:
    """Propagate delay through each aircraft tail's chronological rotations.

    Cancelled flights are excluded from tail continuity. This is a deterministic
    rotation model, not a complete aircraft-position recovery optimizer.
    """
    delays = initial_departure_delays or {}
    by_tail: dict[str, list[Flight]] = {}
    no_tail: list[Flight] = []
    for flight in flights:
        if flight.tail_number and not flight.cancelled:
            by_tail.setdefault(flight.tail_number, []).append(flight)
        else:
            no_tail.append(flight)
    adjusted: list[Flight] = []
    for flight in no_tail:
        added_delay = max(0, delays.get(flight.flight_id, 0))
        adjusted.append(replace(
            flight,
            scheduled_departure=flight.scheduled_departure + added_delay,
            scheduled_arrival=flight.scheduled_arrival + added_delay,
            delay_minutes=flight.delay_minutes + added_delay,
        ))
    for rotations in by_tail.values():
        previous_arrival: int | None = None
        for flight in sorted(rotations, key=lambda item: item.scheduled_departure):
            departure = flight.scheduled_departure + max(0, delays.get(flight.flight_id, 0))
            if previous_arrival is not None:
                departure = max(departure, previous_arrival + minimum_turnaround)
            duration = flight.scheduled_arrival - flight.scheduled_departure
            arrival = departure + duration
            adjusted.append(replace(
                flight,
                scheduled_departure=departure,
                scheduled_arrival=arrival,
                delay_minutes=flight.delay_minutes + departure - flight.scheduled_departure,
            ))
            previous_arrival = arrival
    return sorted(adjusted, key=lambda item: (item.scheduled_departure, item.flight_id))


def apply_airport_failure(flights: Iterable[Flight], failed_airports: set[str]) -> list[Flight]:
    """Cancel timetable flights that depart from or arrive at a failed airport."""
    return [replace(flight, cancelled=flight.cancelled or flight.origin in failed_airports or flight.destination in failed_airports) for flight in flights]


def apply_route_failure(flights: Iterable[Flight], failed_routes: set[tuple[str, str]]) -> list[Flight]:
    """Cancel every scheduled flight on an independently failed directed route."""
    return [replace(flight, cancelled=flight.cancelled or (flight.origin, flight.destination) in failed_routes) for flight in flights]


def recover_disrupted_schedule(
    flights: Iterable[Flight],
    departure_slots_per_hour: int = 30,
    maximum_recovery_delay: int = 240,
    minimum_turnaround: int = 45,
) -> list[Flight]:
    """Apply a deterministic airport-slot and tail-feasibility recovery policy.

    Flights competing for an origin-hour departure slot are held to the next
    available hour; flights exceeding the delay limit are cancelled.  A final
    tail propagation pass enforces aircraft temporal continuity.  This is a
    simplified operational recovery controller, not a crew/aircraft optimizer.
    """
    if departure_slots_per_hour < 1:
        raise ValueError("departure_slots_per_hour must be positive.")
    occupied: dict[tuple[str, int], int] = {}
    recovered: list[Flight] = []
    for flight in sorted(flights, key=lambda item: (item.scheduled_departure, item.flight_id)):
        if flight.cancelled:
            recovered.append(flight)
            continue
        departure = flight.scheduled_departure
        while occupied.get((flight.origin, departure // 60), 0) >= departure_slots_per_hour:
            departure = (departure // 60 + 1) * 60
        delay = departure - flight.scheduled_departure
        if delay > maximum_recovery_delay:
            recovered.append(replace(flight, cancelled=True))
            continue
        occupied[(flight.origin, departure // 60)] = occupied.get((flight.origin, departure // 60), 0) + 1
        recovered.append(replace(
            flight,
            scheduled_departure=departure,
            scheduled_arrival=flight.scheduled_arrival + delay,
            delay_minutes=flight.delay_minutes + delay,
        ))
    return propagate_tail_delays(recovered, minimum_turnaround=minimum_turnaround)


def enumerate_itineraries(
    flights: Iterable[Flight],
    request: PassengerRequest,
    minimum_connection: int = 40,
    max_legs: int = 3,
) -> list[Itinerary]:
    """Enumerate time-feasible, loop-free itineraries for one disrupted request."""
    available = [flight for flight in flights if not flight.cancelled and flight.seats >= request.passengers]
    outgoing: dict[str, list[Flight]] = {}
    for flight in available:
        outgoing.setdefault(flight.origin, []).append(flight)
    for options in outgoing.values():
        options.sort(key=lambda flight: (flight.scheduled_departure, flight.flight_id))
    candidates: list[Itinerary] = []

    def visit(airport: str, earliest: int, path: tuple[Flight, ...], visited: set[str]) -> None:
        if len(path) >= max_legs:
            return
        for flight in outgoing.get(airport, []):
            if flight.scheduled_departure < earliest or flight.destination in visited:
                continue
            extended = (*path, flight)
            if flight.destination == request.destination:
                travel_minutes = flight.scheduled_arrival - request.earliest_departure
                utility = request.service_value - travel_minutes - 30 * (len(extended) - 1)
                candidates.append(Itinerary(request.request_id, tuple(item.flight_id for item in extended), flight.scheduled_arrival, utility))
            else:
                visit(flight.destination, flight.scheduled_arrival + minimum_connection, extended, visited | {flight.destination})

    visit(request.origin, request.earliest_departure, (), {request.origin})
    return candidates


def solve_global_teacher(
    flights: Iterable[Flight],
    requests: Iterable[PassengerRequest],
    minimum_connection: int = 40,
    max_legs: int = 3,
) -> TeacherSolution:
    """Solve the defined multi-request seat-constrained assignment problem exactly."""
    timetable = list(flights)
    demand = list(requests)
    flight_by_id = {flight.flight_id: flight for flight in timetable}
    candidates = [itinerary for request in demand for itinerary in enumerate_itineraries(timetable, request, minimum_connection, max_legs)]
    assignments = {request.request_id: None for request in demand}
    if not candidates:
        return TeacherSolution(assignments, 0.0, True, "No feasible itineraries.")
    request_index = {request.request_id: index for index, request in enumerate(demand)}
    flight_index = {flight_id: index for index, flight_id in enumerate(flight_by_id)}
    request_by_id = {request.request_id: request for request in demand}
    rows = len(demand) + len(flight_by_id)
    matrix = lil_matrix((rows, len(candidates)), dtype=float)
    upper = np.full(rows, inf)
    upper[:len(demand)] = 1
    for column, itinerary in enumerate(candidates):
        matrix[request_index[itinerary.request_id], column] = 1
        passenger_count = request_by_id[itinerary.request_id].passengers
        for flight_id in itinerary.flight_ids:
            matrix[len(demand) + flight_index[flight_id], column] = passenger_count
    for flight_id, index in flight_index.items():
        upper[len(demand) + index] = flight_by_id[flight_id].seats
    result = milp(
        c=-np.array([itinerary.utility for itinerary in candidates]),
        integrality=np.ones(len(candidates)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix.tocsr(), -inf, upper),
        options={"disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Teacher optimization failed: {result.message}")
    for itinerary, chosen in zip(candidates, result.x):
        if chosen > 0.5:
            assignments[itinerary.request_id] = itinerary
    return TeacherSolution(assignments, -float(result.fun), result.status == 0, str(result.message))


class OperationalReroutingEnv:
    """Sequential, capacity-aware environment for multi-episode local-policy RL.

    Each action selects one feasible itinerary for the current request, or `None`
    to leave it unserved. The observation intentionally exposes only the current
    request and its locally enumerated options; it never includes future requests.
    """

    def __init__(self, flights: Iterable[Flight], requests: Iterable[PassengerRequest], minimum_connection: int = 40, max_legs: int = 3) -> None:
        self.base_flights = list(flights)
        self.requests = list(requests)
        self.minimum_connection = minimum_connection
        self.max_legs = max_legs
        self.remaining_seats: dict[str, int] = {}
        self.position = 0

    def reset(self, order: list[int] | None = None) -> None:
        self.remaining_seats = {flight.flight_id: flight.seats for flight in self.base_flights}
        if order is not None:
            self.requests = [self.requests[index] for index in order]
        self.position = 0

    def options(self) -> list[Itinerary]:
        if self.position >= len(self.requests):
            return []
        residual = [replace(flight, seats=self.remaining_seats[flight.flight_id]) for flight in self.base_flights]
        return enumerate_itineraries(residual, self.requests[self.position], self.minimum_connection, self.max_legs)

    def step(self, itinerary: Itinerary | None) -> tuple[float, bool]:
        if self.position >= len(self.requests):
            raise RuntimeError("Episode is complete.")
        request = self.requests[self.position]
        reward = 0.0
        if itinerary is not None:
            if itinerary.request_id != request.request_id or itinerary not in self.options():
                raise ValueError("Action is not feasible in the current state.")
            for flight_id in itinerary.flight_ids:
                self.remaining_seats[flight_id] -= request.passengers
            reward = itinerary.utility
        self.position += 1
        return reward, self.position == len(self.requests)


class SequentialFlightReroutingEnv:
    """Local-observation, multi-request environment for operational RL.

    The agent selects one currently departing flight at a time. Seats are held
    during an attempted itinerary and released if that passenger cannot reach
    the destination. Future requests and non-local flight options are hidden.
    """

    def __init__(self, flights: Iterable[Flight], requests: Iterable[PassengerRequest], minimum_connection: int = 40) -> None:
        self.flights = {flight.flight_id: flight for flight in flights}
        self.requests = list(requests)
        self.minimum_connection = minimum_connection
        self.remaining_seats: dict[str, int] = {}
        self.request_position = 0
        self.current: PassengerRequest | None = None
        self.airport = ""
        self.time = 0
        self.visited: set[str] = set()
        self.held_flights: list[str] = []
        self.last_request_served = False

    def reset(self, order: list[int] | None = None) -> None:
        if order is not None:
            self.requests = [self.requests[index] for index in order]
        self.remaining_seats = {flight_id: flight.seats for flight_id, flight in self.flights.items()}
        self.request_position = 0
        self.current = None
        self.last_request_served = False
        self._start_next_request()

    def _start_next_request(self) -> None:
        if self.request_position >= len(self.requests):
            self.current = None
            return
        self.current = self.requests[self.request_position]
        self.airport = self.current.origin
        self.time = self.current.earliest_departure
        self.visited = {self.airport}
        self.held_flights = []

    def available_actions(self) -> list[Flight]:
        if self.current is None:
            return []
        earliest = self.time if not self.held_flights else self.time + self.minimum_connection
        return sorted(
            [
                flight for flight in self.flights.values()
                if not flight.cancelled and flight.origin == self.airport and flight.scheduled_departure >= earliest
                and flight.destination not in self.visited and self.remaining_seats[flight.flight_id] >= self.current.passengers
            ],
            key=lambda flight: (flight.scheduled_departure, flight.flight_id),
        )

    def step(self, flight_id: str | None) -> tuple[float, bool, bool]:
        """Apply a local flight action and return reward, request_done, episode_done."""
        if self.current is None:
            raise RuntimeError("Episode is complete.")
        if flight_id is None:
            for held_flight in self.held_flights:
                self.remaining_seats[held_flight] += self.current.passengers
            self.request_position += 1
            self.last_request_served = False
            self._start_next_request()
            return 0.0, True, self.current is None
        options = {flight.flight_id: flight for flight in self.available_actions()}
        if flight_id not in options:
            raise ValueError("Action is not locally feasible.")
        flight = options[flight_id]
        self.remaining_seats[flight_id] -= self.current.passengers
        self.held_flights.append(flight_id)
        wait_and_fly = flight.scheduled_arrival - self.time
        self.airport, self.time = flight.destination, flight.scheduled_arrival
        self.visited.add(self.airport)
        if self.airport == self.current.destination:
            reward = self.current.service_value - wait_and_fly - 30 * (len(self.held_flights) - 1)
            self.request_position += 1
            self.last_request_served = True
            self._start_next_request()
            return reward, True, self.current is None
        self.last_request_served = False
        return -float(wait_and_fly), False, False


class LocalLinearQStudent:
    """Feature-based Q learner with no airport IDs or global-state access."""

    def __init__(self, alpha: float = 0.02, discount: float = 0.95, seed: int = 42) -> None:
        self.alpha = alpha
        self.discount = discount
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros(5, dtype=float)

    @staticmethod
    def features(environment: SequentialFlightReroutingEnv, flight: Flight) -> np.ndarray:
        request = environment.current
        if request is None:
            raise RuntimeError("No active request.")
        wait = max(0, flight.scheduled_departure - environment.time)
        duration = flight.scheduled_arrival - flight.scheduled_departure
        seat_fraction = environment.remaining_seats[flight.flight_id] / max(flight.seats, 1)
        return np.array([
            1.0,
            -wait / 360.0,
            -duration / 600.0,
            float(flight.destination == request.destination),
            seat_fraction,
        ])

    def choose(self, environment: SequentialFlightReroutingEnv, epsilon: float = 0.0) -> str | None:
        actions = environment.available_actions()
        if not actions:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice([flight.flight_id for flight in actions]))
        scores = np.array([self.weights @ self.features(environment, flight) for flight in actions])
        return actions[int(self.rng.choice(np.flatnonzero(scores == scores.max())))].flight_id

    def train(self, environment: SequentialFlightReroutingEnv, episodes: int = 1_000) -> None:
        base_order = list(range(len(environment.requests)))
        for episode in range(episodes):
            order = list(self.rng.permutation(base_order))
            environment.reset(order)
            epsilon = max(0.03, 0.3 * (1 - episode / max(episodes, 1)))
            while environment.current is not None:
                action = self.choose(environment, epsilon)
                if action is None:
                    environment.step(None)
                    continue
                flight = environment.flights[action]
                features = self.features(environment, flight)
                prediction = self.weights @ features
                reward, request_done, episode_done = environment.step(action)
                future = 0.0
                if not request_done and not episode_done:
                    future_actions = environment.available_actions()
                    future = max((self.weights @ self.features(environment, candidate) for candidate in future_actions), default=0.0)
                self.weights += self.alpha * (reward + self.discount * future - prediction) * features

    def evaluate(self, environment: SequentialFlightReroutingEnv) -> float:
        environment.reset()
        total_reward = 0.0
        while environment.current is not None:
            action = self.choose(environment)
            reward, _, _ = environment.step(action)
            total_reward += reward
        return total_reward
