from __future__ import annotations

from dataclasses import replace

import numpy as np

from .domains import LocalEdge, LocalObservation
from .decision_contract import ActionKind

REJECT_ACTION = "__reject_request__"
from .operational_resilience import SequentialFlightReroutingEnv


class AirlineDomainAdapter:
    """Expose the existing flight environment through the shared domain API."""
    def __init__(self, environment: SequentialFlightReroutingEnv, observation_radius: int = 1, feature_mask: tuple[int, ...] = (), include_reject: bool = False) -> None:
        self.environment = environment
        self.base_flights = dict(environment.flights)
        self.outgoing = {}
        for flight in environment.flights.values():
            self.outgoing.setdefault(flight.origin, []).append(flight)
        self.observation_radius = observation_radius
        self.feature_mask = feature_mask
        self.include_reject = include_reject

    def reset(self, seed: int | None = None) -> LocalObservation:
        self.environment.flights = dict(self.base_flights)
        self.environment.reset()
        self.outgoing = self.environment.outgoing
        return self.current_observation()

    def available_actions(self) -> tuple[str, ...]:
        return tuple(f.flight_id for f in self.environment.available_actions())

    def current_observation(self) -> LocalObservation:
        observation = self._observation()
        return observation.with_feature_mask(self.feature_mask) if self.feature_mask else observation

    def step(self, action: str | None):
        request = self.environment.current
        if request is None:
            raise RuntimeError("Episode is complete.")
        reward, request_done, done = self.environment.step(None if action == REJECT_ACTION else action)
        served = float(self.environment.last_request_served)
        normalized_reward = reward / max(request.service_value, 1.0)
        return (None if done else self.current_observation()), normalized_reward, done, {"served_passengers": served * request.passengers, "requested_passengers": float(request_done) * request.passengers, "raw_reward": reward}

    def apply_disruption(self, seed: int, failure_type: str, intensity: float) -> None:
        if not 0.0 < intensity <= 1.0:
            raise ValueError("Disruption intensity must be in (0, 1].")
        active = [flight for flight in self.base_flights.values() if not flight.cancelled]
        airports = sorted({airport for flight in active for airport in (flight.origin, flight.destination)})
        count = max(1, min(len(airports), round(len(airports) * intensity)))
        if failure_type == "random":
            selected_airports = set(np.random.default_rng(seed).choice(airports, size=count, replace=False))
        elif failure_type == "targeted":
            import networkx as nx
            graph = nx.DiGraph()
            graph.add_edges_from((flight.origin, flight.destination) for flight in active)
            centrality = nx.betweenness_centrality(graph, normalized=True)
            selected_airports = set(sorted(centrality, key=centrality.get, reverse=True)[:count])
        else:
            raise ValueError("failure_type must be 'random' or 'targeted'.")
        self.base_flights = {
            flight_id: replace(flight, cancelled=flight.cancelled or flight.origin in selected_airports or flight.destination in selected_airports)
            for flight_id, flight in self.base_flights.items()
        }

    def teacher_next_action(self) -> str | None:
        """Return a globally informed next action for the student's current state."""
        request = self.environment.current
        if request is None:
            return None
        # Earliest-arrival dynamic programming is exact for one request with
        # a leg bound and waiting allowed. Avoid a fresh MILP at every step;
        # the evaluation teacher still solves the joint capacity MILP.
        environment = self.environment
        remaining = environment.max_legs - len(environment.held_flights)
        states = {environment.airport: (environment.time, None)}
        best_utility, best_action = 0., None
        for leg in range(1, remaining + 1):
            following = {}
            for airport, (arrival, first) in states.items():
                earliest = arrival + (environment.minimum_connection
                    if leg > 1 or environment.held_flights else 0)
                for flight in self.outgoing.get(airport, ()):
                    if (flight.cancelled or flight.scheduled_departure < earliest
                        or environment.remaining_seats[flight.flight_id] < request.passengers
                        or (flight.destination in environment.visited and flight.destination != request.destination)):
                        continue
                    action = first if first is not None else flight.flight_id
                    if flight.destination == request.destination:
                        utility = request.service_value - (flight.scheduled_arrival - environment.time) - 30 * (len(environment.held_flights) + leg - 1)
                        if utility > best_utility:
                            best_utility, best_action = utility, action
                    elif flight.destination not in following or flight.scheduled_arrival < following[flight.destination][0]:
                        following[flight.destination] = (flight.scheduled_arrival, action)
            states = following
        return best_action

    def _observation(self) -> LocalObservation:
        request = self.environment.current
        if request is None:
            raise RuntimeError("No active passenger request.")
        actions = self.environment.available_actions()
        edges = tuple(LocalEdge(f.flight_id, f.destination, self.environment.remaining_seats[f.flight_id] / max(f.nominal_seats if f.nominal_seats is not None else f.seats, 1), 1 - self.environment.remaining_seats[f.flight_id] / max(f.nominal_seats if f.nominal_seats is not None else f.seats, 1), min(f.delay_minutes / 360, 1.0), (f.scheduled_arrival - self.environment.time) / 1440, True, float(f.destination == request.destination)) for f in actions)
        if self.include_reject:
            edges += (LocalEdge(REJECT_ACTION, self.environment.airport, 0., 0., 0., 0.,
                                True, -1., ActionKind.REJECT),)
        second_hop = ()
        if self.observation_radius == 2 and len(self.environment.held_flights) < self.environment.max_legs - 1:
            visible = []
            for flight in actions:
                for candidate in self.outgoing.get(flight.destination, ()):
                    if candidate.cancelled or candidate.scheduled_departure < flight.scheduled_arrival + self.environment.minimum_connection:
                        continue
                    remaining = self.environment.remaining_seats[candidate.flight_id]
                    if remaining >= request.passengers:
                        visible.append(LocalEdge(candidate.flight_id, candidate.destination, remaining / max(candidate.nominal_seats if candidate.nominal_seats is not None else candidate.seats, 1), 1 - remaining / max(candidate.nominal_seats if candidate.nominal_seats is not None else candidate.seats, 1), min(candidate.delay_minutes / 360, 1.0), (candidate.scheduled_arrival - flight.scheduled_arrival) / 1440, True, float(candidate.destination == request.destination)))
            second_hop = tuple(visible)
        return LocalObservation(self.environment.airport, request.destination, edges, self.observation_radius, (), second_hop)
