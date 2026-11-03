from __future__ import annotations

from dataclasses import replace

import numpy as np

from .domains import LocalEdge, LocalObservation
from .operational_resilience import SequentialFlightReroutingEnv


class AirlineDomainAdapter:
    """Expose the existing flight environment through the shared domain API."""
    def __init__(self, environment: SequentialFlightReroutingEnv, observation_radius: int = 1, feature_mask: tuple[int, ...] = ()) -> None:
        self.environment = environment
        self.base_flights = dict(environment.flights)
        self.observation_radius = observation_radius
        self.feature_mask = feature_mask

    def reset(self, seed: int | None = None) -> LocalObservation:
        self.environment.flights = dict(self.base_flights)
        self.environment.reset()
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
        reward, request_done, done = self.environment.step(action)
        served = float(request_done and action is not None and self.environment.current is not request)
        normalized_reward = reward / max(request.service_value, 1.0)
        return (None if done else self.current_observation()), normalized_reward, done, {"served_passengers": served * request.passengers, "requested_passengers": float(request_done) * request.passengers, "raw_reward": reward}

    def apply_disruption(self, seed: int, failure_type: str, intensity: float) -> None:
        if not 0.0 < intensity <= 1.0:
            raise ValueError("Disruption intensity must be in (0, 1].")
        flight_ids = list(self.base_flights)
        count = max(1, min(len(flight_ids), round(len(flight_ids) * intensity)))
        if failure_type == "random":
            selected = np.random.default_rng(seed).choice(flight_ids, size=count, replace=False)
        elif failure_type == "targeted":
            degree: dict[str, int] = {}
            for flight in self.base_flights.values():
                degree[flight.origin] = degree.get(flight.origin, 0) + 1
                degree[flight.destination] = degree.get(flight.destination, 0) + 1
            hubs = sorted(degree, key=degree.get, reverse=True)
            selected = [flight_id for flight_id, flight in self.base_flights.items() if flight.origin == hubs[0] or flight.destination == hubs[0]][:count]
        else:
            raise ValueError("failure_type must be 'random' or 'targeted'.")
        selected_ids = set(selected)
        self.base_flights = {
            flight_id: replace(flight, cancelled=flight.cancelled or flight_id in selected_ids)
            for flight_id, flight in self.base_flights.items()
        }

    def _observation(self) -> LocalObservation:
        request = self.environment.current
        if request is None:
            raise RuntimeError("No active passenger request.")
        actions = self.environment.available_actions()
        edges = tuple(LocalEdge(f.flight_id, f.destination, self.environment.remaining_seats[f.flight_id] / max(f.seats, 1), 1 - self.environment.remaining_seats[f.flight_id] / max(f.seats, 1), 0.0, (f.scheduled_arrival - self.environment.time) / 1440, True, float(f.destination == request.destination)) for f in actions)
        second_hop = ()
        if self.observation_radius == 2:
            visible = []
            for flight in actions:
                for candidate in self.environment.flights.values():
                    if candidate.cancelled or candidate.origin != flight.destination or candidate.scheduled_departure < flight.scheduled_arrival + self.environment.minimum_connection:
                        continue
                    remaining = self.environment.remaining_seats[candidate.flight_id]
                    if remaining >= request.passengers:
                        visible.append(LocalEdge(candidate.flight_id, candidate.destination, remaining / max(candidate.seats, 1), 1 - remaining / max(candidate.seats, 1), 0.0, (candidate.scheduled_arrival - flight.scheduled_arrival) / 1440, True, float(candidate.destination == request.destination)))
            second_hop = tuple(visible)
        return LocalObservation(self.environment.airport, request.destination, edges, self.observation_radius, (), second_hop)
