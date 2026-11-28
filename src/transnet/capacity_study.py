"""Paired airline capacity-shock study using the existing seat-proxy timetable.

T100 mean seats are proxies; rail capacity is deliberately not fabricated.
"""
from __future__ import annotations
from dataclasses import replace
import random
import json
import hashlib
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
from .airline_domain import AirlineDomainAdapter, REJECT_ACTION
from .local_policy import LocalGraphQStudent, LocalNeighborhoodQStudent
from .operational_resilience import SequentialFlightReroutingEnv, best_individual_itinerary

VARIANTS = {
    "mlp_guided_2hop": ("mlp", 2, (), True),
    "gnn_guided_2hop": ("gnn", 2, (), True),
    "gnn_rl_2hop": ("gnn", 2, (), False),
    "gnn_guided_1hop": ("gnn", 1, (), True),
    "gnn_capacity_masked": ("gnn", 2, (0, 1), True),
}
SCHEMA = "airline-capacity-study-v2-end-to-end"


def capacity_shock(flights, loss, affected_fraction, seed):
    if not 0 <= loss <= 1 or not 0 <= affected_fraction <= 1:
        raise ValueError("Capacity losses/fractions must lie in [0,1]")
    routes = sorted({(f.origin, f.destination) for f in flights if not f.cancelled})
    chosen = set(random.Random(seed).sample(routes, int(affected_fraction * len(routes))))
    return [replace(f, seats=int(np.floor(f.seats * (1-loss))),
                    nominal_seats=f.nominal_seats if f.nominal_seats is not None else f.seats)
            if not f.cancelled and (f.origin, f.destination) in chosen else f for f in flights]


def new_student(variant, seed):
    architecture, _, _, _ = VARIANTS[variant]
    cls = LocalGraphQStudent if architecture == "gnn" else LocalNeighborhoodQStudent
    return cls(seed=seed, alpha=.001, hidden_size=61 if architecture == "mlp" else 24)


def finite_student(student):
    names = ("encoder", "message", "output") if isinstance(student, LocalGraphQStudent) else ("hidden", "output")
    return all(np.isfinite(getattr(student, name)).all() for name in names)


@lru_cache(maxsize=8)
def nominal_routes(flights, demand):
    outgoing = {}
    for flight in flights:
        outgoing.setdefault(flight.origin, []).append(flight)
    result = {}
    for request in demand:
        best = best_individual_itinerary(outgoing, request, allow_unprofitable=True)
        result[request.request_id] = best.flight_ids if best is not None else ()
    return result


def run_episode(flights, demand, variant, student=None, training=False, epsilon=0., static_flights=None):
    if not demand:
        raise ValueError("An empty demand batch is not an evaluation episode")
    _, radius, mask, guided = VARIANTS.get(variant, ("baseline", 2, (), False))
    environment = SequentialFlightReroutingEnv(flights, demand)
    adapter = AirlineDomainAdapter(environment, radius, mask, include_reject=variant in VARIANTS)
    observation = adapter.reset()
    served, requested, utility, steps = 0., 0., 0., 0
    blocked_decisions, blocked_requests = 0, set()
    nominal = {}
    if variant == "static_route":
        if static_flights is None:
            raise ValueError("Static routing requires the nominal timetable")
        nominal = nominal_routes(tuple(static_flights), tuple(demand))
    started = time.perf_counter()
    # Each request can visit an airport only once. Bound the full batch, not
    # an arbitrary 32 actions that silently drops later passenger requests.
    airports = {u for f in flights for u in (f.origin, f.destination)}
    limit = len(demand) * (len(airports) + 1)
    while observation is not None:
        if steps >= limit:
            raise RuntimeError("Full demand batch was not completed within its finite route bound")
        earliest = environment.time + (environment.minimum_connection if environment.held_flights else 0)
        blocked = len(environment.held_flights) < environment.max_legs and any(
            not flight.cancelled and flight.scheduled_departure >= earliest
            and flight.destination not in environment.visited
            and environment.remaining_seats[flight.flight_id] < environment.current.passengers
            for flight in environment.outgoing.get(environment.airport, ()))
        if blocked:
            blocked_decisions += 1
            blocked_requests.add(environment.current.request_id)
        if training and guided:
            action = adapter.teacher_next_action()
            student.imitate(observation, action if action is not None else REJECT_ACTION, weight=.2)
        if variant == "two_hop_greedy":
            # Same radius as the main student. Check direct or two-flight
            # continuations using currently visible residual seats and times.
            best, action = 0., None
            for first in observation.local_edges:
                flight = environment.flights[first.edge_id]
                if flight.destination == environment.current.destination:
                    arrival, legs = flight.scheduled_arrival, 1
                else:
                    continuations = [f.scheduled_arrival for f in adapter.outgoing.get(flight.destination, ())
                        if not f.cancelled and f.destination == environment.current.destination
                        and f.scheduled_departure >= flight.scheduled_arrival + environment.minimum_connection
                        and environment.remaining_seats[f.flight_id] >= environment.current.passengers]
                    if not continuations or len(environment.held_flights) + 2 > environment.max_legs:
                        continue
                    arrival, legs = min(continuations), 2
                quality = environment.current.service_value - (arrival - environment.time) - 30 * (len(environment.held_flights) + legs - 1)
                if quality > best:
                    best, action = quality, first.edge_id
            if action is None and best == 0.:
                # No profitable visible completion: a transparent local
                # fallback keeps three-leg tasks comparable without an oracle.
                options = [e for e in observation.local_edges
                           if e.normalized_cost * 1440 < environment.current.service_value]
                action = min(options, key=lambda e: (e.normalized_cost, e.edge_id)).edge_id if options else None
        elif variant == "greedy":
            candidates = [e for e in observation.local_edges if e.destination_progress > 0] or list(observation.local_edges)
            action = min(candidates, key=lambda e: (e.normalized_cost, e.normalized_delay, e.edge_id)).edge_id if candidates else None
        elif variant == "static_route":
            path = nominal[environment.current.request_id]
            index = len(environment.held_flights)
            action = path[index] if index < len(path) and path[index] in adapter.available_actions() else None
        else:
            if training:
                action = student.choose(observation, epsilon)
            else:
                # Evaluation must not depend on how many earlier chunks were
                # skipped on resume. Resolve ties deterministically, without RNG.
                edge = max(observation.local_edges, key=lambda item: student.value(observation, item), default=None)
                action = edge.edge_id if edge is not None else None
        next_observation, reward, done, info = adapter.step(action)
        if training and action is not None:
            student.update(observation, action, reward, next_observation, done)
        utility += info["raw_reward"]
        served += info["served_passengers"]
        requested += info["requested_passengers"]
        observation = next_observation
        steps += 1
        if training and not finite_student(student):
            raise RuntimeError("Non-finite operational policy weights; abort rather than report partial training")
    expected = sum(r.passengers for r in demand)
    if requested != expected or environment.current is not None:
        raise RuntimeError("Demand denominator mismatch")
    return {"service_rate": served / requested, "served_passengers": served,
            "requested_passengers": requested, "utility": utility,
            "seconds": time.perf_counter() - started, "decisions": steps,
            "seat_capacity": sum(f.seats for f in flights if not f.cancelled),
            "capacity_blocked_decisions": blocked_decisions,
            "requests_with_capacity_blocks": len(blocked_requests),
            "booked_seat_legs": sum(f.seats-environment.remaining_seats[f.flight_id] for f in flights if not f.cancelled)}


def save_student(student, path, variant, seed):
    names = ("encoder", "message", "output") if isinstance(student, LocalGraphQStudent) else ("hidden", "output")
    np.savez(path, schema=SCHEMA, variant=variant, seed=seed,
             **{name: getattr(student, name) for name in names})


def load_student(path, variant, seed):
    model = new_student(variant, seed)
    with np.load(path, allow_pickle=False) as payload:
        if str(payload["schema"]) != SCHEMA or str(payload["variant"]) != variant or int(payload["seed"]) != seed:
            raise ValueError("Incompatible operational checkpoint schema")
        names = ("encoder", "message", "output") if isinstance(model, LocalGraphQStudent) else ("hidden", "output")
        for name in names:
            if payload[name].shape != getattr(model, name).shape:
                raise ValueError("Operational checkpoint tensor shape mismatch")
            setattr(model, name, payload[name].copy())
    return model


def save_student_atomic(student, path, variant, seed):
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.npz")
    save_student(student, temporary, variant, seed)
    temporary.replace(path)


def save_training_state(folder, student, variant, seed, episode, best, history, scenario_sha256):
    folder = Path(folder)
    # Alternate slots so an interruption cannot overwrite the currently
    # referenced state before its new metadata is published.
    state_path = folder / "resume_state.json"
    previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    slot = 1 if previous.get("checkpoint") == "resume_0.npz" else 0
    checkpoint = folder / f"resume_{slot}.npz"
    save_student_atomic(student, checkpoint, variant, seed)
    record = dict(episode=episode, best=best if np.isfinite(best) else None,
        history=history, scenario_sha256=scenario_sha256, checkpoint=checkpoint.name,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        policy_rng=student.rng.bit_generator.state)
    temporary = folder / "resume_state.tmp"
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(folder / "resume_state.json")


def restore_training_state(folder, variant, seed, scenario_sha256):
    folder = Path(folder)
    path = folder / "resume_state.json"
    if not path.exists():
        return new_student(variant, seed), 0, -float("inf"), []
    state = json.loads(path.read_text(encoding="utf-8"))
    checkpoint = folder / state["checkpoint"]
    if state["scenario_sha256"] != scenario_sha256 or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != state["checkpoint_sha256"]:
        raise ValueError("Resume scenario/checkpoint mismatch; preserve files and use a fresh run")
    model = load_student(checkpoint, variant, seed)
    model.rng.bit_generator.state = state["policy_rng"]
    best = state["best"] if state["best"] is not None else -float("inf")
    return model, int(state["episode"]), best, state["history"]
