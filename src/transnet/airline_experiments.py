"""Real BTS-based daily airline episodes for formal resilience experiments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import networkx as nx
import pandas as pd

from .schedule_clock import align_schedule_clock
from .operational_resilience import Flight, PassengerRequest, apply_airport_failure, apply_route_failure, propagate_tail_delays, recover_disrupted_schedule


def _minutes(value: object) -> int | None:
    if pd.isna(value):
        return None
    hour, minute = divmod(int(value), 100)
    return hour * 60 + minute if hour < 24 and minute < 60 else None


@dataclass(frozen=True)
class AirlineScenario:
    date: str
    seed: int
    failure_type: str
    failure_fraction: float
    initial_delay_minutes: int
    failure_scope: str = "vertex"


class BTSOperationalData:
    """Loads actual quarterly BTS schedule, route-seat proxy, and DB1B demand."""

    def __init__(self, root: str | Path = "data") -> None:
        self.root = Path(root)
        self.capacity = pd.read_csv(self.root / "processed/2025_q2/t100_route_capacity.csv")[["ORIGIN", "DEST", "mean_seats_per_flight"]]
        self.demand = self._load_demand()
        self.schedule = self._load_schedule()
        self._daily_cache: dict[tuple[str, int, int], tuple[list[Flight], list[PassengerRequest]]] = {}

    def _load_demand(self) -> pd.DataFrame:
        path = next((self.root / "raw/bts_2025_q2/db1b").glob("*.zip"))
        with ZipFile(path) as archive:
            csv = next(name for name in archive.namelist() if name.endswith(".csv"))
            with archive.open(csv) as handle:
                frame = pd.read_csv(handle, usecols=["Origin", "Dest", "Passengers", "MktCoupons"])
        return frame[frame.MktCoupons.eq(1)].groupby(["Origin", "Dest"], as_index=False).Passengers.sum()

    def _load_schedule(self) -> pd.DataFrame:
        frames = []
        columns = ["FlightDate", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Cancelled", "Diverted", "Tail_Number", "Reporting_Airline", "Flight_Number_Reporting_Airline"]
        for path in sorted((self.root / "raw/bts_2025_q2/ontime").glob("*.zip")):
            with ZipFile(path) as archive:
                csv = next(name for name in archive.namelist() if name.endswith(".csv"))
                with archive.open(csv) as handle:
                    frames.append(pd.read_csv(handle, usecols=columns))
        schedule = pd.concat(frames, ignore_index=True)
        schedule = schedule[(schedule.Cancelled.fillna(0).eq(0)) & (schedule.Diverted.fillna(0).eq(0))]
        schedule, self.clock_diagnostics = align_schedule_clock(schedule)
        return schedule.merge(self.capacity, left_on=["Origin", "Dest"], right_on=["ORIGIN", "DEST"], how="inner")

    def build_episode(self, scenario: AirlineScenario, requests_per_episode: int = 150, airport_limit: int = 20, departure_slots_per_hour: int | None = None) -> tuple[list[Flight], list[PassengerRequest], set[object]]:
        cache_key = (scenario.date, requests_per_episode, airport_limit)
        if cache_key not in self._daily_cache:
            self._daily_cache[cache_key] = self._base_day(scenario.date, requests_per_episode, airport_limit)
        flights, requests = self._daily_cache[cache_key]
        if scenario.failure_scope == "vertex":
            failed: set[object] = self._failed_airports(flights, scenario)
            flights = apply_airport_failure(flights, failed)
        elif scenario.failure_scope == "edge":
            failed = self._failed_routes(flights, scenario)
            flights = apply_route_failure(flights, failed)
        elif scenario.failure_scope == "compound":
            failed_airports = self._failed_airports(flights, scenario)
            failed_routes = self._failed_routes(flights, scenario)
            flights = apply_airport_failure(flights, failed_airports)
            flights = apply_route_failure(flights, failed_routes)
            failed = set(failed_airports) | set(failed_routes)
        else:
            raise ValueError("failure_scope must be 'vertex', 'edge', or 'compound'.")
        rng = np.random.default_rng(scenario.seed)
        active = [flight.flight_id for flight in flights if not flight.cancelled]
        delayed = rng.choice(active, size=min(max(1, len(flights) // 100), len(active)), replace=False)
        flights = propagate_tail_delays(flights, {flight_id: scenario.initial_delay_minutes for flight_id in delayed})
        if departure_slots_per_hour is not None:
            flights = recover_disrupted_schedule(flights, departure_slots_per_hour=departure_slots_per_hour)
        return flights, requests, failed

    def _base_day(self, date: str, requests_per_episode: int, airport_limit: int) -> tuple[list[Flight], list[PassengerRequest]]:
        day = self.schedule[self.schedule.FlightDate.eq(date)].copy()
        airports = day.Origin.value_counts().head(airport_limit).index
        day = day[day.Origin.isin(airports) & day.Dest.isin(airports)]
        flights = [Flight(f"{date}-{index}", row.Origin, row.Dest, int(row.departure), int(row.arrival), max(1, round(row.mean_seats_per_flight)), None if pd.isna(row.Tail_Number) else str(row.Tail_Number)) for index, row in day.reset_index(drop=True).iterrows()]
        direct_departures = day.groupby(["Origin", "Dest"]).departure.min().to_dict()
        markets = self.demand[self.demand.apply(lambda row: (row.Origin, row.Dest) in direct_departures, axis=1)].nlargest(requests_per_episode, "Passengers")
        requests = [PassengerRequest(f"{date}-{index}", row.Origin, row.Dest, int(direct_departures[(row.Origin, row.Dest)]), passengers=max(1, min(10, round(row.Passengers / max(markets.Passengers.max(), 1) * 10)))) for index, row in markets.reset_index(drop=True).iterrows()]
        return flights, requests

    @staticmethod
    def _failed_airports(flights: list[Flight], scenario: AirlineScenario) -> set[str]:
        graph = nx.DiGraph()
        graph.add_edges_from((flight.origin, flight.destination) for flight in flights if not flight.cancelled)
        airports = list(graph.nodes)
        count = min(len(airports), max(0, round(len(airports) * scenario.failure_fraction)))
        if scenario.failure_type == "targeted":
            centrality = nx.betweenness_centrality(graph, normalized=True)
            return set(sorted(centrality, key=centrality.get, reverse=True)[:count])
        if scenario.failure_type == "random":
            return set(np.random.default_rng(scenario.seed).choice(airports, size=count, replace=False))
        raise ValueError("failure_type must be 'random' or 'targeted'.")

    @staticmethod
    def _failed_routes(flights: list[Flight], scenario: AirlineScenario) -> set[tuple[str, str]]:
        graph = nx.DiGraph()
        graph.add_edges_from((flight.origin, flight.destination) for flight in flights if not flight.cancelled)
        routes = list(graph.edges)
        count = min(len(routes), max(0, round(len(routes) * scenario.failure_fraction)))
        if scenario.failure_type == "targeted":
            centrality = nx.edge_betweenness_centrality(graph, normalized=True)
            return set(sorted(centrality, key=centrality.get, reverse=True)[:count])
        if scenario.failure_type == "random":
            rng = np.random.default_rng(scenario.seed)
            indices = rng.choice(len(routes), size=count, replace=False)
            return {routes[int(index)] for index in indices}
        raise ValueError("failure_type must be 'random' or 'targeted'.")
