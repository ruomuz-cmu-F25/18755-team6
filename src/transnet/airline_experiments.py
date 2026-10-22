"""Real BTS-based daily airline episodes for formal resilience experiments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .operational_resilience import Flight, PassengerRequest, apply_airport_failure, propagate_tail_delays, recover_disrupted_schedule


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
        columns = ["FlightDate", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "Cancelled", "Diverted", "Tail_Number", "Reporting_Airline", "Flight_Number_Reporting_Airline"]
        for path in sorted((self.root / "raw/bts_2025_q2/ontime").glob("*.zip")):
            with ZipFile(path) as archive:
                csv = next(name for name in archive.namelist() if name.endswith(".csv"))
                with archive.open(csv) as handle:
                    frames.append(pd.read_csv(handle, usecols=columns))
        schedule = pd.concat(frames, ignore_index=True)
        schedule = schedule[(schedule.Cancelled.fillna(0).eq(0)) & (schedule.Diverted.fillna(0).eq(0))]
        return schedule.merge(self.capacity, left_on=["Origin", "Dest"], right_on=["ORIGIN", "DEST"], how="inner")

    def build_episode(self, scenario: AirlineScenario, requests_per_episode: int = 150, airport_limit: int = 20, departure_slots_per_hour: int | None = None) -> tuple[list[Flight], list[PassengerRequest], set[str]]:
        cache_key = (scenario.date, requests_per_episode, airport_limit)
        if cache_key not in self._daily_cache:
            self._daily_cache[cache_key] = self._base_day(scenario.date, requests_per_episode, airport_limit)
        flights, requests = self._daily_cache[cache_key]
        failed = self._failed_airports(flights, scenario)
        flights = apply_airport_failure(flights, failed)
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
        day["departure"] = day.CRSDepTime.map(_minutes)
        day["arrival"] = day.CRSArrTime.map(_minutes)
        day = day.dropna(subset=["departure", "arrival"])
        day.loc[day.arrival < day.departure, "arrival"] += 1440
        flights = [Flight(f"{date}-{index}", row.Origin, row.Dest, int(row.departure), int(row.arrival), max(1, round(row.mean_seats_per_flight)), None if pd.isna(row.Tail_Number) else str(row.Tail_Number)) for index, row in day.reset_index(drop=True).iterrows()]
        direct_departures = day.groupby(["Origin", "Dest"]).departure.min().to_dict()
        markets = self.demand[self.demand.apply(lambda row: (row.Origin, row.Dest) in direct_departures, axis=1)].nlargest(requests_per_episode, "Passengers")
        requests = [PassengerRequest(f"{date}-{index}", row.Origin, row.Dest, int(direct_departures[(row.Origin, row.Dest)]), passengers=max(1, min(10, round(row.Passengers / max(markets.Passengers.max(), 1) * 10)))) for index, row in markets.reset_index(drop=True).iterrows()]
        return flights, requests

    @staticmethod
    def _failed_airports(flights: list[Flight], scenario: AirlineScenario) -> set[str]:
        degree: dict[str, int] = {}
        for flight in flights:
            degree[flight.origin] = degree.get(flight.origin, 0) + 1
            degree[flight.destination] = degree.get(flight.destination, 0) + 1
        count = max(1, round(len(degree) * scenario.failure_fraction))
        if scenario.failure_type == "targeted":
            return set(sorted(degree, key=degree.get, reverse=True)[:count])
        return set(np.random.default_rng(scenario.seed).choice(list(degree), size=count, replace=False))
