"""Build the TfL Underground edge table from NUMBAT link loads and TfL timetables.

Nodes are NUMBAT station codes (ASC), so interchanges between lines share a node.
Per link (AM peak, Tue-Thu 2025):
- load: NUMBAT passengers on the link;
- frequency: NUMBAT trains on the link;
- capacity: frequency x the network maximum passengers per train. NUMBAT
  publishes no train capacity, so load_ratio is crowding relative to the busiest
  links, not an official load factor;
- cost: scheduled run time in minutes from the TfL timetable API, matched by
  station name (median run time where no timetable match exists);
- delay: 0 (no delay source); congestion delay is added inside the environment.
"""
import glob
import json
import re
from pathlib import Path

import openpyxl
import pandas as pd

from transnet.edge_tables import normalize_edge_table

LU_LINES = {"Bakerloo", "Central", "District", "H&C and Circle", "Jubilee", "Metropolitan", "Northern", "Piccadilly", "Victoria", "Waterloo & City"}
PERIOD = "AM Peak"


def station_key(name: str) -> str:
    name = name.lower().replace("&", "and")
    name = re.sub(r"\b(underground station|lu|dlr station|rail station)\b", "", name)
    return re.sub(r"[^a-z0-9]", "", name)


def numbat_sheet(workbook, sheet: str) -> pd.DataFrame:
    rows = list(workbook[sheet].iter_rows(min_row=3, values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


def timetable_run_times(stop_names: dict[str, str]) -> dict[tuple[str, str], float]:
    times: dict[tuple[str, str], list[float]] = {}
    for path in glob.glob("data/raw/tfl/timetables/*.json"):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        timetable = payload.get("timetable") or {}
        departure = timetable.get("departureStopId")
        for route in timetable.get("routes", []):
            for interval in route.get("stationIntervals", []):
                previous_stop, previous_time = departure, 0.0
                for stop in interval.get("intervals", []):
                    key = (station_key(stop_names.get(previous_stop, "")), station_key(stop_names.get(stop["stopId"], "")))
                    if all(key) and stop["timeToArrival"] > previous_time:
                        times.setdefault(key, []).append(stop["timeToArrival"] - previous_time)
                    previous_stop, previous_time = stop["stopId"], stop["timeToArrival"]
    return {key: float(pd.Series(values).median()) for key, values in times.items()}


def main() -> None:
    stops = json.loads(Path("data/raw/tfl/tube_stops.json").read_text(encoding="utf-8"))["stopPoints"]
    stop_names = {stop["naptanId"]: stop["commonName"] for stop in stops}
    workbook = openpyxl.load_workbook(next(Path("data/raw/tfl/numbat").glob("*TWT*.xlsx")), read_only=True)
    columns = ["Link", "Line", "From ASC", "From Station", "To ASC", "To Station", PERIOD]
    loads = numbat_sheet(workbook, "Link_Loads")[columns].rename(columns={PERIOD: "load"})
    frequencies = numbat_sheet(workbook, "Link_Frequencies")[["Link", PERIOD]].rename(columns={PERIOD: "frequency"})
    links = loads.merge(frequencies, on="Link").dropna(subset=["Link"])
    links = links[links.Line.isin(LU_LINES) & (links.frequency > 0)].copy()
    run_times = timetable_run_times(stop_names)
    links["cost"] = [run_times.get((station_key(a), station_key(b))) for a, b in zip(links["From Station"], links["To Station"])]
    matched = links.cost.notna().mean()
    links["cost"] = links.cost.fillna(links.cost.median())
    per_train = links.load / links.frequency
    edges = pd.DataFrame({
        "domain": "tfl_tube",
        "line_id": links.Line,
        "origin": links["From ASC"],
        "destination": links["To ASC"],
        "origin_name": links["From Station"],
        "destination_name": links["To Station"],
        "capacity": links.frequency * per_train.max(),
        "load": links.load,
        "cost": links.cost,
        "delay": 0.0,
        "available": True,
    })
    edges = normalize_edge_table(edges)
    output = Path("data/processed/tfl/tube_edges.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(output, index=False)
    print(f"Wrote {len(edges)} TfL edges ({edges.origin.nunique()} stations) to {output}; timetable run-time match {matched:.0%}.")


if __name__ == "__main__":
    main()
