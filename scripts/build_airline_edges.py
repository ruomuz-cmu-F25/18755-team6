"""Build the static airline route edge table (2025 Q2) in the shared schema.

Per directed route:
- capacity: T-100 seats; load: T-100 passengers (real load factor);
- cost: mean scheduled block time (CRSElapsedTime, minutes) from on-time data;
- delay: mean positive arrival delay (minutes) from on-time data.
Requires data/processed/2025_q2/t100_route_capacity.csv (scripts/build_t100_capacity.py).
"""
from pathlib import Path

import pandas as pd

from transnet.capacity_demand import _read_single_csv
from transnet.edge_tables import normalize_edge_table


def main() -> None:
    capacity = pd.read_csv("data/processed/2025_q2/t100_route_capacity.csv")
    flights = pd.concat(_read_single_csv(path, ["Origin", "Dest", "Cancelled", "CRSElapsedTime", "ArrDelay"]) for path in sorted(Path("data/raw/bts_2025_q2/ontime").glob("*.zip")))
    flights = flights[flights.Cancelled == 0]
    routes = flights.groupby(["Origin", "Dest"], as_index=False).agg(cost=("CRSElapsedTime", "mean"), delay=("ArrDelay", lambda values: values.clip(lower=0).mean()))
    routes = routes.merge(capacity, left_on=["Origin", "Dest"], right_on=["ORIGIN", "DEST"])
    edges = pd.DataFrame({
        "domain": "airline",
        "origin": routes.Origin,
        "destination": routes.Dest,
        "capacity": routes.seats,
        "load": routes.passengers,
        "cost": routes.cost,
        "delay": routes.delay.fillna(0),
        "available": True,
    }).dropna(subset=["cost"])
    edges = normalize_edge_table(edges)
    output = Path("data/processed/airline/airline_edges.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(output, index=False)
    print(f"Wrote {len(edges)} airline edges ({edges.origin.nunique()} airports) to {output}.")


if __name__ == "__main__":
    main()
