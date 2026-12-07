"""Build data/processed/routes.csv, the airline graph used by every final study.

Input: one BTS Reporting Carrier On-Time Performance file (CSV, or the BTS ZIP
containing exactly one CSV). The final study used
data/raw/bts/On_Time_Reporting_Carrier_On_Time_Performance_2026_7.zip.

Each directed (ORIGIN, DEST) pair with at least one non-cancelled flight becomes
one route. Output columns: ORIGIN, DEST, flights (operated flight count, used as
the frequency/capacity proxy), mean_arrival_delay, mean_departure_delay and
mean_distance. On the July 2026 file this reproduces the committed routes.csv
byte for byte (352 airports, 6,088 routes), so the hashes recorded in the
experiment protocols still match.

Usage:
  python scripts/build_airline_routes.py --input data/raw/bts/<file>.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

REQUIRED_COLUMNS = ("ORIGIN", "DEST")
OPTIONAL_COLUMNS = ("ARR_DELAY", "DEP_DELAY", "DISTANCE", "CANCELLED")
# BTS has used both upper-case and camel-case column names over time.
FIELD_ALIASES = {
    "ORIGIN": ("ORIGIN", "Origin"),
    "DEST": ("DEST", "Dest"),
    "ARR_DELAY": ("ARR_DELAY", "ArrDelay"),
    "DEP_DELAY": ("DEP_DELAY", "DepDelay"),
    "DISTANCE": ("DISTANCE", "Distance"),
    "CANCELLED": ("CANCELLED", "Cancelled"),
}


def read_flights(input_path: str | Path) -> pd.DataFrame:
    """Read a BTS flight table from a CSV file or a ZIP holding exactly one CSV."""
    source = Path(input_path)
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError("A BTS ZIP input must contain exactly one CSV file.")
            with archive.open(members[0]) as handle:
                return pd.read_csv(handle, low_memory=False)
    return pd.read_csv(source, low_memory=False)


def aggregate_routes(flights: pd.DataFrame) -> pd.DataFrame:
    """Aggregate flights into one row per directed route.

    Rows with a missing or blank airport, self-loops and cancelled flights are
    dropped. Delays and distance are plain means over the remaining flights.
    Rows are sorted by descending flight count, then ORIGIN and DEST.
    """
    rename = {}
    for canonical, aliases in FIELD_ALIASES.items():
        found = next((alias for alias in aliases if alias in flights.columns), None)
        if found is not None:
            rename[found] = canonical
    flights = flights.rename(columns=rename)
    missing = set(REQUIRED_COLUMNS) - set(flights.columns)
    if missing:
        raise ValueError(f"Input is missing required BTS columns: {sorted(missing)}")

    columns = [c for c in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS) if c in flights]
    cleaned = flights.loc[:, columns].copy()
    cleaned["ORIGIN"] = cleaned["ORIGIN"].astype("string").str.strip()
    cleaned["DEST"] = cleaned["DEST"].astype("string").str.strip()
    cleaned = cleaned.dropna(subset=["ORIGIN", "DEST"])
    cleaned = cleaned[(cleaned["ORIGIN"] != "") & (cleaned["DEST"] != "")]
    cleaned = cleaned[cleaned["ORIGIN"] != cleaned["DEST"]]
    if "CANCELLED" in cleaned:
        cleaned = cleaned[cleaned["CANCELLED"].fillna(0).eq(0)]

    aggregations: dict[str, tuple[str, str]] = {"flights": ("ORIGIN", "size")}
    for source, target in (("ARR_DELAY", "mean_arrival_delay"),
                           ("DEP_DELAY", "mean_departure_delay"),
                           ("DISTANCE", "mean_distance")):
        if source in cleaned:
            aggregations[target] = (source, "mean")
    routes = cleaned.groupby(["ORIGIN", "DEST"], as_index=False).agg(**aggregations)
    return routes.sort_values(["flights", "ORIGIN", "DEST"],
                              ascending=[False, True, True]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, type=Path,
                        help="BTS On-Time Performance CSV or ZIP")
    parser.add_argument("--output", type=Path, default=Path("data/processed/routes.csv"),
                        help="destination CSV (default: data/processed/routes.csv)")
    args = parser.parse_args()
    routes = aggregate_routes(read_flights(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    routes.to_csv(args.output, index=False)
    airports = len(set(routes.ORIGIN) | set(routes.DEST))
    print(f"Wrote {len(routes)} routes between {airports} airports to {args.output}.")


if __name__ == "__main__":
    main()
