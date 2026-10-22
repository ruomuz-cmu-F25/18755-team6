from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd


REQUIRED_COLUMNS = ("ORIGIN", "DEST")
OPTIONAL_COLUMNS = ("ARR_DELAY", "DEP_DELAY", "DISTANCE", "CANCELLED")
FIELD_ALIASES = {
    "ORIGIN": ("ORIGIN", "Origin"),
    "DEST": ("DEST", "Dest"),
    "ARR_DELAY": ("ARR_DELAY", "ArrDelay"),
    "DEP_DELAY": ("DEP_DELAY", "DepDelay"),
    "DISTANCE": ("DISTANCE", "Distance"),
    "CANCELLED": ("CANCELLED", "Cancelled"),
}


def load_and_aggregate_routes(input_path: str | Path) -> pd.DataFrame:
    """Load a BTS CSV and aggregate usable flights into directed route records."""
    source = Path(input_path)
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            csv_members = [member for member in archive.namelist() if member.lower().endswith(".csv")]
            if len(csv_members) != 1:
                raise ValueError("A BTS ZIP input must contain exactly one CSV file.")
            with archive.open(csv_members[0]) as csv_file:
                flights = pd.read_csv(csv_file, low_memory=False)
    else:
        flights = pd.read_csv(source, low_memory=False)
    rename_map = {}
    for canonical, aliases in FIELD_ALIASES.items():
        source_column = next((alias for alias in aliases if alias in flights.columns), None)
        if source_column is not None:
            rename_map[source_column] = canonical
    flights = flights.rename(columns=rename_map)
    missing = set(REQUIRED_COLUMNS) - set(flights.columns)
    if missing:
        raise ValueError(f"Input is missing required BTS columns: {sorted(missing)}")

    columns = [column for column in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS) if column in flights]
    cleaned = flights.loc[:, columns].copy()
    cleaned["ORIGIN"] = cleaned["ORIGIN"].astype("string").str.strip()
    cleaned["DEST"] = cleaned["DEST"].astype("string").str.strip()
    cleaned = cleaned.dropna(subset=["ORIGIN", "DEST"])
    cleaned = cleaned[(cleaned["ORIGIN"] != "") & (cleaned["DEST"] != "")]
    cleaned = cleaned[cleaned["ORIGIN"] != cleaned["DEST"]]
    if "CANCELLED" in cleaned:
        cleaned = cleaned[cleaned["CANCELLED"].fillna(0).eq(0)]

    aggregations: dict[str, tuple[str, str]] = {"flights": ("ORIGIN", "size")}
    for source, target in (("ARR_DELAY", "mean_arrival_delay"), ("DEP_DELAY", "mean_departure_delay"), ("DISTANCE", "mean_distance")):
        if source in cleaned:
            aggregations[target] = (source, "mean")

    routes = cleaned.groupby(["ORIGIN", "DEST"], as_index=False).agg(**aggregations)
    return routes.sort_values(["flights", "ORIGIN", "DEST"], ascending=[False, True, True]).reset_index(drop=True)


def save_routes(routes: pd.DataFrame, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    routes.to_csv(output, index=False)
