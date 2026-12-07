"""Load BTS on-time CSVs and aggregate them into a directed airline route table."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd


REQUIRED_COLUMNS = ("ORIGIN", "DEST")
OPTIONAL_COLUMNS = ("ARR_DELAY", "DEP_DELAY", "DISTANCE", "CANCELLED", "DIVERTED")
FIELD_ALIASES = {
    "ORIGIN": ("ORIGIN", "Origin"),
    "DEST": ("DEST", "Dest"),
    "ARR_DELAY": ("ARR_DELAY", "ArrDelay"),
    "DEP_DELAY": ("DEP_DELAY", "DepDelay"),
    "DISTANCE": ("DISTANCE", "Distance"),
    "CANCELLED": ("CANCELLED", "Cancelled"),
    "DIVERTED": ("DIVERTED", "Diverted"),
}


def load_and_aggregate_routes(
    input_path: str | Path,
    minimum_route_flights: int = 4,
    delay_outlier_minutes: int = 300,
) -> pd.DataFrame:
    """Aggregate operated routes with cancellation rates and robust delay means."""
    if minimum_route_flights < 1:
        raise ValueError("minimum_route_flights must be positive.")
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
    cancelled = cleaned["CANCELLED"] if "CANCELLED" in cleaned else pd.Series(0, index=cleaned.index)
    diverted = cleaned["DIVERTED"] if "DIVERTED" in cleaned else pd.Series(0, index=cleaned.index)
    cleaned["CANCELLED"] = pd.to_numeric(cancelled, errors="coerce").fillna(0)
    cleaned["DIVERTED"] = pd.to_numeric(diverted, errors="coerce").fillna(0)
    route_quality = cleaned.groupby(["ORIGIN", "DEST"], as_index=False).agg(
        scheduled_flights=("ORIGIN", "size"),
        cancellation_rate=("CANCELLED", "mean"),
        diversion_rate=("DIVERTED", "mean"),
    )
    operated = cleaned[cleaned["CANCELLED"].eq(0) & cleaned["DIVERTED"].eq(0)].copy()
    for delay_column in ("ARR_DELAY", "DEP_DELAY"):
        if delay_column in operated:
            values = pd.to_numeric(operated[delay_column], errors="coerce")
            operated[delay_column] = values.mask(values > delay_outlier_minutes)

    aggregations: dict[str, tuple[str, str]] = {"flights": ("ORIGIN", "size")}
    for source, target in (("ARR_DELAY", "mean_arrival_delay"), ("DEP_DELAY", "mean_departure_delay"), ("DISTANCE", "mean_distance")):
        if source in cleaned:
            aggregations[target] = (source, "mean")

    routes = operated.groupby(["ORIGIN", "DEST"], as_index=False).agg(**aggregations)
    routes = routes.merge(route_quality, on=["ORIGIN", "DEST"], how="left")
    routes = routes[routes["flights"] >= minimum_route_flights]
    return routes.sort_values(["flights", "ORIGIN", "DEST"], ascending=[False, True, True]).reset_index(drop=True)


def save_routes(routes: pd.DataFrame, output_path: str | Path) -> None:
    """Write the route table as CSV, creating parent folders."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    routes.to_csv(output, index=False)
