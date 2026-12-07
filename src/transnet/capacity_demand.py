"""Build 2025-Q2 airline supply and demand tables from BTS archives.

route_supply.csv: operated direct flights per directed route (On-Time data).
od_demand.csv: DB1B 10% ticket-sample passengers per origin-destination market.
Demand stays at OD level because tickets may include connections.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


ON_TIME_COLUMNS = ["Origin", "Dest", "Cancelled", "Diverted", "ArrDelay", "DepDelay", "Distance"]
DB1B_COLUMNS = ["Origin", "Dest", "OriginCountry", "DestCountry", "MktCoupons", "Passengers", "MktFare", "MktDistance"]


def _read_single_csv(path: str | Path, usecols: list[str]) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() != ".zip":
        return pd.read_csv(source, usecols=usecols, low_memory=False)
    with ZipFile(source) as archive:
        members = [member for member in archive.namelist() if member.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{source} must contain exactly one CSV file.")
        with archive.open(members[0]) as csv_file:
            return pd.read_csv(csv_file, usecols=usecols, low_memory=False)


def build_route_supply(on_time_paths: Iterable[str | Path]) -> pd.DataFrame:
    """Aggregate operated direct flights into a quarterly route-supply table."""
    frames = [_read_single_csv(path, ON_TIME_COLUMNS) for path in on_time_paths]
    if not frames:
        raise ValueError("At least one on-time file is required.")
    flights = pd.concat(frames, ignore_index=True)
    flights["Origin"] = flights["Origin"].astype("string").str.strip()
    flights["Dest"] = flights["Dest"].astype("string").str.strip()
    flights = flights.dropna(subset=["Origin", "Dest"])
    flights = flights[(flights["Origin"] != "") & (flights["Dest"] != "") & (flights["Origin"] != flights["Dest"])]
    flights["cancelled"] = flights["Cancelled"].fillna(0).astype(float)
    flights["diverted"] = flights["Diverted"].fillna(0).astype(float)
    flights["operated"] = (flights["cancelled"] == 0) & (flights["diverted"] == 0)
    scheduled = flights.groupby(["Origin", "Dest"], as_index=False).agg(
        scheduled_flights=("Origin", "size"),
        cancellation_rate=("cancelled", "mean"),
        diversion_rate=("diverted", "mean"),
    )
    operated = flights.loc[flights["operated"]].groupby(["Origin", "Dest"], as_index=False).agg(
        operated_flights=("Origin", "size"),
        mean_arrival_delay=("ArrDelay", "mean"),
        mean_departure_delay=("DepDelay", "mean"),
        mean_distance=("Distance", "mean"),
    )
    supply = scheduled.merge(operated, on=["Origin", "Dest"], how="left").fillna({"operated_flights": 0})
    supply["capacity_measure"] = "operated_flights_proxy"
    return supply.sort_values(["operated_flights", "Origin", "Dest"], ascending=[False, True, True]).reset_index(drop=True)


def build_od_demand(db1b_market_path: str | Path) -> pd.DataFrame:
    """Aggregate DB1B market records into OD demand proxies without forcing direct links."""
    market = _read_single_csv(db1b_market_path, DB1B_COLUMNS)
    market["Origin"] = market["Origin"].astype("string").str.strip()
    market["Dest"] = market["Dest"].astype("string").str.strip()
    market = market.dropna(subset=["Origin", "Dest", "Passengers"])
    market = market[(market["Origin"] != "") & (market["Dest"] != "") & (market["Origin"] != market["Dest"])]
    market = market[(market["OriginCountry"] == "US") & (market["DestCountry"] == "US")]
    market["Passengers"] = pd.to_numeric(market["Passengers"], errors="coerce").fillna(0)
    market["fare_x_passengers"] = pd.to_numeric(market["MktFare"], errors="coerce").fillna(0) * market["Passengers"]
    demand = market.groupby(["Origin", "Dest"], as_index=False).agg(
        sampled_passengers=("Passengers", "sum"),
        mean_market_fare=("fare_x_passengers", lambda values: values.sum()),
        mean_market_distance=("MktDistance", "mean"),
        mean_coupons=("MktCoupons", "mean"),
    )
    demand["mean_market_fare"] = demand["mean_market_fare"] / demand["sampled_passengers"].where(demand["sampled_passengers"] > 0)
    demand["direct_itinerary_sampled_passengers"] = (
        market.loc[market["MktCoupons"].eq(1)].groupby(["Origin", "Dest"])["Passengers"].sum().reindex(
            pd.MultiIndex.from_frame(demand[["Origin", "Dest"]]), fill_value=0
        ).to_numpy()
    )
    demand["demand_measure"] = "DB1B_10_percent_ticket_sample"
    return demand.sort_values(["sampled_passengers", "Origin", "Dest"], ascending=[False, True, True]).reset_index(drop=True)


def build_capacity_demand_tables(on_time_paths: Iterable[str | Path], db1b_market_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (route_supply, od_demand) built from On-Time and DB1B Market files."""
    return build_route_supply(on_time_paths), build_od_demand(db1b_market_path)


def save_capacity_demand_tables(supply: pd.DataFrame, demand: pd.DataFrame, output_dir: str | Path) -> None:
    """Write route_supply.csv, od_demand.csv and a metadata.json describing both proxies."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    supply.to_csv(destination / "route_supply.csv", index=False)
    demand.to_csv(destination / "od_demand.csv", index=False)
    metadata = {
        "route_supply": "Observed direct route operations. Capacity is operated flight count only until T-100 seats are supplied.",
        "od_demand": "DB1B Market quarterly 10 percent ticket-sample proxy; includes connecting itineraries and is intentionally stored separately from direct route supply.",
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    """CLI: --on-time FILES (required), --db1b-market FILE (required), --output-dir PATH."""
    parser = argparse.ArgumentParser(description="Build aligned route-supply and OD-demand tables from BTS data.")
    parser.add_argument("--on-time", nargs="+", required=True, help="One or more monthly BTS on-time CSV or ZIP files.")
    parser.add_argument("--db1b-market", required=True, help="Quarterly BTS DB1B Market CSV or ZIP file.")
    parser.add_argument("--output-dir", default="data/processed/2025_q2")
    args = parser.parse_args()
    supply, demand = build_capacity_demand_tables(args.on_time, args.db1b_market)
    save_capacity_demand_tables(supply, demand, args.output_dir)
    print(f"Wrote {len(supply)} route-supply rows and {len(demand)} OD-demand rows to {args.output_dir}.")


if __name__ == "__main__":
    main()
