"""Airline route aggregation that builds data/processed/routes.csv."""
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_airline_routes import aggregate_routes, read_flights


def test_cancelled_blank_and_self_loop_rows_are_dropped():
    flights = pd.DataFrame({"ORIGIN": ["A", "A", "B", None, " ", "C"],
                            "DEST": ["B", "B", "A", "A", "A", "C"],
                            "ARR_DELAY": [10, 20, 5, 1, 1, 1],
                            "DISTANCE": [100, 100, 100, 1, 1, 1],
                            "CANCELLED": [0, 1, 0, 0, 0, 0]})
    routes = aggregate_routes(flights).set_index(["ORIGIN", "DEST"])
    assert len(routes) == 2
    assert routes.loc[("A", "B"), "flights"] == 1
    assert routes.loc[("A", "B"), "mean_arrival_delay"] == 10


def test_routes_are_sorted_by_frequency_then_airports():
    flights = pd.DataFrame({"ORIGIN": ["B", "A", "A", "C", "C"], "DEST": ["C", "B", "B", "A", "A"]})
    routes = aggregate_routes(flights)
    assert list(zip(routes.ORIGIN, routes.DEST)) == [("A", "B"), ("C", "A"), ("B", "C")]


def test_reads_a_bts_style_zip_archive(tmp_path):
    source = tmp_path / "flights.csv"
    pd.DataFrame({"ORIGIN": ["A"], "DEST": ["B"], "CANCELLED": [0]}).to_csv(source, index=False)
    archive = tmp_path / "bts.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
        zipped.write(source, "flights.csv")
        zipped.writestr("readme.html", "source metadata")
    assert aggregate_routes(read_flights(archive)).loc[0, "flights"] == 1


def test_accepts_camel_case_bts_columns():
    flights = pd.DataFrame({"Origin": ["JFK"], "Dest": ["LAX"], "ArrDelay": [3], "DepDelay": [2],
                            "Distance": [2475], "Cancelled": [0]})
    routes = aggregate_routes(flights)
    assert routes.loc[0, "mean_arrival_delay"] == 3
    assert routes.loc[0, "mean_distance"] == 2475
