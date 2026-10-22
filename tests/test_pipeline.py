import pandas as pd
from zipfile import ZIP_DEFLATED, ZipFile

from transnet.data_pipeline import load_and_aggregate_routes
from transnet.graph_builder import build_graph


def test_aggregation_excludes_cancelled_and_invalid_flights(tmp_path):
    source = tmp_path / "flights.csv"
    pd.DataFrame({"ORIGIN": ["A", "A", "B", None], "DEST": ["B", "B", "A", "A"], "ARR_DELAY": [10, 20, 5, 1],
                  "DISTANCE": [100, 100, 100, 1], "CANCELLED": [0, 1, 0, 0]}).to_csv(source, index=False)
    routes = load_and_aggregate_routes(source)
    graph = build_graph(routes)
    assert graph["A"]["B"]["capacity"] == 1
    assert graph["A"]["B"]["mean_arrival_delay"] == 10
    assert graph.number_of_edges() == 2


def test_aggregation_reads_a_bts_style_zip_archive(tmp_path):
    source = tmp_path / "flights.csv"
    pd.DataFrame({"ORIGIN": ["A"], "DEST": ["B"], "CANCELLED": [0]}).to_csv(source, index=False)
    archive = tmp_path / "bts.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
        zipped.write(source, "flights.csv")
        zipped.writestr("readme.html", "source metadata")
    routes = load_and_aggregate_routes(archive)
    assert routes.loc[0, "flights"] == 1


def test_aggregation_accepts_current_bts_camel_case_columns(tmp_path):
    source = tmp_path / "current_bts.csv"
    pd.DataFrame({"Origin": ["JFK"], "Dest": ["LAX"], "ArrDelay": [3], "DepDelay": [2], "Distance": [2475], "Cancelled": [0]}).to_csv(source, index=False)
    routes = load_and_aggregate_routes(source)
    assert routes.loc[0, "mean_arrival_delay"] == 3
    assert routes.loc[0, "mean_distance"] == 2475
