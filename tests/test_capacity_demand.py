import pandas as pd
from zipfile import ZIP_DEFLATED, ZipFile

from transnet.capacity_demand import build_capacity_demand_tables


def _write_zip(path, frame, filename):
    csv_path = path.with_suffix(".csv")
    frame.to_csv(csv_path, index=False)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.write(csv_path, filename)


def test_capacity_and_demand_are_kept_as_separate_tables(tmp_path):
    on_time_zip = tmp_path / "on_time.zip"
    market_zip = tmp_path / "market.zip"
    _write_zip(on_time_zip, pd.DataFrame({
        "Origin": ["A", "A", "B"], "Dest": ["B", "B", "A"], "Cancelled": [0, 1, 0],
        "Diverted": [0, 0, 0], "ArrDelay": [5, 8, 2], "DepDelay": [3, 4, 1], "Distance": [100, 100, 100],
    }), "on_time.csv")
    _write_zip(market_zip, pd.DataFrame({
        "Origin": ["A", "A", "A"], "Dest": ["B", "B", "C"], "OriginCountry": ["US"] * 3,
        "DestCountry": ["US"] * 3, "MktCoupons": [1, 2, 2], "Passengers": [10, 20, 5],
        "MktFare": [100, 200, 150], "MktDistance": [100, 100, 300],
    }), "market.csv")
    supply, demand = build_capacity_demand_tables([on_time_zip], market_zip)
    route = supply.set_index(["Origin", "Dest"]).loc[("A", "B")]
    od = demand.set_index(["Origin", "Dest"])
    assert route["scheduled_flights"] == 2
    assert route["operated_flights"] == 1
    assert route["capacity_measure"] == "operated_flights_proxy"
    assert od.loc[("A", "B"), "sampled_passengers"] == 30
    assert od.loc[("A", "B"), "direct_itinerary_sampled_passengers"] == 10
    assert ("A", "C") in od.index
