"""Build the freight edge table from a bilateral (origin x destination) lane file.

Placeholder until a country-level UNCTAD Trade-and-Transport extraction is in
data/raw/unctad/.  The regional summary export (Destination_Label only) has no
origin column and cannot form a network; this script rejects it.

Column names differ between extractions, so pass them explicitly, e.g.:
    python scripts/build_freight_edges.py data/raw/unctad/lanes.csv \
        --origin-col Origin_Label --destination-col Destination_Label \
        --cost-col Perunit_freight_rate_USkg_Value --volume-col Quantity_kg_Value

Mapping (same convention as TfL when no capacity is published):
- cost: freight rate (e.g. US$/kg); load: traded volume;
- capacity: --capacity-col if given, else the network maximum lane volume,
  so load_ratio is lane busyness relative to the busiest lanes;
- delay: --delay-col if given, else 0.
"""
import argparse
from pathlib import Path

import pandas as pd

from transnet.edge_tables import normalize_edge_table


def build_freight_edges(lanes: pd.DataFrame, origin: str, destination: str, cost: str, volume: str, capacity: str | None = None, delay: str | None = None) -> pd.DataFrame:
    missing = [column for column in (origin, destination, cost, volume, capacity, delay) if column and column not in lanes.columns]
    if missing:
        raise ValueError(f"Columns {missing} not in file. A regional summary without an origin column cannot form a network; download a bilateral extraction.")
    lanes = lanes.dropna(subset=[origin, destination, cost, volume])
    lanes = lanes[(pd.to_numeric(lanes[volume], errors="coerce") > 0) & (pd.to_numeric(lanes[cost], errors="coerce") > 0)]
    load = pd.to_numeric(lanes[volume])
    edges = pd.DataFrame({
        "domain": "freight",
        "origin": lanes[origin].astype(str),
        "destination": lanes[destination].astype(str),
        "capacity": pd.to_numeric(lanes[capacity]) if capacity else load.max(),
        "load": load,
        "cost": pd.to_numeric(lanes[cost]),
        "delay": pd.to_numeric(lanes[delay]).fillna(0) if delay else 0.0,
        "available": True,
    })
    return normalize_edge_table(edges)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lanes", type=Path)
    parser.add_argument("--origin-col", required=True)
    parser.add_argument("--destination-col", required=True)
    parser.add_argument("--cost-col", required=True)
    parser.add_argument("--volume-col", required=True)
    parser.add_argument("--capacity-col")
    parser.add_argument("--delay-col")
    parser.add_argument("--output", type=Path, default=Path("data/processed/freight/freight_edges.csv"))
    args = parser.parse_args()
    edges = build_freight_edges(pd.read_csv(args.lanes), args.origin_col, args.destination_col, args.cost_col, args.volume_col, args.capacity_col, args.delay_col)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(args.output, index=False)
    print(f"Wrote {len(edges)} freight lanes ({edges.origin.nunique()} origins) to {args.output}.")


if __name__ == "__main__":
    main()
