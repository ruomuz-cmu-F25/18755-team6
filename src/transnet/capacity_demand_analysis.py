"""Diagnostic comparison of direct-route supply with DB1B OD demand (milestone analysis)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def analyse_capacity_demand(supply_path: str | Path, demand_path: str | Path, output_dir: str | Path = "outputs") -> pd.DataFrame:
    """Describe how a direct route-supply network aligns with quarterly OD demand."""
    supply = pd.read_csv(supply_path)
    demand = pd.read_csv(demand_path)
    aligned = demand.merge(
        supply[["Origin", "Dest", "operated_flights", "scheduled_flights", "cancellation_rate"]],
        on=["Origin", "Dest"], how="left", validate="one_to_one",
    )
    aligned["has_direct_route"] = aligned["operated_flights"].notna()
    direct = aligned.loc[aligned["has_direct_route"]].copy()
    direct["sampled_passengers_per_operated_flight"] = (
        direct["direct_itinerary_sampled_passengers"] / direct["operated_flights"].clip(lower=1)
    )
    direct = direct.sort_values("sampled_passengers_per_operated_flight", ascending=False)

    output = Path(output_dir)
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    total_sampled = demand["sampled_passengers"].sum()
    direct_sampled = direct["sampled_passengers"].sum()
    summary = pd.DataFrame([{
        "supply_routes": len(supply),
        "od_markets": len(demand),
        "od_markets_with_direct_route": len(direct),
        "od_market_direct_route_share": len(direct) / len(demand),
        "db1b_sampled_passengers": total_sampled,
        "sampled_passengers_in_markets_with_direct_route": direct_sampled,
        "sampled_passenger_direct_route_market_share": direct_sampled / total_sampled,
        "capacity_measure": supply["capacity_measure"].iloc[0],
        "demand_measure": demand["demand_measure"].iloc[0],
    }])
    summary.to_csv(tables / "capacity_demand_alignment_summary.csv", index=False)
    direct.head(25).to_csv(tables / "top_direct_route_relative_load.csv", index=False)
    _save_alignment_plot(direct, figures / "capacity_demand_alignment.png")
    return summary


def _save_alignment_plot(direct: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(direct["operated_flights"], direct["direct_itinerary_sampled_passengers"], s=11, alpha=0.35, color="#2563eb")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Observed operated flights (2025 Q2)")
    axis.set_ylabel("DB1B direct-itinerary sampled passengers (2025 Q2)")
    axis.set_title("Direct-route supply and sampled passenger demand")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def main() -> None:
    """CLI: --supply, --demand (CSV paths from capacity_demand) and --output-dir."""
    parser = argparse.ArgumentParser(description="Create supply-demand alignment diagnostics.")
    parser.add_argument("--supply", default="data/processed/2025_q2/route_supply.csv")
    parser.add_argument("--demand", default="data/processed/2025_q2/od_demand.csv")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    summary = analyse_capacity_demand(args.supply, args.demand, args.output_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
