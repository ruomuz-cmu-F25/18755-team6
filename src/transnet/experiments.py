"""Milestone entry point: airline random vs targeted failures and repair strategies.

Run: python -m transnet.experiments --input <BTS on-time CSV>.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import pandas as pd

from .data_pipeline import load_and_aggregate_routes, save_routes
from .disruptions import random_node_removal, targeted_node_removal
from .graph_builder import build_graph, save_graph
from .metrics import airport_importance, evaluate_graph, sample_od_pairs
from .recovery import restore_nodes
from .visualization import save_bottleneck_plot, save_disruption_plot, save_network_plot, save_recovery_plot


def run_experiments(input_path: str | Path, output_dir: str | Path = "outputs", processed_dir: str | Path = "data/processed", seed: int = 42, replicates: int = 10, minimum_route_flights: int = 4) -> pd.DataFrame:
    """Milestone pipeline: BTS CSV -> route graph -> failure and repair scenarios.

    Steps: aggregate routes (``minimum_route_flights`` filter) and build the graph;
    fix 500 sampled OD pairs and the betweenness ranking on the intact graph; for
    each intensity in {1, 5, 10, 15}% remove airports randomly (``replicates``
    seeds) or by betweenness, then repair 50% of the targeted removals randomly or
    by centrality. Each scenario row stores reachability, LWCC and frequency
    fractions. Writes CSV tables, figures and key_findings.md under ``output_dir``.
    """
    output = Path(output_dir)
    tables = output / "tables"
    figures = output / "figures"
    routes = load_and_aggregate_routes(input_path, minimum_route_flights=minimum_route_flights)
    save_routes(routes, Path(processed_dir) / "routes.csv")
    graph = build_graph(routes)
    save_graph(graph, Path(processed_dir) / "airline_graph.gpickle")

    baseline_frequency = sum(data["frequency"] for _, _, data in graph.edges(data=True))
    od_pairs = sample_od_pairs(graph, sample_size=500, seed=seed)
    importance = airport_importance(graph)
    ranking = [row["airport"] for row in importance]
    baseline = evaluate_graph(graph, baseline_frequency, od_pairs)
    largest_size = max((len(component) for component in nx.weakly_connected_components(graph)), default=0)
    stats = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(), "density": nx.density(graph),
             "largest_weak_component_nodes": largest_size, "baseline_frequency": baseline_frequency, **baseline}
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([stats]).to_csv(tables / "baseline_statistics.csv", index=False)
    importance_frame = pd.DataFrame(importance)
    importance_frame.head(20).to_csv(tables / "top_airports.csv", index=False)
    save_network_plot(graph, figures / "network.png")
    save_bottleneck_plot(importance_frame, figures / "bottleneck_airports.png")

    rows: list[dict[str, object]] = []
    for intensity in (0.01, 0.05, 0.10, 0.15):
        for replicate in range(replicates):
            replicate_seed = seed + round(intensity * 10_000) + replicate
            disrupted, removed = random_node_removal(graph, intensity, replicate_seed)
            rows.append({"phase": "disruption", "scenario": "random_failure", "strategy": "none", "intensity": intensity,
                         "replicate": replicate, "removed_nodes": json.dumps(removed), **evaluate_graph(disrupted, baseline_frequency, od_pairs)})
        targeted, targeted_removed = targeted_node_removal(graph, intensity, ranking)
        rows.append({"phase": "disruption", "scenario": "targeted_betweenness_failure", "strategy": "none", "intensity": intensity,
                     "replicate": 0, "removed_nodes": json.dumps(targeted_removed), **evaluate_graph(targeted, baseline_frequency, od_pairs)})
        for replicate in range(replicates):
            recovered = restore_nodes(graph, targeted, targeted_removed, "random", seed + replicate)
            rows.append({"phase": "recovery", "scenario": "targeted_betweenness_failure", "strategy": "random_repair", "intensity": intensity,
                         "replicate": replicate, "removed_nodes": json.dumps(targeted_removed), **evaluate_graph(recovered, baseline_frequency, od_pairs)})
        recovered = restore_nodes(graph, targeted, targeted_removed, "centrality", seed)
        rows.append({"phase": "recovery", "scenario": "targeted_betweenness_failure", "strategy": "centrality_priority_repair", "intensity": intensity,
                     "replicate": 0, "removed_nodes": json.dumps(targeted_removed), **evaluate_graph(recovered, baseline_frequency, od_pairs)})
    results = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "experiment_summary.csv", index=False)
    summary = results.groupby(["phase", "scenario", "strategy", "intensity"], as_index=False).agg(
        reachability_mean=("reachability_fraction", "mean"),
        reachability_std=("reachability_fraction", "std"),
        frequency_mean=("frequency_fraction", "mean"),
        runs=("replicate", "count"),
    )
    summary.to_csv(tables / "experiment_summary_aggregated.csv", index=False)
    _write_findings(tables / "key_findings.md", importance_frame, summary)
    save_disruption_plot(results, figures / "disruption_comparison.png")
    save_recovery_plot(results, figures / "recovery_comparison.png")
    return results


def _write_findings(output_path: Path, importance: pd.DataFrame, summary: pd.DataFrame) -> None:
    top = importance.nlargest(3, "betweenness")
    random = summary[(summary["phase"] == "disruption") & (summary["scenario"] == "random_failure")].set_index("intensity")
    targeted = summary[(summary["phase"] == "disruption") & (summary["scenario"] == "targeted_betweenness_failure")].set_index("intensity")
    recovery = summary[(summary["phase"] == "recovery") & (summary["intensity"] == 0.15)].set_index("strategy")
    intensity = 0.15
    gap = random.loc[intensity, "reachability_mean"] - targeted.loc[intensity, "reachability_mean"]
    repair_gap = recovery.loc["centrality_priority_repair", "reachability_mean"] - recovery.loc["random_repair", "reachability_mean"]
    airport_list = ", ".join(f"{row.airport} ({row.betweenness:.3f})" for row in top.itertuples())
    text = (
        "# Preliminary findings\n\n"
        f"- **Bottlenecks:** The top baseline airports by betweenness are {airport_list}. Their high values indicate that they bridge many shortest airport-to-airport paths and are plausible intervention priorities.\n"
        f"- **Targeted vulnerability:** At 15% airport removal, mean reachability is {random.loc[intensity, 'reachability_mean']:.3f} under random failures and {targeted.loc[intensity, 'reachability_mean']:.3f} under targeted betweenness failures, a {gap:.3f} gap.\n"
        f"- **Recovery:** After the 15% targeted failure, centrality-priority repair changes reachability by {repair_gap:+.3f} relative to random repair.\n\n"
        "Interpret all failures as synthetic comparative scenarios. Random-failure averages use repeated fixed-seed simulations; targeted removal is deterministic for this baseline graph.\n"
    )
    output_path.write_text(text, encoding="utf-8")


def main() -> None:
    """CLI: --input BTS CSV (required), --output-dir, --processed-dir, --seed,
    --replicates (positive integer), --minimum-route-flights (positive integer).
    """
    parser = argparse.ArgumentParser(description="Run the TransNet airline-resilience study.")
    parser.add_argument("--input", required=True, help="Path to a BTS flight CSV containing ORIGIN and DEST columns.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--minimum-route-flights", type=int, default=4)
    arguments = parser.parse_args()
    results = run_experiments(arguments.input, arguments.output_dir, arguments.processed_dir, arguments.seed, arguments.replicates, arguments.minimum_route_flights)
    print(f"Completed {len(results)} scenarios. Outputs written to {arguments.output_dir}.")


if __name__ == "__main__":
    main()
