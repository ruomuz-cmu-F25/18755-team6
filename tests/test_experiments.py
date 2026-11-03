import pandas as pd

from transnet.experiments import run_experiments


def test_experiment_runner_creates_expected_artifacts(tmp_path):
    source = tmp_path / "flights.csv"
    airports = ["A", "B", "C", "D", "E", "F", "G", "H"]
    pd.DataFrame(
        {
            "ORIGIN": airports,
            "DEST": airports[1:] + airports[:1],
            "ARR_DELAY": list(range(8)),
            "DISTANCE": [100] * 8,
            "CANCELLED": [0] * 8,
        }
    ).to_csv(source, index=False)
    output = tmp_path / "outputs"
    results = run_experiments(source, output, tmp_path / "processed", seed=2, replicates=2, minimum_route_flights=1)
    assert len(results) == 24
    assert (output / "experiment_summary.csv").exists()
    assert (output / "tables" / "experiment_summary_aggregated.csv").exists()
    assert (output / "tables" / "key_findings.md").exists()
    assert (output / "figures" / "network.png").exists()
    assert (output / "figures" / "bottleneck_airports.png").exists()
    assert (output / "figures" / "disruption_comparison.png").exists()
    assert (output / "figures" / "recovery_comparison.png").exists()
