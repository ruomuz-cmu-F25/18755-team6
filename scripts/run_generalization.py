"""Cross-network generalization: train on some networks, test on all others.

Each train set is evaluated on held-out OD pairs of its own networks ("test")
and on networks it never saw ("unseen_network").  Freight joins automatically
once data/processed/freight/freight_edges.csv exists.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt

from transnet.generalization import EDGE_TABLES, ExperimentConfig, run_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--guidance", choices=("none", "margin", "soft"), default="soft")
    parser.add_argument("--output", type=Path, default=Path("outputs/generalization"))
    args = parser.parse_args()
    available = tuple(name for name, path in EDGE_TABLES.items() if path.exists())
    train_sets = [(name,) for name in available] + ([available] if len(available) > 1 else [])
    configs = {
        f"train_{'+'.join(train)}_seed{seed}": ExperimentConfig(train_domains=train, test_domains=available, guidance=None if args.guidance == "none" else args.guidance, episodes=args.episodes, evaluation_scenarios=args.scenarios, seed=seed)
        for train in train_sets for seed in range(args.seeds)
    }
    results = run_grid(configs, args.output)
    (args.output / "configs.json").write_text(json.dumps({name: asdict(config) for name, config in configs.items()}, indent=2), encoding="utf-8")
    summary = results.groupby(["trained_on", "network", "split", "policy"])[["service_rate", "mean_cost", "mean_delay", "mean_congestion", "objective", "recovery_ratio"]].agg(["mean", "std"]).round(3)
    summary.to_csv(args.output / "summary.csv")
    print(summary.xs("mean", axis=1, level=1).to_string())
    disrupted = results[results.condition != "none"].groupby(["trained_on", "network", "policy"]).objective.mean().unstack("policy")
    axis = disrupted.plot.bar(figsize=(9, 4.5), rot=20)
    axis.set_ylabel("Mean objective under disruption")
    axis.set_title("Student vs full-information teacher and local greedy, by train set and test network")
    plt.tight_layout()
    plt.savefig(args.output / "generalization.png", dpi=150)


if __name__ == "__main__":
    main()
