"""Ablation of teacher guidance and available information.

Grid: guidance {none, margin, soft} x information {local, two_hop,
no_congestion_info, stale} x seeds.  Every run trains on the same networks and
is tested on held-out OD pairs and on the unseen network.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from transnet.generalization import EDGE_TABLES, ExperimentConfig, run_grid

INFORMATION = {
    "local": {},
    "two_hop": {"observation_radius": 2},
    "no_congestion_info": {"feature_mask": (0, 1, 2)},  # hide capacity, load, delay
    "stale": {"info_delay": 3},
}
GUIDANCE = {"none": None, "margin": "margin", "soft": "soft"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="tfl", help="Comma-separated training networks.")
    parser.add_argument("--episodes", type=int, default=2_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("outputs/ablation"))
    args = parser.parse_args()
    available = tuple(name for name, path in EDGE_TABLES.items() if path.exists())
    configs = {
        f"{guidance}_{information}_seed{seed}": ExperimentConfig(train_domains=tuple(args.train.split(",")), test_domains=available, guidance=GUIDANCE[guidance], episodes=args.episodes, evaluation_scenarios=args.scenarios, seed=seed, **INFORMATION[information])
        for guidance in GUIDANCE for information in INFORMATION for seed in range(args.seeds)
    }
    results = run_grid(configs, args.output)
    results["guidance_level"] = results.run.str.split("_").str[0]
    results["information"] = results.run.str.replace(r"^[a-z]+_|_seed\d+$", "", regex=True)
    student = results[(results.policy == "student") & (results.condition != "none")]
    teacher = results[(results.policy == "teacher") & (results.condition != "none")].groupby(["network", "split"]).objective.mean()
    summary = student.groupby(["network", "split", "information", "guidance_level"])[["service_rate", "objective", "recovery_ratio"]].agg(["mean", "std"]).round(3)
    summary.to_csv(args.output / "summary.csv")
    print(summary.xs("mean", axis=1, level=1).to_string())
    print("Teacher reference objective:\n" + teacher.round(3).to_string())
    groups = list(student.groupby(["network", "split"]))
    figure, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.5), squeeze=False)
    for axis, ((network, split), frame) in zip(axes[0], groups):
        frame.groupby(["information", "guidance_level"]).objective.mean().unstack().plot.bar(ax=axis, rot=15)
        axis.axhline(teacher[(network, split)], color="black", linestyle="--", label="teacher")
        axis.set_title(f"{network} ({split})")
        axis.set_ylabel("Student objective under disruption")
        axis.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.output / "ablation.png", dpi=150)


if __name__ == "__main__":
    main()
