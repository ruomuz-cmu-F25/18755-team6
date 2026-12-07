"""Run matched frozen-transfer and structural-robustness experiments."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import networkx as nx
from scipy.integrate import trapezoid

from transnet.topology_transfer import (
    FEATURES, SCHEMA, attack, evaluate, load_networks, sample_pairs,
    topology_metrics, train_policy,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--adapt-episodes", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--test-pairs", type=int, default=40)
    parser.add_argument("--attack-repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("outputs/final_transfer_20261125"))
    args = parser.parse_args()
    if min(args.episodes, args.adapt_episodes, args.test_pairs, args.attack_repeats) < 1:
        raise ValueError("All run sizes must be positive.")
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an experiment: {output}")
    output.mkdir(parents=True)
    figures = output / "figures"
    figures.mkdir()
    networks = load_networks(root)
    print("Loaded networks:", {name: [len(n.graph), n.graph.number_of_edges()] for name, n in networks.items()}, flush=True)
    protocol = {
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "numpy": np.__version__},
        "code_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root / "src/transnet/topology_transfer.py",
                         root / "scripts/run_transfer_robustness.py")
        },
        "schema": SCHEMA, "features": FEATURES, "seeds": args.seeds,
        "training_episodes": args.episodes, "adaptation_episodes": args.adapt_episodes,
        "unseen_training_severity": .30, "test_pairs": args.test_pairs, "random_attack_repeats": args.attack_repeats,
        "task": "directed unweighted hop routing after static-ranked graph failures",
        "nominal_routing_prior": "Known intact topology supplies static hop distances and degrees; current failures are only observed locally.",
        "zero_shot": "Weights are frozen. No target training or validation is used to select the source checkpoint.",
        "adaptation_control": "Fine tuning and target-only short training use identical target training episodes and validation pairs.",
        "no_capacity_claim": "TfL inputs contain no observed passenger load or capacity; this benchmark makes no operational rail-capacity claim.",
        "od_sampling": "Disjoint SHA256 70/15/15 splits of intact reachable OD pairs with nominal distance >= 2.",
        "networks": {},
    }
    for name, n in networks.items():
        protocol["networks"][name] = {
            "nodes": len(n.graph), "directed_edges": n.graph.number_of_edges(),
            "data_path": n.source_path, "data_sha256": n.source_sha256,
            "split_counts": {k: len(v) for k, v in n.splits.items()},
            "test_pairs": sample_pairs(n, "test", args.test_pairs, 2000001),
        }
    stats = []
    for name, n in networks.items():
        degrees = np.array([degree for node, degree in n.graph.out_degree()], dtype=float)
        distances = [n.distances[v][u] for u, v in protocol["networks"][name]["test_pairs"]]
        stats.append({
            "network": name, "nodes": len(n.graph), "directed_edges": n.graph.number_of_edges(),
            "mean_out_degree": float(degrees.mean()),
            "out_degree_cv": float(degrees.std() / degrees.mean()),
            "mean_test_nominal_hops": float(np.mean(distances)),
            "largest_weak_component_fraction": max(map(len, nx.weakly_connected_components(n.graph))) / len(n.graph),
        })
    pd.DataFrame(stats).to_csv(output / "network_statistics.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    models = {}
    model_records = []
    interval = max(1, args.episodes // 4)
    for name, network in networks.items():
        for seed in args.seeds:
            folder = output / "models" / f"{name}_seed{seed}"
            model, history = train_policy(network, args.episodes, seed, folder, evaluation_interval=interval)
            models[(name, seed, "full")] = model.eval()
            model_records.append({"domain": name, "seed": seed, "mode": "full", "path": str(folder / "best_policy.pt")})
            control_folder = output / "models" / f"{name}_short_seed{seed}"
            control, _ = train_policy(network, args.adapt_episodes, seed + 1000, control_folder,
                                      evaluation_interval=max(1, args.adapt_episodes // 2))
            models[(name, seed, "short")] = control.eval()
    adapted = {}
    for source in networks:
        target = next(name for name in networks if name != source)
        for seed in args.seeds:
            initial = copy.deepcopy(models[(source, seed, "full")])
            folder = output / "models" / f"{source}_to_{target}_adapt_seed{seed}"
            model, _ = train_policy(networks[target], args.adapt_episodes, seed + 1000, folder,
                                    initial=initial,
                                    evaluation_interval=max(1, args.adapt_episodes // 2))
            adapted[(source, target, seed)] = model.eval()
    (output / "model_manifest.json").write_text(json.dumps(model_records, indent=2), encoding="utf-8")
    rows = []
    structural = []
    observation_rows = []
    for target, network in networks.items():
        pairs = sample_pairs(network, "test", args.test_pairs, 2000001)
        source = next(name for name in networks if name != target)
        for scope in ("node", "edge"):
            for kind in ("random", "targeted"):
                for fraction in (0., .05, .10, .20, .30, .40, .50):
                    repeats = args.attack_repeats if kind == "random" and fraction > 0 else 1
                    for repeat in range(repeats):
                        scenario_seed = 2000100 + repeat
                        graph = attack(network, scope, kind, fraction, scenario_seed)
                        context = {"network": target, "scope": scope, "attack": kind,
                                   "fraction": fraction, "attack_seed": scenario_seed}
                        metrics = topology_metrics(network, graph, pairs)
                        structural.append({**context, **metrics})
                        if fraction not in (0., .05, .10, .20, .30):
                            continue
                        teacher = evaluate(None, network, graph, pairs, policy="teacher")
                        for baseline in ("static_route", "nominal_greedy", "two_hop_greedy", "random"):
                            values = evaluate(None, network, graph, pairs, policy=baseline)
                            rows.append({**context, "policy": baseline, "source": "none", "training_seed": -1,
                                         "teacher_service_rate": teacher["service_rate"], **values})
                        rows.append({**context, "policy": "teacher", "source": "global", "training_seed": -1,
                                     "teacher_service_rate": teacher["service_rate"], **teacher})
                        for seed in args.seeds:
                            candidates = (
                                ("in_domain", target, models[(target, seed, "full")]),
                                ("zero_shot", source, models[(source, seed, "full")]),
                                ("target_only_short", target, models[(target, seed, "short")]),
                                ("fine_tuned", source, adapted[(source, target, seed)]),
                            )
                            for label, origin, model in candidates:
                                before = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
                                values = evaluate(model, network, graph, pairs)
                                after = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
                                if before != after:
                                    raise RuntimeError("Evaluation changed model weights.")
                                rows.append({**context, "policy": label, "source": origin, "training_seed": seed,
                                             "teacher_service_rate": teacher["service_rate"], **values})
                            if fraction == .10 and scope == "edge":
                                model = models[(source, seed, "full")]
                                for label, radius, mask in (("two_hop", 2, False), ("one_hop_at_test", 1, False),
                                                            ("nominal_prior_masked_at_test", 2, True)):
                                    values = evaluate(model, network, graph, pairs, radius=radius, mask_prior=mask)
                                    observation_rows.append({**context, "condition": label, "source": source,
                                                             "training_seed": seed, **values})
                        print(json.dumps({"evaluated": context}), flush=True)
        pd.DataFrame(rows).to_csv(output / "policy_results.csv", index=False)
        pd.DataFrame(structural).to_csv(output / "structural_results.csv", index=False)
        pd.DataFrame(observation_rows).to_csv(output / "observation_sensitivity.csv", index=False)
    policy = pd.DataFrame(rows)
    structure = pd.DataFrame(structural)
    sensitivity = pd.DataFrame(observation_rows)
    # Pool failed and successful OD outcomes; do not average undefined per-case ratios.
    summary = policy.groupby(["network", "policy", "source"], as_index=False).agg(
        mean_service_rate=("service_rate", "mean"),
        mean_teacher_service_rate=("teacher_service_rate", "mean"),
        evaluation_rows=("service_rate", "size"),
    )
    summary["teacher_relative_service"] = (
        summary.mean_service_rate / summary.mean_teacher_service_rate.replace(0, np.nan))
    by_seed = policy[policy.training_seed >= 0].groupby(
        ["network", "policy", "source", "training_seed"], as_index=False).agg(
            service_rate=("service_rate", "mean"),
            teacher_service_rate=("teacher_service_rate", "mean"))
    by_seed.to_csv(output / "policy_by_training_seed.csv", index=False)
    variation = by_seed.groupby(["network", "policy", "source"], as_index=False).agg(
        training_seed_std=("service_rate", "std"), training_seed_count=("training_seed", "size"))
    summary = summary.merge(variation, on=["network", "policy", "source"], how="left")
    if (policy.service_rate > policy.teacher_service_rate + 1e-10).any():
        raise RuntimeError("A local policy exceeds the matched global reachability oracle.")
    summary.to_csv(output / "policy_summary.csv", index=False)
    auc_rows = []
    for key, group in structure.groupby(["network", "scope", "attack"]):
        curve = group.groupby("fraction").mean(numeric_only=True)
        for metric in ("largest_weak_component_fraction", "reachable_od_fraction"):
            auc_rows.append({"network": key[0], "scope": key[1], "attack": key[2], "metric": metric,
                             "normalized_auc_0_to_0_5": float(trapezoid(curve[metric], curve.index) / .5)})
    pd.DataFrame(auc_rows).to_csv(output / "robustness_auc.csv", index=False)
    make_plots(policy, structure, sensitivity, figures)
    write_findings(summary, output)
    print("RESULTS:", output, flush=True)


def make_plots(policy, structure, sensitivity, output):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .22})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for row, network in enumerate(("airline", "rail")):
        for col, scope in enumerate(("node", "edge")):
            ax = axes[row, col]
            selected = structure[(structure.network == network) & (structure.scope == scope)]
            for kind, color in (("random", "#2166ac"), ("targeted", "#b2182b")):
                group = selected[selected.attack == kind].groupby("fraction").mean(numeric_only=True)
                ax.plot(group.index, group.largest_weak_component_fraction, "o-", color=color, label=kind + ": LCC")
                ax.plot(group.index, group.reachable_od_fraction, "s--", color=color, label=kind + ": OD reachability")
            ax.set_title(f"{network.title()} / {scope} removal")
            ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("Fraction removed")
            ax.set_ylabel("Fraction of original network / fixed ODs")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "network_robustness.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for col, target in enumerate(("airline", "rail")):
        selected = policy[(policy.network == target) & (policy.fraction == .10)]
        order = ["teacher", "static_route", "two_hop_greedy", "nominal_greedy", "in_domain",
                 "zero_shot", "target_only_short", "fine_tuned"]
        means = selected.groupby("policy").service_rate.mean()
        axes[col].bar(range(len(order)), [means[k] for k in order],
                      color=["#333333", "#666666", "#999999", "#bbbbbb", "#2166ac", "#d6604d", "#92c5de", "#f4a582"])
        axes[col].set_xticks(range(len(order)), [k.replace("_", "\n") for k in order], fontsize=8)
        axes[col].set_ylim(0, 1.05)
        axes[col].set_title(f"Target: {target} / 10% attacks")
        axes[col].set_ylabel("Held-out route completion rate")
    fig.tight_layout()
    fig.savefig(output / "transfer_policy_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for index, metric in enumerate(("service_rate", "relative")):
        matrix = np.zeros((2, 2))
        for i, source in enumerate(("airline", "rail")):
            for j, target in enumerate(("airline", "rail")):
                label = "in_domain" if source == target else "zero_shot"
                group = policy[(policy.network == target) & (policy.policy == label) & (policy.fraction == .10)]
                value = group.service_rate.mean()
                if metric == "relative":
                    value /= max(group.teacher_service_rate.mean(), 1e-12)
                matrix[i, j] = value
        image = axes[index].imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
        for i in range(2):
            for j in range(2):
                axes[index].text(j, i, f"{matrix[i,j]:.1%}", ha="center", va="center",
                                 color="white" if matrix[i,j] > .65 else "black", fontsize=14)
        axes[index].set_xticks([0, 1], ["Airline", "Rail"])
        axes[index].set_yticks([0, 1], ["Airline", "Rail"])
        axes[index].set_xlabel("Test network")
        axes[index].set_ylabel("Training network")
        axes[index].set_title("Completion rate" if metric == "service_rate" else "Fraction of global teacher service")
        axes[index].grid(False)
        fig.colorbar(image, ax=axes[index], shrink=.8)
    fig.suptitle("Frozen-policy transfer / 10% attacks; mean over matched conditions")
    fig.tight_layout()
    fig.savefig(output / "frozen_transfer_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sensitivity.groupby(["network", "condition"]).service_rate.mean().unstack(0).plot.bar(ax=ax)
    ax.set_ylabel("Frozen zero-shot route completion rate")
    ax.set_xlabel("Test-time information restriction")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output / "information_sensitivity.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for row, network in enumerate(("airline", "rail")):
        for col, attack_type in enumerate(("random", "targeted")):
            selected = policy[(policy.network == network) & (policy.attack == attack_type)]
            ax = axes[row, col]
            for name, color in (("teacher", "#333333"), ("static_route", "#555555"), ("two_hop_greedy", "#888888"),
                                ("in_domain", "#2166ac"), ("zero_shot", "#b2182b"),
                                ("fine_tuned", "#ef8a62")):
                curve = selected[selected.policy == name].groupby("fraction").service_rate.mean()
                ax.plot(curve.index, curve.values, "o-", label=name.replace("_", " "), color=color)
            ax.set_title(f"{network.title()} / {attack_type} attacks")
            ax.set_xlabel("Removed fraction (node/edge conditions averaged)")
            ax.set_ylabel("Held-out route completion")
            ax.set_ylim(-.03, 1.03)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "routing_robustness.png", dpi=180)
    plt.close(fig)


def write_findings(summary, output):
    lines = [
        "TransNet: first reproducible topology-transfer results",
        "",
        "Task: local directed hop routing on two observed network topologies.",
        "This is separate from the older airline timetable/capacity experiments.",
        "The graph policy uses a declared intact-topology routing prior.",
        "Zero-shot checkpoints were selected only with source validation data.",
        "Fine tuning and short target-only controls share target training episodes.",
        "No test episodes update any policy weights.",
        "Structural denominators are fixed to the original graph and fixed OD set.",
        "",
        summary.to_string(index=False),
        "",
        "Interpretation limits:",
        "- Results concern the supplied airline and Tube graphs, not all transport networks.",
        "- TfL topology does not provide observed rail capacity, passenger load, or delays.",
        "- Targeted removal is ranked once on the intact network.",
        "- Teacher solves shortest hop routing per request, not globally optimal batch recovery.",
        "- One-hop and prior-masked plots are test-time sensitivity checks, not separately retrained ablations.",
        "- There are three training seeds by default; do not treat their shared test cases as independent networks.",
    ]
    (output / "FINDINGS.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
