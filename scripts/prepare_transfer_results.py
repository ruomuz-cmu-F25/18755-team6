"""Add a matched fixed-route baseline and prepare balanced presentation results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from run_transfer_robustness import make_plots
from transnet.topology_transfer import attack, evaluate, load_networks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("outputs/final_transfer_20261125"))
    args = parser.parse_args()
    run = args.run.resolve()
    if not (run / "FINDINGS.txt").is_file():
        raise RuntimeError("Complete the training/evaluation run before preparing presentation results.")
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(run / "policy_results.csv")
    structure = pd.read_csv(run / "structural_results.csv")
    sensitivity = pd.read_csv(run / "observation_sensitivity.csv")
    torch.set_num_threads(1)
    networks = load_networks(Path(__file__).resolve().parents[1])
    contexts = ["network", "scope", "attack", "fraction", "attack_seed"]
    baselines = []
    for values in raw[contexts].drop_duplicates().to_dict("records"):
        network = networks[values["network"]]
        pairs = [tuple(pair) for pair in protocol["networks"][network.name]["test_pairs"]]
        graph = attack(network, values["scope"], values["attack"], values["fraction"], values["attack_seed"])
        score = evaluate(None, network, graph, pairs, policy="static_route")
        matched = raw.copy()
        for key, value in values.items():
            matched = matched[matched[key] == value]
        oracle = matched.teacher_service_rate.iloc[0]
        assert score["service_rate"] <= oracle + 1e-10
        baselines.append({**values, "policy": "static_route", "source": "none", "training_seed": -1,
                          "teacher_service_rate": oracle, **score})
    combined = pd.concat([raw[raw.policy != "static_route"], pd.DataFrame(baselines)], ignore_index=True)
    combined.to_csv(run / "policy_results_with_static.csv", index=False)
    keys = ["network", "scope", "attack", "fraction", "policy", "source", "training_seed"]
    # First average attack draws; then scope/attack conditions; then training seeds.
    # This gives random and targeted attacks equal weight despite different draw counts.
    balanced = combined.groupby(keys, as_index=False).mean(numeric_only=True)
    balanced.to_csv(run / "policy_balanced_conditions.csv", index=False)
    subset = balanced[balanced.fraction == .10]
    per_seed = subset.groupby(["network", "policy", "source", "training_seed"], as_index=False).agg(
        service_rate=("service_rate", "mean"), oracle_service_rate=("teacher_service_rate", "mean"))
    per_seed["teacher_relative_service"] = per_seed.service_rate / per_seed.oracle_service_rate.replace(0, np.nan)
    per_seed.to_csv(run / "summary_10pct_by_seed.csv", index=False)
    summary = per_seed.groupby(["network", "policy", "source"], as_index=False).agg(
        service_rate=("service_rate", "mean"), service_seed_std=("service_rate", "std"),
        oracle_service_rate=("oracle_service_rate", "mean"),
        teacher_relative_service=("teacher_relative_service", "mean"),
        runs=("training_seed", "size"))
    summary.to_csv(run / "summary_10pct.csv", index=False)
    assert (combined.service_rate <= combined.teacher_service_rate + 1e-10).all()
    assert (structure.largest_weak_component_fraction <= 1 - np.where(
        structure.scope == "node",
        np.floor(structure.fraction * structure.network.map({name: len(n.graph) for name, n in networks.items()}))
        / structure.network.map({name: len(n.graph) for name, n in networks.items()}),
        0.) + 1e-10).all()

    figure_folder = run / "figures_presentation"
    figure_folder.mkdir(exist_ok=True)
    balanced_sensitivity = sensitivity.groupby(
        ["network", "scope", "attack", "fraction", "condition", "source", "training_seed"],
        as_index=False).mean(numeric_only=True)
    make_plots(balanced, structure, balanced_sensitivity, figure_folder)
    adaptation_plot(per_seed, figure_folder)
    metadata = []
    for checkpoint in sorted((run / "models").glob("*/best_policy.pt")):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        metadata.append({"run": checkpoint.parent.name, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         "schema": payload["schema"], **payload["metadata"]})
    (run / "checkpoint_manifest_complete.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Both target-only and adapted runs see exactly the same expert training paths.
    for target in ("airline", "rail"):
        source = "rail" if target == "airline" else "airline"
        for seed in protocol["seeds"]:
            control = json.loads((run / "models" / f"{target}_short_seed{seed}" / "history.json").read_text())
            adapted = json.loads((run / "models" / f"{source}_to_{target}_adapt_seed{seed}" / "history.json").read_text())
            assert control[-1]["training_steps"] == adapted[-1]["training_steps"]
    (run / "presentation_protocol.json").write_text(json.dumps({
        "parent": "protocol.json", "aggregation": "attack draws -> equal-weight scope/attack conditions -> training seeds",
        "comparison_fraction": .10, "baseline": "original fixed shortest route, checked against each attacked graph",
        "postprocess_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "evaluation_graphs_are_immutable": True,
    }, indent=2), encoding="utf-8")
    lines = [
        "TransNet results for the 2026-11-30 presentation",
        "",
        "Scope: topology-level local routing and structural robustness.",
        "Two real topologies; no claim about observed railway capacity.",
        "The same graph architecture is trained on either domain.",
        "Frozen transfer uses no target parameter updates; nominal topology is a declared routing prior.",
        "The global teacher is the post-failure shortest-hop oracle for a unit request.",
        "At 10% attacks, node/edge and random/targeted conditions have equal weight.",
        "",
    ]
    for target in ("airline", "rail"):
        source = "rail" if target == "airline" else "airline"
        data = summary[summary.network == target].set_index("policy")
        lines.extend([
            f"Target {target} (source for transfer: {source}):",
            f"  Global oracle route completion: {data.loc['teacher','service_rate']:.4f}",
            f"  Fixed pre-failure route: {data.loc['static_route','service_rate']:.4f}",
            f"  Two-hop greedy: {data.loc['two_hop_greedy','service_rate']:.4f}",
            f"  Target-trained graph policy: {data.loc['in_domain','service_rate']:.4f}",
            f"  Frozen zero-shot graph policy: {data.loc['zero_shot','service_rate']:.4f} "
            f"(training-seed std {data.loc['zero_shot','service_seed_std']:.4f}; "
            f"{data.loc['zero_shot','teacher_relative_service']:.1%} of oracle service)",
            f"  Fine-tuned graph policy: {data.loc['fine_tuned','service_rate']:.4f}",
            f"  Matched-budget target-only training: {data.loc['target_only_short','service_rate']:.4f}",
            "",
        ])
    severe = balanced[(balanced.fraction == .30) &
                      balanced.policy.isin(["zero_shot", "teacher", "static_route"])].groupby(
                          ["network", "policy"]).service_rate.mean()
    gains = {}
    for target in ("airline", "rail"):
        values = summary[summary.network == target].set_index("policy").service_rate
        gains[target] = 100 * (values["fine_tuned"] - values["target_only_short"])
    lines.extend([
        "Interpretation and checks:",
        "- Frozen cross-network transfer retains useful routing performance, with directional asymmetry.",
        "- At 10% attacks, the learned policies do not outperform the two-hop greedy baseline.",
        f"- Fine tuning minus matched-budget target-only training: airline {gains['airline']:+.2f}",
        f"  and rail {gains['rail']:+.2f} percentage points; inspect seed variation before claiming benefit.",
        "- Masking the nominal routing prior at test time largely removes airline-to-rail performance.",
        "  The evidence supports transfer conditioned on a topology prior, not prior-free navigation.",
        "- Two hops can expose a large part of the dense airline graph; local radius does not imply",
        "  equal information volume across domains. See mean_visible_node_fraction in the raw CSV.",
        "- Physical fragmentation limits every routing policy; rerouting cannot reconnect components.",
        "",
        "Unseen 30% attack severity (training used at most 20%), equal-weight attack categories:",
        severe.to_string(), "",
        "Network structure and fixed held-out OD path lengths:",
        pd.read_csv(run / "network_statistics.csv").to_string(index=False), "",
        f"Sampling: {protocol['test_pairs']} held-out ODs per network, each nominally at least two hops;",
        f"{len(protocol['seeds'])} training seeds; {protocol['random_attack_repeats']} random attack draws.",
        "Results are descriptive, not significance tests.",
        "All actors have a 64-hop route budget. Teacher sees the current global failure graph;",
        "students have static nominal topology features and local current-failure observations.",
        "",
    ])
    lines.extend(["Network robustness AUC, normalized over attack fractions 0 to 0.5:",
                  pd.read_csv(run / "robustness_auc.csv").to_string(index=False), "",
                  "Read the prior-masking sensitivity figure before attributing performance to learned graph transfer.",
                  "Source and target differ in graph density, path length, and local visible fraction.",
                  "Transfer success on two graphs does not establish generalization to all transportation systems.",
                  "Imitation training is not reinforcement learning; older airline RL experiments are separate.",
                  "A rerouting policy improves functional service, not the physical LCC of the attacked graph.",
                  "Saved figures and CSV files are actual run results; existing prior experiments were not overwritten."])
    (run / "RESULTS_FOR_PRESENTATION.txt").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))
    print("Prepared:", figure_folder)


def adaptation_plot(per_seed, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)
    for i, target in enumerate(("airline", "rail")):
        selected = per_seed[per_seed.network == target]
        for x, label, color in [(0, "target_only_short", "#92c5de"), (1, "fine_tuned", "#ef8a62")]:
            values = selected[selected.policy == label].service_rate
            axes[i].bar(x, values.mean(), yerr=values.std(), capsize=5, color=color)
            axes[i].scatter(np.full(len(values), x), values, color="black", s=18, zorder=3)
        axes[i].set_xticks([0, 1], ["Target only", "Pretrain + fine tune"])
        axes[i].set_title(f"Target: {target}")
        axes[i].set_ylabel("Route completion at 10% attacks")
        axes[i].set_ylim(0, 1)
    fig.suptitle("Matched target-label budget; points are training seeds, bars show mean +/- SD")
    fig.tight_layout()
    fig.savefig(output / "matched_budget_adaptation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
