"""Run the complete v2 transfer matrix; resume sealed training/evaluation units."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import networkx as nx
import scipy

from transnet.robust_learning import METHODS, RoutingNetwork, fingerprint, train
from transnet.topology_transfer import load_networks, attack, sample_pairs, evaluate, topology_metrics

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def experiment_manifest(config, networks):
    paths = [ROOT / "src/transnet/robust_learning.py", ROOT / "src/transnet/topology_transfer.py",
             Path(__file__).resolve()]
    return {"config": config, "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "data_sha256": {name: n.source_sha256 for name, n in networks.items()},
            "environment": {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__, "networkx": nx.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
            "claims": "Topology routing only. RL is Double DQN; BC is online teacher imitation. No rail capacity claim.",
            "information": "Static nominal topology prior; current failures within trained radius only.",
            "targeted": "Baseline betweenness ranking, not adaptive reranking.",
            "split": "Disjoint OD train/validation/test; separate random-attack seed bands.",
            "fairness": "Same scenario stream and episode budget; updates and teacher queries are recorded, not assumed equal."}


def validate_config(c):
    needed = {"episodes", "adapt_episodes", "seeds", "test_pairs", "random_repeats", "methods", "fractions", "validation_pairs"}
    if set(c) != needed:
        raise ValueError(f"Config keys must be exactly {sorted(needed)}")
    if any(c[k] < 1 for k in ["episodes", "adapt_episodes", "test_pairs", "random_repeats", "validation_pairs"]):
        raise ValueError("Run sizes must be positive")
    if len(set(c["seeds"])) != len(c["seeds"]) or len(c["seeds"]) < 3:
        raise ValueError("Formal comparison requires at least three distinct training seeds")
    if set(c["methods"]) != set(METHODS):
        raise ValueError("Complete study requires every registered method/ablation")
    if not {0., .05, .1, .2, .3}.issubset(c["fractions"]) or any(not 0 <= x <= 1 for x in c["fractions"]):
        raise ValueError("Include 0/5/10/20/30 percent; all fractions must be within [0,1]")


def finish(rows, structures, output):
    raw = pd.DataFrame(rows)
    raw.to_csv(output / "policy_results.csv", index=False)
    pd.DataFrame(structures).to_csv(output / "structural_results.csv", index=False)
    keys = ["network", "scope", "attack", "fraction", "method", "mode", "training_seed"]
    balanced = raw.groupby(keys, as_index=False).mean(numeric_only=True)
    balanced.to_csv(output / "balanced_conditions.csv", index=False)
    seed = balanced.groupby(["network", "fraction", "method", "mode", "training_seed"], as_index=False).agg(
        service_rate=("service_rate", "mean"), oracle_rate=("oracle_service_rate", "mean"),
        mean_visible_node_fraction=("mean_visible_node_fraction", "mean"))
    seed["oracle_fraction"] = seed.service_rate / seed.oracle_rate.replace(0, np.nan)
    seed.to_csv(output / "by_seed.csv", index=False)
    summary = seed.groupby(["network", "fraction", "method", "mode"], as_index=False).agg(
        service_rate=("service_rate", "mean"), seed_std=("service_rate", "std"),
        oracle_rate=("oracle_rate", "mean"), oracle_fraction=("oracle_fraction", "mean"))
    summary.to_csv(output / "summary.csv", index=False)
    if (raw.service_rate > raw.oracle_service_rate + 1e-10).any():
        raise RuntimeError("Policy exceeded its matched reachability oracle")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    for mode in ["zero_shot", "in_domain"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, name in zip(axes, ["airline", "rail"]):
            selected = summary[(summary.network == name) & (summary["mode"] == mode)]
            for method, group in selected.groupby("method"):
                ax.errorbar(group.fraction, group.service_rate, yerr=group.seed_std.fillna(0),
                            marker="o", capsize=2, label=method)
            for method in ["static_route", "two_hop_greedy", "teacher"]:
                group = summary[(summary.network == name) & (summary.method == method)]
                ax.plot(group.fraction, group.service_rate, "--", label=method)
            ax.set(title=f"{name}: {mode}", xlabel="Fraction removed", ylabel="Held-out route completion", ylim=(-.03, 1.03))
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / f"{mode}_robustness.png", dpi=180)
        plt.close(fig)
    (output / "READ_RESULTS.txt").write_text(
        "Actual completed v2 results. See summary.csv and by_seed.csv.\n"
        "Compare MLP/GNN, BC/RL/guided, separately retrained one-hop/no-prior models.\n"
        "Fine-tuned and short target-only modes share exogenous target scenario budgets.\n"
        "Zero-shot uses source-only checkpoint selection. 30% severity is unseen in training.\n"
        "Same episode budgets do not mean identical optimizer updates; see TRAINING_COMPLETE files.\n"
        "A larger radius can reveal much more of the airline graph; inspect visibility columns.\n"
        "Report a model win only if present against matched strong heuristics; include seed variation.\n",
        encoding="utf-8")
    from scipy.integrate import trapezoid
    structural = pd.DataFrame(structures)
    area_rows = []
    for key, group in structural.groupby(["network", "scope", "attack"]):
        curve = group.groupby("fraction").mean(numeric_only=True)
        width = float(curve.index.max() - curve.index.min())
        for metric in ["largest_weak_component_fraction", "reachable_od_fraction"]:
            area_rows.append(dict(network=key[0], scope=key[1], attack=key[2], metric=metric,
                normalized_auc=float(trapezoid(curve[metric], curve.index) / width)))
    pd.DataFrame(area_rows).to_csv(output / "structural_auc.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    names = list(METHODS)
    for ax, domain in zip(axes, ["airline", "rail"]):
        selected = summary[(summary.network == domain) & (summary.fraction == .1)]
        for offset, mode in [(-.18, "in_domain"), (.18, "zero_shot")]:
            group = selected[selected["mode"] == mode].set_index("method").loc[names]
            ax.bar(np.arange(len(names))+offset, group.service_rate, width=.36,
                   yerr=group.seed_std.fillna(0), capsize=2, label=mode)
        ax.set_xticks(range(len(names)), [name.replace("_", "\n") for name in names], fontsize=8)
        ax.set(title=domain, ylabel="Route completion at 10% failures", ylim=(0,1.03))
        ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "method_ablation_10pct.png", dpi=180)
    plt.close(fig)
    return len(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final_transfer_v2.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/final_transfer_v2"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    validate_config(config)
    networks = load_networks(ROOT)
    if any(config["test_pairs"] > len(n.splits["test"]) or config["validation_pairs"] > len(n.splits["validation"]) for n in networks.values()):
        raise ValueError("Requested sample exceeds available disjoint OD split")
    manifest = experiment_manifest(config, networks)
    print(json.dumps({"networks": {k: [len(n.graph), n.graph.number_of_edges()] for k,n in networks.items()},
                      "full_training_runs": 2 * len(config["methods"]) * len(config["seeds"]),
                      "adaptation_and_controls": 8 * len(config["seeds"]), "config": config}), flush=True)
    if args.check_only:
        print("CHECK PASSED; no training or reported results were produced.")
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Resume refused: configuration/code/data/environment changed. Use a fresh output.")
    else:
        if any(output.iterdir()):
            raise ValueError("Refusing to adopt a nonempty output without a protocol")
        atomic_json(protocol, manifest)
    if (output / "COMPLETED.json").exists():
        print("This exact experiment is already complete:", output)
        return
    models = {}
    for domain, network in networks.items():
        for method in config["methods"]:
            for seed in config["seeds"]:
                folder = output / "models" / f"{domain}_{method}_{seed}"
                if (folder / "TRAINING_COMPLETE.json").exists():
                    model = RoutingNetwork.load(folder / "best.pt")
                else:
                    model = train(network, method, config["episodes"], seed, folder, config["validation_pairs"])
                models[domain, method, seed] = model
    for domain in networks:
        for seed in config["seeds"]:
            streams = {json.loads((output / "models" / f"{domain}_{method}_{seed}" /
                       "TRAINING_COMPLETE.json").read_text())["scenario_sha256"] for method in config["methods"]}
            if len(streams) != 1:
                raise RuntimeError("Methods received different exogenous source training scenarios")
    adaptations = {}
    for target, network in networks.items():
        source = next(name for name in networks if name != target)
        for method in ["mlp_guided", "gnn_guided"]:
            for seed in config["seeds"]:
                streams = []
                for mode in ["target_only_short", "fine_tuned"]:
                    folder = output / "models" / f"{source}_to_{target}_{method}_{mode}_{seed}"
                    initial = models[source, method, seed] if mode == "fine_tuned" else None
                    if (folder / "TRAINING_COMPLETE.json").exists():
                        model = RoutingNetwork.load(folder / "best.pt")
                    else:
                        model = train(network, method, config["adapt_episodes"], seed + 1000, folder,
                                      config["validation_pairs"], initial=initial)
                    adaptations[target, method, seed, mode] = model
                    streams.append(json.loads((folder / "TRAINING_COMPLETE.json").read_text())["scenario_sha256"])
                if streams[0] != streams[1]:
                    raise RuntimeError("Adaptation and control scenario streams differ")
    atomic_json(output / "test_od_order.json", {name: sample_pairs(network, "test", config["test_pairs"], 2000001)
                for name, network in networks.items()})
    chunks = output / "evaluation"
    chunks.mkdir(exist_ok=True)
    rows, structures, count = [], [], 0
    for name, network in networks.items():
        source = next(domain for domain in networks if domain != name)
        pairs = sample_pairs(network, "test", config["test_pairs"], 2000001)
        for scope in ["node", "edge"]:
            for kind in ["random", "targeted"]:
                for fraction in config["fractions"]:
                    repeats = config["random_repeats"] if kind == "random" and fraction > 0 else 1
                    for repeat in range(repeats):
                        path = chunks / f"{name}_{scope}_{kind}_{fraction:.3f}_{repeat}.json"
                        if path.exists():
                            saved = json.loads(path.read_text())
                        else:
                            graph = attack(network, scope, kind, fraction, 2000100 + repeat)
                            context = dict(network=name, scope=scope, attack=kind, fraction=fraction, repeat=repeat)
                            oracle = evaluate(None, network, graph, pairs, policy="teacher", include_details=True)["service_rate"]
                            batch = []
                            for method in ["teacher", "static_route", "nominal_greedy", "two_hop_greedy", "random"]:
                                batch.append({**context, "method": method, "mode": "baseline", "training_seed": -1,
                                              "oracle_service_rate": oracle, **evaluate(None, network, graph, pairs, policy=method, include_details=True)})
                            for method in config["methods"]:
                                for seed in config["seeds"]:
                                    candidates = [("in_domain", models[name, method, seed]),
                                                  ("zero_shot", models[source, method, seed])]
                                    if method in ["mlp_guided", "gnn_guided"]:
                                        candidates.extend((mode, adaptations[name, method, seed, mode])
                                                          for mode in ["target_only_short", "fine_tuned"])
                                    for mode, model in candidates:
                                        before = fingerprint(model)
                                        values = evaluate(model, network, graph, pairs, radius=model.method.radius,
                                                          mask_prior=model.method.mask_prior, include_details=True)
                                        if before != fingerprint(model):
                                            raise RuntimeError("Evaluation changed frozen weights")
                                        batch.append({**context, "method": method, "mode": mode, "training_seed": seed,
                                                      "oracle_service_rate": oracle, **values})
                            saved = {"structure": {**context, **topology_metrics(network, graph, pairs)}, "rows": batch}
                            atomic_json(path, saved)
                        expected = 5 + len(config["seeds"]) * (2 * len(config["methods"]) + 4)
                        if len(saved["rows"]) != expected:
                            raise RuntimeError("Incomplete evaluation chunk")
                        rows.extend(saved["rows"])
                        structures.append(saved["structure"])
                        count += 1
                        print("Evaluated:", path.name, flush=True)
    total = finish(rows, structures, output)
    atomic_json(output / "COMPLETED.json", {"evaluation_contexts": count, "policy_rows": total,
                "training_runs": len(models) + len(adaptations), "finished_at_unix": time.time()})
    print("COMPLETE:", output)


if __name__ == "__main__":
    main()
