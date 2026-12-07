"""Extend the sealed air/rail topology study to real freight, without retraining sources."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import torch
from transnet import topology_transfer as topo
from transnet import robust_learning as learning
from transnet.freight_transfer import attack, install_bounded_cache, load_freight


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bounded_evaluate(model, network, graph, pairs, policy="student"):
    if model is not None:
        model.eval()
    outcomes = []
    for i, (u, v) in enumerate(pairs):
        outcomes.append(topo.route(model, network, graph, u, v, policy=policy,
            radius=model.method.radius if model is not None else 2,
            mask_prior=model.method.mask_prior if model is not None else False, seed=i))
        topo._OBSERVATIONS.pop(graph, None)
    served_hops = [steps for success, steps, visible in outcomes if success]
    return dict(service_rate=float(np.mean([r[0] for r in outcomes])),
        mean_hops_when_served=float(np.mean(served_hops)) if served_hops else None,
        mean_visible_node_fraction=float(np.mean([r[2] for r in outcomes])),
        od_success=[int(r[0]) for r in outcomes], od_steps=[r[1] for r in outcomes])


def summarize(output):
    rows, structures = [], []
    for path in sorted((output / "evaluation").glob("*.json")):
        value = json.loads(path.read_text())
        if "row" in value:
            rows.append(value["row"])
        else:
            structures.append(value)
    if rows:
        raw = pd.DataFrame(rows)
        raw.to_csv(output / "policy_results.csv", index=False)
        keys = ["source", "network", "scope", "attack", "fraction", "method", "mode", "training_seed"]
        balanced = raw.groupby(keys, as_index=False).mean(numeric_only=True)
        balanced.to_csv(output / "balanced_conditions.csv", index=False)
        seeds = balanced.groupby(["source", "network", "fraction", "method", "mode", "training_seed"], as_index=False).mean(numeric_only=True)
        seeds.groupby(["source", "network", "fraction", "method", "mode"], as_index=False).agg(
            service_rate=("service_rate", "mean"), seed_std=("service_rate", "std"),
            oracle_service_rate=("oracle_service_rate", "mean")).to_csv(output / "summary.csv", index=False)
    if structures:
        pd.DataFrame(structures).to_csv(output / "structural_results.csv", index=False)
    return len(rows), len(structures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["frozen", "freight-train", "reverse", "all"], default="frozen")
    parser.add_argument("--source-study", type=Path, default=ROOT / "outputs/final_study_v2/transfer")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/freight_transfer_v1")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    install_bounded_cache()
    # Preserve original observation and learning behavior; only bound caches.
    learning.attack = attack
    source = args.source_study.resolve()
    old = json.loads((source / "protocol.json").read_text())
    if not (source / "COMPLETED.json").exists():
        raise ValueError("Air/rail source study must be complete")
    for rel, digest in old["code_sha256"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError(f"Sealed source code changed: {rel}")
    config = old["config"]
    networks = topo.load_networks(ROOT)
    networks["freight"] = load_freight(ROOT)
    for name in ("airline", "rail"):
        if networks[name].source_sha256 != old["data_sha256"][name]:
            raise ValueError("Sealed source data changed")
    source_models = {}
    for domain in ("airline", "rail"):
        for method in config["methods"]:
            for seed in config["seeds"]:
                folder = source / "models" / f"{domain}_{method}_{seed}"
                seal = json.loads((folder / "TRAINING_COMPLETE.json").read_text())
                if seal["episodes"] != config["episodes"] or seal["method"] != method:
                    raise ValueError("Source checkpoint does not match protocol")
                model = learning.RoutingNetwork.load(folder / "best.pt")
                if model.method != learning.METHODS[method]:
                    raise ValueError("Source checkpoint information contract mismatch")
                source_models[domain, method, seed] = {"path": str(folder / "best.pt"), "sha256": sha(folder / "best.pt")}
    paths = [Path(__file__), ROOT / "src/transnet/freight_transfer.py", ROOT / "src/transnet/robust_learning.py", ROOT / "src/transnet/topology_transfer.py"]
    protocol = dict(config=config, source_protocol_sha256=sha(source / "protocol.json"),
        source_checkpoints={"/".join(map(str,k)): v for k,v in source_models.items()},
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
        data_sha256={k:n.source_sha256 for k,n in networks.items()},
        freight_metadata_sha256=sha(ROOT / "data/raw/freight_glsn_2018/port 2018.xlsx"),
        freight_source_manifest_sha256=sha(ROOT / "data/raw/freight_glsn_2018/download_manifest.json"),
        task="Shared v2 topology/hop routing only; no empirical capacity or immediate-voyage claim",
        failures="Freight edge attack removes both arcs of one author-defined undirected link; air/rail retain sealed directed-arc protocol. Targeted baseline betweenness, no reranking.",
        splits="Identical source-only checkpoint selection, hashed disjoint OD splits; test pairs seed 2000001, attack seeds 2000100+repeat. No target fitting during frozen evaluation.",
        runtime="One CPU thread; graph observation LRU <=24 entries; clear after each OD. No feature or architecture change.",
        environment={"python":sys.version,"torch":str(torch.__version__),"numpy":np.__version__,"pandas":pd.__version__})
    print("NETWORKS", {k:[len(n.graph),n.graph.number_of_edges()] for k,n in networks.items()}, flush=True)
    if args.check_only:
        print("CHECK PASSED: 36 sealed source checkpoints; freight sources verified; no training or reported test results.")
        return
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    if (output / "protocol.json").exists():
        if json.loads((output / "protocol.json").read_text()) != protocol:
            raise ValueError("Protocol mismatch: use a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Nonempty output has no protocol")
    else:
        atomic_json(output / "protocol.json", protocol)
    (output / "evaluation").mkdir(exist_ok=True)
    atomic_json(output / "test_od_order.json", {k:topo.sample_pairs(n,"test",config["test_pairs"],2000001) for k,n in networks.items()})
    if args.stage in ("all", "frozen"):
        run_evaluation(output, networks, source_models, config, "frozen")
    if args.stage in ("all", "freight-train"):
        for method in config["methods"]:
            for seed in config["seeds"]:
                folder=output / "models" / f"freight_{method}_{seed}"
                if not (folder / "TRAINING_COMPLETE.json").exists():
                    learning.train(networks["freight"],method,config["episodes"],seed,folder,config["validation_pairs"])
        atomic_json(output / "FREIGHT_TRAIN_COMPLETE.json", {"models":18,"episodes_each":config["episodes"]})
    if args.stage in ("all", "reverse"):
        models={}
        for method in config["methods"]:
            for seed in config["seeds"]:
                folder=output / "models" / f"freight_{method}_{seed}"
                seal=json.loads((folder / "TRAINING_COMPLETE.json").read_text())
                if seal["episodes"] != config["episodes"] or seal["method"] != method:
                    raise ValueError("Freight training budget mismatch")
                models["freight",method,seed]={"path":str(folder/"best.pt"),"sha256":sha(folder/"best.pt")}
        atomic_json(output / "freight_checkpoint_manifest.json", {"/".join(map(str,k)):v for k,v in models.items()})
        run_evaluation(output, networks, models, config, "reverse")


def run_evaluation(output, networks, models, config, stage):
    targets=["freight"] if stage=="frozen" else ["airline","rail","freight"]
    expected=0
    for name in targets:
        network=networks[name]
        pairs=topo.sample_pairs(network,"test",config["test_pairs"],2000001)
        for scope in ("node","edge"):
            for kind in ("random","targeted"):
                for fraction in config["fractions"]:
                    repeats=config["random_repeats"] if kind=="random" and fraction>0 else 1
                    for repeat in range(repeats):
                        context=dict(network=name,scope=scope,attack=kind,fraction=fraction,repeat=repeat)
                        key=f"{name}_{scope}_{kind}_{fraction:.3f}_{repeat}"
                        graph=attack(network,scope,kind,fraction,2000100+repeat)
                        structure=output/"evaluation"/f"structure_{key}.json"
                        if not structure.exists():
                            atomic_json(structure,{**context,**topo.topology_metrics(network,graph,pairs)})
                        oracle=bounded_evaluate(None,network,graph,pairs,"teacher")["service_rate"]
                        candidates=[("baseline",m,-1,None) for m in ("teacher","static_route","nominal_greedy","two_hop_greedy","random")]
                        candidates.extend((src,m,s,record) for (src,m,s),record in models.items())
                        for src,method,seed,record in candidates:
                            path=output/"evaluation"/f"policy_{key}_{src}_{method}_{seed}.json"
                            expected+=1
                            if path.exists():
                                saved=json.loads(path.read_text())["row"]
                                if saved["oracle_service_rate"] != oracle:
                                    raise ValueError("Saved oracle mismatch")
                                continue
                            model=learning.RoutingNetwork.load(record["path"]) if record else None
                            before=learning.fingerprint(model) if model is not None else None
                            result=bounded_evaluate(model,network,graph,pairs,method if record is None else "student")
                            if model is not None and before!=learning.fingerprint(model):
                                raise RuntimeError("Frozen weights changed")
                            if result["service_rate"]>oracle+1e-12:
                                raise RuntimeError("Policy exceeds reachability oracle")
                            row={**context,"source":src,"method":method,"training_seed":seed,
                                "mode":"baseline" if record is None else "in_domain" if src==name else "zero_shot",
                                "oracle_service_rate":oracle,**result}
                            atomic_json(path,{"row":row,"checkpoint_sha256":record["sha256"] if record else None})
                        print("COMPLETE CONTEXT",stage,key,flush=True)
                        summarize(output)
    count,structures=summarize(output)
    atomic_json(output/f"{stage.upper()}_COMPLETE.json",dict(expected_policy_units=expected,total_saved_policy_units=count,total_structural_contexts=structures,finished_unix=time.time()))


if __name__=="__main__":
    main()
