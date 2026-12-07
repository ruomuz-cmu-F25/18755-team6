"""Complete, resumable route-load cascading failure and rerouting study."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transnet.cascading import POLICIES,load_cascade_network,initial_attack,simulate
from run_complete_transfer import atomic_json
ROOT=Path(__file__).resolve().parents[1]


def contexts(config):
    for scope,kind,fraction,tolerance in itertools.product(config["scopes"],config["attacks"],config["fractions"],config["tolerances"]):
        repeats=config["random_repeats"] if kind=="random" and fraction>0 else 1
        for repeat in range(repeats):
            yield dict(scope=scope,attack=kind,fraction=fraction,tolerance=tolerance,repeat=repeat)


def validate(config):
    if set(config["policies"])!=set(POLICIES) or set(config["scopes"])!={"node","edge","compound"} or set(config["attacks"])!={"random","targeted"}:
        raise ValueError("Missing full policy or attack comparison")
    if not {0.,.1,.2,.3}.issubset(config["fractions"]) or any(not 0<=f<=1 for f in config["fractions"]):
        raise ValueError("Require zero/10/20/30 percent attacks")
    if config["max_hops"]<1 or config["random_repeats"]<1 or not config["tolerances"] or min(config["tolerances"])<0:
        raise ValueError("Invalid cascade run sizes")
    weights=config["weights"]
    if set(weights)!={"distance","delay","utilization","connections"} or min(weights.values())<0 or weights["distance"]<=0 or not np.isclose(sum(weights.values()),1):
        raise ValueError("Use declared nonnegative factor weights summing to one; distance must be positive")
    cases=list(contexts(config))
    if len({tuple(c.values()) for c in cases})!=len(cases):
        raise ValueError("Duplicated scenario settings")


def audit_cascade(folder):
    folder=Path(folder)
    protocol=json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
    config=protocol["config"]
    validate(config)
    raw=pd.read_csv(folder/"results.csv")
    keys=["scope","attack","fraction","tolerance","repeat"]
    expected={tuple(c[k] for k in keys)+(policy,) for c in contexts(config) for policy in config["policies"]}
    observed=list(raw[keys+["policy"]].itertuples(index=False,name=None))
    if len(observed)!=len(set(observed)) or set(observed)!=expected:
        raise ValueError("Incomplete cascade matrix")
    numeric=["served_flow_fraction","inaccessible_endpoint_fraction","unadmitted_flow_fraction","secondary_route_failures","cascade_waves"]
    if not np.isfinite(raw[numeric].to_numpy()).all() or not raw.served_flow_fraction.between(0,1).all():
        raise ValueError("Invalid cascade metrics")
    if not np.allclose(raw.served_flow_fraction+raw.inaccessible_endpoint_fraction+raw.unadmitted_flow_fraction,1):
        raise ValueError("Cascade flow accounting is inconsistent")
    if not (raw.final_active_edges+raw.secondary_route_failures==raw.initial_active_edges).all():
        raise ValueError("Cascade failure accounting is inconsistent")
    if ((raw.fraction==0)&((raw.served_flow_fraction<1-1e-9)|(raw.secondary_route_failures!=0))).any():
        raise ValueError("Healthy graph spontaneously cascaded")
    history=pd.read_csv(folder/"round_history.csv")
    trace_keys=keys+["policy"]
    if set(history.groupby(trace_keys).groups)!=expected or history.duplicated(trace_keys+["round"]).any():
        raise ValueError("Missing or duplicate cascade round traces")
    for identity,trace in history.groupby(trace_keys):
        trace=trace.sort_values("round")
        result=raw.set_index(trace_keys).loc[identity]
        if trace.iloc[-1].new_overload_failures!=0 or trace.new_overload_failures.sum()!=result.secondary_route_failures:
            raise ValueError("Cascade trace did not reach a stable state or miscounts trips")
    marker=json.loads((folder/"COMPLETED.json").read_text())
    counts=dict(evaluation_contexts=len(list(contexts(config))),policy_rows=len(expected),training_runs=0)
    if any(marker.get(k)!=v for k,v in counts.items()):
        raise ValueError("Cascade completion marker differs from actual results")
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/final_cascade.json")
    parser.add_argument("--output",type=Path,default=Path("outputs/final_study_v2/cascade"))
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    validate(config)
    network=load_cascade_network(ROOT)
    for _,_,data in network.graph.edges(data=True):
        if not all(np.isfinite(data[k]) for k in ["flow","distance","delay"]) or data["flow"]<=0:
            raise ValueError("Nonfinite route input")
    print("Cascade study:",len(network.graph),"nodes;",len(list(contexts(config))),"contexts;",config["policies"],flush=True)
    if args.check_only:
        print("CHECK PASSED. No cascade experiment was run.")
        return
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    files=[ROOT/"src/transnet/cascading.py",ROOT/"src/transnet/topology_transfer.py",Path(__file__).resolve()]
    protocol={"config":config,"data_sha256":network.source_sha256,
        "code_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "environment":{"python":sys.version,"networkx":nx.__version__,"numpy":np.__version__},
        "flow":"Full fixed OD demand equal to each observed original route's monthly flight count.",
        "capacity":"(1+tolerance) times baseline route flight flow; uncalibrated capacity proxy.",
        "trip":"Overloaded routes become unavailable synchronously, followed by another redistribution round.",
        "order":"Existing valid paths retained; pending unsplittable OD flows served in descending-volume order.",
        "information":"All four heuristics access the current graph. This is not a local RL transfer result.",
        "cost":"Distance proxy, observed positive mean arrival delay, projected utilization, connection count.",
        "literature":"Motter and Lai, PRE 66, 065102 (2002); link-flow adaptation, not a reproduction of their node-betweenness model."}
    if (out/"protocol.json").exists():
        if json.loads((out/"protocol.json").read_text())!=protocol:
            raise ValueError("Changed data/code/config; use a fresh cascade output")
    else:
        if any(out.iterdir()):
            raise ValueError("Nonempty output without matching cascade protocol")
        atomic_json(out/"protocol.json",protocol)
    if (out/"COMPLETED.json").exists():
        audit_cascade(out)
        print("Already complete:",out);return
    chunks=out/"evaluation";chunks.mkdir(exist_ok=True)
    rows=[];histories=[]
    for context in contexts(config):
        graph=initial_attack(network,context["scope"],context["attack"],context["fraction"],3000100+context["repeat"])
        for policy in config["policies"]:
            name="_".join(str(context[k]) for k in ["scope","attack","fraction","tolerance","repeat"])+"_"+policy
            path=chunks/(name+".json")
            if path.exists(): result=json.loads(path.read_text())
            else:
                result={**context,"policy":policy,**simulate(network,graph,context["tolerance"],policy,config["weights"],config["max_hops"])}
                atomic_json(path,result)
            history=result.pop("history")
            rows.append(result)
            histories.extend({**context,"policy":policy,**step} for step in history)
            print("Cascade evaluated:",name,flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/"results.csv",index=False)
    pd.DataFrame(histories).to_csv(out/"round_history.csv",index=False)
    summary=raw.groupby(["scope","attack","fraction","tolerance","policy"],as_index=False).mean(numeric_only=True)
    summary.to_csv(out/"summary.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for column,metric in enumerate(["served_flow_fraction","secondary_route_failures"]):
        for row,kind in enumerate(["random","targeted"]):
            selected=summary[(summary.scope=="compound")&(summary.attack==kind)&(summary.tolerance==config["tolerances"][0])]
            for policy,group in selected.groupby("policy"):
                axes[row,column].plot(group.fraction,group[metric],"o-",label=policy.replace("_"," "))
            axes[row,column].set(title=f"Compound {kind}",xlabel="Initial failure fraction",ylabel=metric.replace("_"," "))
            axes[row,column].legend(fontsize=8);axes[row,column].grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"cascade_robustness.png",dpi=180);plt.close(fig)
    atomic_json(out/"COMPLETED.json",dict(evaluation_contexts=len(list(contexts(config))),policy_rows=len(rows),training_runs=0))
    audit_cascade(out)
    (out/"SCOPE.txt").write_text("Route-load overload cascades; monthly flight-equivalent traffic and tolerance-based capacity.\n"
        "Not observed physical airport failures or calibrated flight-slot/seat capacities.\n"
        "Capacity-aware policies may reject flow to prevent overload; compare unadmitted flow, not failure count alone.\n"
        "Distance and mean delay are proxies; no monetary cost or live weather feed is invented.\n"
        "All cascade heuristics use the same current global graph. Neural/local transfer remains a separate study.\n",encoding="utf-8")
    print("CASCADE COMPLETE:",out)


if __name__=="__main__": main()
