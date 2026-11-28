"""Train source-only shared capacity students and freeze a three-domain matrix."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
import numpy as np
import pandas as pd
import torch
from transnet import topology_transfer as topo
from transnet.freight_transfer import load_freight
from transnet.capacity_student import CapacityMLP
from transnet.unified_capacity_domain import CapacityReservationDomain,SCHEMA
from transnet.unified_capacity_study import METHODS,profile,scenario,evaluate,fingerprint

CONFIG=dict(seeds=[42,43,44],train_batches=40,train_requests=64,test_requests=64,
    demand_pool=16,validation_every=4,methods=list(METHODS),fractions=[0.,.05,.1,.2,.3],
    pressures=[.25,.5,1.],random_repeats=5,alpha=.001,discount=1.,hidden_size=24,teacher_weight=.2)


def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8");temporary.replace(path)


def dump(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as handle:pickle.dump(value,handle,protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load(path):
    # Only files produced locally by this manifest-sealed run are loaded.
    with path.open("rb") as handle:return pickle.load(handle)


def make_case(network,profiles,split,seed,scope,kind,fraction,pressure,requests):
    return scenario(network,*profiles[network.name],split,seed,scope,kind,fraction,pressure,
        requests=requests,pool_size=CONFIG["demand_pool"])


def train(network,profiles,method,seed,folder,protocol_sha):
    folder.mkdir(parents=True,exist_ok=True)
    contract=dict(protocol_sha256=protocol_sha,method=method,source=network.name,seed=seed)
    if (folder/"TRAINING_COMPLETE.json").exists():
        if json.loads((folder/"TRAINING_COMPLETE.json").read_text())["contract"]!=contract:
            raise ValueError("Completed source training contract mismatch")
        return
    model=CapacityMLP(hidden_size=CONFIG["hidden_size"],alpha=CONFIG["alpha"],discount=CONFIG["discount"],seed=seed)
    rng=random.Random(seed);start=0;history=[];best=-float("inf");updates=queries=0;scenarios=[]
    if (folder/"resume.pkl").exists():
        state=load(folder/"resume.pkl")
        if state["contract"]!=contract:raise ValueError("Resume contract changed")
        model,rng,start,history,best,updates,queries=(state[k] for k in ("model","rng","batch","history","best","updates","queries"))
        scenarios=state["scenarios"]
    radius,mask,guided=METHODS[method]
    for batch in range(start,CONFIG["train_batches"]):
        scope=rng.choice(["node","edge"]);kind=rng.choice(["random","targeted"])
        fraction=rng.choice([0.,.05,.1,.2]);pressure=rng.choice(CONFIG["pressures"]);case_seed=rng.randrange(1000000)
        scenarios.append([scope,kind,fraction,pressure,case_seed])
        case=make_case(network,profiles,"train",case_seed,scope,kind,fraction,pressure,CONFIG["train_requests"])
        env=CapacityReservationDomain(network.graph,case,radius=radius,mask=mask,
            progress_prior="local" if method=="guided_local_progress" else "nominal")
        epsilon=max(.05,.3*(1-batch/CONFIG["train_batches"]))
        for origin,destination in case.requests:
            observation=env.begin_request(origin,destination)
            while not env.done:
                if guided:
                    model.imitate(observation,env.teacher_next_action(),weight=CONFIG["teacher_weight"]);queries+=1
                action=model.choose(observation,epsilon)
                next_observation,reward,done,_=env.step(action)
                model.update(observation,action,reward,next_observation,done);updates+=1
                if not all(np.isfinite(values).all() for values in (model.hidden,model.output,model.hidden_bias,np.asarray([model.output_bias]))):
                    raise RuntimeError("Non-finite capacity model; refuse to seal")
                observation=next_observation
        env.assert_capacity_invariant()
        if (batch+1)%CONFIG["validation_every"]==0 or batch+1==CONFIG["train_batches"]:
            scores=[]
            for i,(vscope,vkind,pressure) in enumerate((a,b,p) for a,b in [("edge","random"),("node","targeted")] for p in CONFIG["pressures"]):
                case=make_case(network,profiles,"validation",1000001+i,vscope,vkind,.1,pressure,32)
                result=evaluate(network,case,"student",model,method)
                score=result["served_fraction"]-.01*(result["total_cost"]+result["total_delay"])/32
                scores.append(score)
            value=float(np.mean(scores))
            history.append(dict(batch=batch+1,validation_utility=value,updates=updates,teacher_queries=queries))
            if value>best:
                best=value
                dump(folder/"best.pkl",dict(schema=SCHEMA,contract=contract,model=model,selected_batch=batch+1,validation_utility=best))
            atomic_json(folder/"history.json",history)
            print("CAPACITY TRAIN",network.name,method,seed,history[-1],flush=True)
        dump(folder/"resume.pkl",dict(contract=contract,model=model,rng=rng,batch=batch+1,
            history=history,best=best,updates=updates,queries=queries,scenarios=scenarios))
        pause=os.environ.get("TRANSNET_PAUSE_REQUEST")
        if pause and Path(pause).exists():raise SystemExit(75)
    best_payload=load(folder/"best.pkl")
    atomic_json(folder/"TRAINING_COMPLETE.json",dict(contract=contract,requests=CONFIG["train_batches"]*CONFIG["train_requests"],
        updates=updates,teacher_queries=queries,best_validation_utility=best,
        scenario_sha256=hashlib.sha256(json.dumps(scenarios).encode()).hexdigest(),
        selected_weight_fingerprint=fingerprint(best_payload["model"])))


def summarize(output):
    rows=[json.loads(path.read_text())["row"] for path in sorted((output/"evaluation").glob("*.json"))]
    if not rows:return 0
    raw=pd.DataFrame(rows);raw.to_csv(output/"policy_results.csv",index=False)
    keys=["source","network","scope","attack","fraction","pressure","method","mode","training_seed"]
    balanced=raw.groupby(keys,as_index=False).mean(numeric_only=True)
    balanced.to_csv(output/"balanced_conditions.csv",index=False)
    seeds=balanced.groupby(["source","network","fraction","pressure","method","mode","training_seed"],as_index=False).mean(numeric_only=True)
    seeds.groupby(["source","network","fraction","pressure","method","mode"],as_index=False).agg(
        served_fraction=("served_fraction","mean"),seed_std=("served_fraction","std"),
        total_cost=("total_cost","mean"),total_delay=("total_delay","mean"),
        consumed_capacity_units=("consumed_capacity_units","mean")).to_csv(output/"summary.csv",index=False)
    return len(rows)


def test_all(networks,profiles,output,protocol_sha):
    models={}
    for source in networks:
        for method in CONFIG["methods"]:
            for seed in CONFIG["seeds"]:
                folder=output/"models"/f"{source}_{method}_{seed}"
                if not (folder/"TRAINING_COMPLETE.json").exists():raise ValueError("Full source training is required before final tests")
                payload=load(folder/"best.pkl")
                seal=json.loads((folder/"TRAINING_COMPLETE.json").read_text())
                expected_contract=dict(protocol_sha256=protocol_sha,method=method,source=source,seed=seed)
                if seal["contract"]!=expected_contract or payload["contract"]!=expected_contract or fingerprint(payload["model"])!=seal["selected_weight_fingerprint"]:
                    raise ValueError("Selected source model does not match its training seal")
                if payload["schema"]!=SCHEMA or payload["contract"]["protocol_sha256"]!=protocol_sha:
                    raise ValueError("Incompatible source checkpoint")
                models[source,method,seed]=payload["model"]
    expected=contexts=0
    for name,network in networks.items():
        for scope in ("node","edge"):
            for kind in ("random","targeted"):
                for fraction in CONFIG["fractions"]:
                    repeats=CONFIG["random_repeats"] if kind=="random" and fraction>0 else 1
                    for pressure in CONFIG["pressures"]:
                        for repeat in range(repeats):
                            context=dict(network=name,scope=scope,attack=kind,fraction=fraction,pressure=pressure,repeat=repeat)
                            key=f"{name}_{scope}_{kind}_{fraction:.3f}_{pressure:.2f}_{repeat}"
                            case=make_case(network,profiles,"test",2000100+repeat,scope,kind,fraction,pressure,CONFIG["test_requests"])
                            candidates=[("baseline",p,-1,None) for p in ("static_route","two_hop_multi_factor","global_teacher","global_teacher_unbounded")]
                            candidates.extend((source,method,seed,model) for (source,method,seed),model in models.items())
                            for source,method,seed,model in candidates:
                                expected+=1
                                path=output/"evaluation"/f"{key}_{source}_{method}_{seed}.json"
                                if path.exists():continue
                                result=evaluate(network,case,"student" if model is not None else method,model,method if model is not None else "guided_two_hop")
                                row={**context,"source":source,"method":method,"training_seed":seed,
                                    "mode":"baseline" if model is None else "in_domain" if source==name else "zero_shot",**result}
                                atomic_json(path,{"row":row,"checkpoint_fingerprint":fingerprint(model) if model is not None else None})
                                pause=os.environ.get("TRANSNET_PAUSE_REQUEST")
                                if pause and Path(pause).exists():raise SystemExit(75)
                            contexts+=1
                            print("CAPACITY TEST",key,flush=True)
        summarize(output)
    count=summarize(output)
    if count!=expected:raise RuntimeError("Incomplete capacity test matrix")
    atomic_json(output/"TEST_COMPLETE.json",dict(contexts=contexts,policy_units=count,models=len(models),finished_unix=time.time()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["train","test","all"],default="all")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/unified_capacity_v1")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args();torch.set_num_threads(1)
    networks=topo.load_networks(ROOT);networks["freight"]=load_freight(ROOT)
    profiles={k:profile(ROOT,n) for k,n in networks.items()}
    files=[Path(__file__)]+[ROOT/"src/transnet"/p for p in ("unified_capacity_domain.py","unified_capacity_study.py","capacity_student.py","domains.py","decision_contract.py","topology_transfer.py","freight_transfer.py")]
    protocol=dict(schema=SCHEMA,config=CONFIG,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        data_sha256={k:n.source_sha256 for k,n in networks.items()},
        profile_sha256={k:hashlib.sha256(repr((sorted(cap.items()),sorted(cost.items()))).encode()).hexdigest() for k,(cap,cost) in profiles.items()},
        environment=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__),
        task="Sequential unit-flow route reservations; success commits capacity, rejected plans rollback; earlier served flows retain resources.",
        learning="Online semi-gradient neural Q learning; 24-unit ReLU MLP with biases (769 parameters), source-teacher cross-entropy weight .2 for guided variants. Discount 1 on finite visited-node routes. Terminal success reward 1-.02*(committed cost+delay), rejection -1, intermediate 0. Batch utility equals (sum rewards+request count)/(2*request count). No replay/target network in this shared task. Source-only validation utility selects each checkpoint.",
        capacity="ALL DOMAINS SIMULATED NORMALIZED FLOW UNITS. Proxy ranks -> 2..8 units. Air flight frequency, freight published weight, rail degree. Background occupancy binomial thinning; pressure=.25/.5/1 means expected remaining proportion. Not observed spare seats/TEU.",
        freight="Shared undirected published service-connectivity resource, not a physical consecutive voyage. Both directions share capacity. Other domains use directed route resources.",
        cost_delay="Nominal cost normalized by own domain p95 (air distance/freight great-circle distance/rail unit link); delay=.4*background_ratio+Uniform(0,.2), explicitly simulated.",
        information="Same six edge features plus pooled first-hop context and candidate-specific visible successor context (30 inputs), explicit REJECT. No raw IDs/domain label as input. Nominal destination distances known. Hard masks apply to both hops. Local-progress ablation replaces nominal progress with BFS on currently visible ego edges, retaining destination identity when locally visible.",
        isolation="Separate hashed OD train/validation/test. All checkpoint selection uses source validation only; target normalization uses nominal covariates, no outcomes. Frozen weights throughout test.",
        controls="Identical batches and failure realizations for all methods/seeds. Sequential full-residual shortest-cost teacher is NOT global batch optimum. Matched unbounded-capacity teacher diagnoses resource effects.",
        evaluation="Repeated flows over 16 held-out OD corridors per 64-unit batch; 30% attack is unseen in training. Report service/cost/delay and capacity consumption separately.")
    print("UNIFIED CAPACITY",dict(models=36,requests_per_model=2560,test_contexts=468,policy_units=18720),flush=True)
    if args.check_only:
        for k,n in networks.items():
            case=make_case(n,profiles,"validation",1000001,"edge","random",.1,.5,16)
            env=CapacityReservationDomain(n.graph,case)
            for method,(radius,mask,guided) in METHODS.items():
                view=CapacityReservationDomain(n.graph,case,radius=radius,mask=mask,
                    progress_prior="local" if method=="guided_local_progress" else "nominal")
                observation=view.begin_request(*case.requests[0])
                values=CapacityMLP(seed=42).values(observation)
                if observation.action_feature_matrix.shape!=(len(observation.local_edges),30) or not np.isfinite(values).all():
                    raise ValueError("Capacity observation/model preflight failed")
            print(k,"scenario and four policy views checked",len(env.remaining),"resources",flush=True)
        print("CHECK PASSED; no training or test results produced")
        return
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    protocol_path=output/"protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol:raise ValueError("Protocol changed; use new output")
    elif any(output.iterdir()):raise ValueError("Nonempty output without protocol")
    else:atomic_json(protocol_path,protocol)
    (output/"models").mkdir(exist_ok=True);(output/"evaluation").mkdir(exist_ok=True)
    digest=hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if args.stage in ("train","all"):
        for name,n in networks.items():
            for method in CONFIG["methods"]:
                for seed in CONFIG["seeds"]:train(n,profiles,method,seed,output/"models"/f"{name}_{method}_{seed}",digest)
        atomic_json(output/"TRAINING_COMPLETE.json",dict(models=36,requests_per_model=2560))
    if args.stage in ("test","all"):test_all(networks,profiles,output,digest)

if __name__=="__main__":main()
