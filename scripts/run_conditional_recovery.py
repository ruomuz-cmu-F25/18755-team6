"""Isolated matched-budget experiment: pooled vs linked local recovery inputs.

Default: full training and validation, freeze checkpoints. --evaluate-test adds
prespecified held-out testing after selection is frozen. Existing runs untouched.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from transnet.conditional_recovery import METHODS,ConditionalQPolicy,rollout,spare_capacity
from transnet.airline_experiments import BTSOperationalData
from transnet.formal_training import load_operational_split
from run_complete_capacity import episode as base_episode,training_cases,validation_cases,evaluate_models
from run_complete_transfer import atomic_json
ROOT=Path(__file__).resolve().parents[1]


def test_cases(c):
    for date,scope,kind,fraction,repeat in itertools.product(c["test_dates"],["vertex","edge","compound"],
            ["random","targeted"],c["fractions"],range(c["repeats"])):
        if repeat and (kind=="targeted" or fraction==0):continue
        for loss in c["capacity_losses"]:
            for spare in c.get("spare_fractions",[1.]):
                yield {"scenario":dict(date=date,seed=2000100+repeat,failure_scope=scope,failure_type=kind,
                    failure_fraction=fraction,initial_delay_minutes=30),"capacity_loss":loss,"repeat":repeat,"spare_fraction":spare}


def episode(data,payload,config,loss,spare=1.):
    flights,demand=base_episode(data,payload,config,loss)
    return spare_capacity(flights,spare),demand


def baselines(data,case,config):
    from transnet.capacity_study import run_episode
    from transnet.operational_resilience import solve_global_teacher
    flights,demand=episode(data,case["scenario"],config,case["capacity_loss"],case["spare_fraction"])
    teacher=solve_global_teacher(flights,demand)
    requested=sum(r.passengers for r in demand)
    served=sum(r.passengers for r in demand if teacher.assignments[r.request_id] is not None)
    rows=[dict(variant="teacher",training_seed=-1,service_rate=served/requested,utility=teacher.objective_value,
               requested_passengers=requested,served_passengers=served,teacher_utility=teacher.objective_value)]
    nominal_payload={**case["scenario"],"failure_fraction":0.,"initial_delay_minutes":0}
    nominal,_=episode(data,nominal_payload,config,0.,case["spare_fraction"])
    for name in ["greedy","static_route","two_hop_greedy"]:
        rows.append(dict(variant=name,training_seed=-1,teacher_utility=teacher.objective_value,
            **run_episode(flights,demand,name,static_flights=nominal)))
    return rows


def data_fingerprints():
    paths=[ROOT/"data/processed/2025_q2/t100_route_capacity.csv",ROOT/"data/processed/2025_q2/operational_date_split.json"]
    for kind in ["ontime","db1b"]:
        found=sorted((ROOT/"data/raw/bts_2025_q2"/kind).glob("*.zip"))
        if not found:raise FileNotFoundError(f"Missing {kind} input")
        paths.extend(found)
    result={}
    for path in paths:
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
        result[str(path.relative_to(ROOT))]=digest.hexdigest()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/conditional_recovery_v1"))
    parser.add_argument("--config",default="configs/conditional_recovery_v1.json")
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--evaluate-test",action="store_true")
    args=parser.parse_args()
    c=json.loads(Path(args.config).read_text(encoding="utf-8"))
    if set(c["methods"])!=set(METHODS) or len(c["seeds"])<3 or len(c["seeds"])!=len(set(c["seeds"])):
        raise ValueError("Require all three method controls and three distinct seeds")
    if c["episodes"]<1:raise ValueError("Invalid training budget")
    split=load_operational_split()
    if not set(c["test_dates"]).issubset(split.test_dates):raise ValueError("Invalid held-out dates")
    spares=c.get("spare_fractions",[1.])
    if not spares or len(spares)!=len(set(spares)) or any(not 0<x<=1 for x in spares):raise ValueError("Invalid spare-capacity levels")
    val=[{**case,"spare_fraction":spare} for case in validation_cases(split) for spare in spares]
    print("Conditional experiment:",len(c["methods"])*len(c["seeds"]),"models;",c["episodes"],"episodes each;",len(val),"validation cases",flush=True)
    if args.check_only:return
    paths=[ROOT/name for name in ["src/transnet/conditional_recovery.py","scripts/run_conditional_recovery.py",
        "scripts/run_complete_capacity.py","src/transnet/airline_experiments.py","src/transnet/airline_domain.py",
        "src/transnet/capacity_study.py","src/transnet/operational_resilience.py","src/transnet/schedule_clock.py","src/transnet/capacity_teacher_bounded.py"]]
    protocol={"config":c,"data_sha256":data_fingerprints(),"code_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "selection":"Validation utility only. Frozen selection precedes final testing.",
        "capacity":"Prespecified synthetic allocatable-seat fractions, not observed background occupancy. All levels retained in reporting.",
        "features":"Nine edge/context quantities; first-action and its own successor relations. IDs never enter numerical features.",
        "teacher":"Residual joint batch teacher at request boundaries; local-teacher ablation is separate.",
        "comparison":"Identical scenario plans, episode budgets and parameter counts for three isolated variants; old 2000-episode models are not called matched-budget controls."}
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/"protocol.json").exists():
        if json.loads((out/"protocol.json").read_text())!=protocol:raise ValueError("Changed protocol; use a fresh isolated output")
    else:
        if any(out.iterdir()):raise ValueError("Nonempty isolated output without protocol")
        atomic_json(out/"protocol.json",protocol)
    data=BTSOperationalData()
    reference_rows=[]
    reference_cache=out/"validation_baselines";reference_cache.mkdir(exist_ok=True)
    for index,case in enumerate(val):
        path=reference_cache/f"case_{index:04d}.json"
        if path.exists():records=json.loads(path.read_text())
        else:
            records=baselines(data,case,c);atomic_json(path,records)
        reference_rows.extend({**case["scenario"],"capacity_loss":case["capacity_loss"],
            "spare_fraction":case["spare_fraction"],**record} for record in records)
        print("Validation baseline",index+1,"/",len(val),flush=True)
    reference=pd.DataFrame(reference_rows)
    reference.to_csv(out/"validation_baselines.csv",index=False)
    models={};validation_rows=[]
    for method in c["methods"]:
        for seed in c["seeds"]:
            folder=out/"models"/f"{method}_{seed}";folder.mkdir(parents=True,exist_ok=True)
            spare_rng=np.random.default_rng(seed+500000)
            plan=[{**case,"spare_fraction":float(spare_rng.choice(spares))} for case in training_cases(split,c,seed)]
            plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
            if not (folder/"TRAINING_COMPLETE.json").exists():
                model=ConditionalQPolicy(seed);first=0;best=-float("inf");history=[];queries=0
                resume=folder/"resume.json"
                if resume.exists():
                    state=json.loads(resume.read_text())
                    if state["plan_sha256"]!=plan_hash:raise ValueError("Conditional plan changed")
                    model=ConditionalQPolicy.load(folder/state["checkpoint"],method,seed)
                    first=state["episode"];best=state["best"] if state["best"] is not None else -float("inf")
                    history=state["history"];queries=state["teacher_queries"]
                for step in range(first+1,c["episodes"]+1):
                    case=plan[step-1]
                    values=rollout(*episode(data,case["scenario"],c,case["capacity_loss"],case["spare_fraction"]),method,model,True,max(.03,.3*(1-step/c["episodes"])))
                    queries+=values["teacher_queries"]
                    if step%max(1,c["episodes"]//10)==0 or step==c["episodes"]:
                        validation=[rollout(*episode(data,k["scenario"],c,k["capacity_loss"],k["spare_fraction"]),method,model) for k in val]
                        score=float(np.mean([v["utility"] for v in validation]))
                        history.append(dict(episode=step,validation_utility=score))
                        if score>best:
                            best=score;model.save(folder/"best.npz",method,seed)
                        atomic_json(folder/"history.json",history)
                    if step%10==0 or step==c["episodes"]:
                        old=json.loads(resume.read_text()) if resume.exists() else {}
                        checkpoint="resume_1.npz" if old.get("checkpoint")=="resume_0.npz" else "resume_0.npz"
                        model.save(folder/checkpoint,method,seed)
                        atomic_json(resume,dict(episode=step,best=best if np.isfinite(best) else None,history=history,
                            teacher_queries=queries,plan_sha256=plan_hash,checkpoint=checkpoint))
                        print(json.dumps(dict(method=method,seed=seed,episode=step,total=c["episodes"])),flush=True)
                atomic_json(folder/"TRAINING_COMPLETE.json",dict(episodes=c["episodes"],plan_sha256=plan_hash,teacher_queries=queries))
            model=ConditionalQPolicy.load(folder/"best.npz",method,seed);models[method,seed]=model
            for case in val:
                values=rollout(*episode(data,case["scenario"],c,case["capacity_loss"],case["spare_fraction"]),method,model)
                validation_rows.append({**case["scenario"],"capacity_loss":case["capacity_loss"],"spare_fraction":case["spare_fraction"],"method":method,"training_seed":seed,**values})
    validation=pd.DataFrame(validation_rows);validation.to_csv(out/"validation_results.csv",index=False)
    keys=["date","failure_scope","failure_type","failure_fraction","capacity_loss","spare_fraction"]
    greedy=reference[reference.variant=="two_hop_greedy"][keys+["utility","service_rate"]]
    paired=validation.merge(greedy,on=keys,suffixes=("","_greedy"),validate="many_to_one")
    if len(paired)!=len(validation):raise ValueError("Missing validation reference cases")
    paired["utility_gain"]=paired.utility-paired.utility_greedy
    paired["service_gain"]=paired.service_rate-paired.service_rate_greedy
    paired.to_csv(out/"validation_paired.csv",index=False)
    gain=paired.groupby(["method","training_seed"],as_index=False).agg(utility_gain=("utility_gain","mean"),
        service_gain=("service_gain","mean"))
    gain.to_csv(out/"validation_gain_by_seed.csv",index=False)
    gate={method:dict(positive_utility_every_seed=bool((g.utility_gain>0).all()),
        nondecreasing_service_every_seed=bool((g.service_gain>=-1e-12).all()),
        mean_utility_gain=float(g.utility_gain.mean()),mean_service_gain=float(g.service_gain.mean()))
        for method,g in gain.groupby("method")}
    atomic_json(out/"VALIDATION_EVIDENCE.json",gate)
    print("VALIDATION PAIRED EVIDENCE:",json.dumps(gate),flush=True)
    scores=validation.groupby("method").utility.mean()
    selected=str(scores.idxmax())
    selection=dict(selected_method=selected,validation_mean_utility=scores.to_dict(),
        checkpoints={f"{method}_{seed}":hashlib.sha256((out/"models"/f"{method}_{seed}"/"best.npz").read_bytes()).hexdigest() for method,seed in models})
    frozen=out/"FROZEN_SELECTION.json"
    if frozen.exists() and json.loads(frozen.read_text())!=selection:raise ValueError("Frozen model selection changed")
    atomic_json(frozen,selection)
    atomic_json(out/"VALIDATION_COMPLETE.json",dict(models=len(models),policy_rows=len(validation)))
    print("FROZEN VALIDATION SELECTION:",selected,flush=True)
    if not args.evaluate_test:
        print("No test data evaluated. Rerun with --evaluate-test only after freezing the protocol.")
        return
    rows=[];cache=out/"test";cache.mkdir(exist_ok=True)
    for index,case in enumerate(test_cases(c)):
        path=cache/f"case_{index:04d}.json"
        if path.exists():batch=json.loads(path.read_text())
        else:
            baseline=baselines(data,case,c)
            upper=baseline[0]["teacher_utility"]
            batch=[{**case["scenario"],"capacity_loss":case["capacity_loss"],"spare_fraction":case["spare_fraction"],"repeat":case["repeat"],
                    "method":v["variant"],**v} for v in baseline]
            flights,demand=episode(data,case["scenario"],c,case["capacity_loss"],case["spare_fraction"])
            for (method,seed),model in models.items():
                v=rollout(flights,demand,method,model)
                if v["utility"]>upper+1e-6:raise ValueError("Conditional policy exceeds exact teacher")
                batch.append({**case["scenario"],"capacity_loss":case["capacity_loss"],"spare_fraction":case["spare_fraction"],"repeat":case["repeat"],
                    "method":method,"training_seed":seed,"teacher_utility":upper,**v})
            atomic_json(path,batch)
        if len(batch)!=4+len(models):raise ValueError("Incomplete conditional test case")
        rows.extend(batch)
        print("Conditional test case",index+1,flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/"test_results.csv",index=False)
    keys=["date","failure_scope","failure_type","failure_fraction","capacity_loss","spare_fraction","repeat"]
    greedy=raw[raw.method=="two_hop_greedy"][keys+["utility","service_rate"]]
    paired=raw.merge(greedy,on=keys,suffixes=("","_greedy"),validate="many_to_one")
    if len(paired)!=len(raw):raise ValueError("Missing final-test reference cases")
    paired["utility_gain"]=paired.utility-paired.utility_greedy
    paired["service_gain"]=paired.service_rate-paired.service_rate_greedy
    paired.to_csv(out/"test_paired.csv",index=False)
    condition=["method","training_seed","spare_fraction","failure_scope","failure_type","failure_fraction","capacity_loss"]
    balanced=paired.groupby(condition,as_index=False).mean(numeric_only=True)
    by_seed=balanced.groupby(["method","training_seed","spare_fraction"],as_index=False).mean(numeric_only=True)
    by_seed.to_csv(out/"test_by_seed.csv",index=False)
    by_seed.groupby(["method","spare_fraction"],as_index=False).agg(
        utility_gain=("utility_gain","mean"),utility_gain_seed_std=("utility_gain","std"),
        service_gain=("service_gain","mean"),service_gain_seed_std=("service_gain","std")).to_csv(out/"test_summary.csv",index=False)
    atomic_json(out/"TEST_COMPLETE.json",dict(cases=len(list(test_cases(c))),policy_rows=len(raw),models=len(models)))


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
