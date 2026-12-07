"""Read-only empirical acceptance check; not an instructor grading rubric."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def judge(gains,seeds):
    if set(gains.training_seed)!=set(seeds):
        return dict(multi_seed_complete=False,method_advantage_supported=False,reason="Missing training seeds")
    if not np.isfinite(gains[["utility_gain","service_gain"]].to_numpy()).all():
        raise ValueError("Nonfinite paired gains")
    by_seed=gains.groupby("training_seed")[['utility_gain','service_gain']].mean()
    utility=bool((by_seed.utility_gain>0).all())
    service=bool((by_seed.service_gain>=-1e-12).all())
    return dict(multi_seed_complete=True,method_advantage_supported=utility and service,
        utility_positive_every_seed=utility,service_nondecreasing_every_seed=service,
        mean_utility_gain=float(by_seed.utility_gain.mean()),mean_service_gain=float(by_seed.service_gain.mean()),
        reason="Paired utility gain with retained service" if utility and service else "Trade-off or no consistent gain; do not claim overall superiority",
        interpretation="Three seeds describe stability, not statistical significance")


def check(run,method=None):
    run=Path(run)
    result=dict(run=str(run),empirical_comparison_complete=False,method_advantage_supported=False,
                scope="Empirical result acceptance only; slides/report/package are separate requirements")
    protocol=run/"protocol.json"
    if not protocol.exists():return {**result,"missing":["run protocol"]}
    c=json.loads(protocol.read_text(encoding="utf-8"))["config"]
    done=list((run/"models").glob('*/TRAINING_COMPLETE.json'))
    result["completed_training_units"]=len(done)
    if "methods" in c:
        result["required_training_units"]=len(c["methods"])*len(c["seeds"])
        required=["VALIDATION_COMPLETE.json","FROZEN_SELECTION.json","TEST_COMPLETE.json","test_by_seed.csv"]
        missing=[name for name in required if not (run/name).is_file()]
        if missing:return {**result,"missing":missing}
        frozen=json.loads((run/"FROZEN_SELECTION.json").read_text())
        for name,digest in frozen["checkpoints"].items():
            path=run/"models"/name/"best.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError("Frozen checkpoint changed")
        method=method or frozen["selected_method"]
        if method not in c["methods"]:raise ValueError("Unknown prespecified conditional method")
        raw=pd.read_csv(run/"test_by_seed.csv")
        raw=raw[raw.method==method]
        levels=c.get("spare_fractions",[1.])
        if set(raw.spare_fraction)!=set(levels) or len(raw)!=len(levels)*len(c["seeds"]):
            raise ValueError("Missing capacity levels or seed cells")
        marker=json.loads((run/"TEST_COMPLETE.json").read_text())
        expected=0
        for fraction in c["fractions"]:
            draws=c["repeats"] if fraction>0 else 1
            expected+=3*(draws+1)*len(c["capacity_losses"])*len(c["test_dates"])*len(levels)
        if marker["cases"]!=expected or marker["models"]!=result["required_training_units"]:
            raise ValueError("Incomplete final test matrix")
    else:
        result["required_training_units"]=len(c["variants"])*len(c["seeds"])
        if not (run/"COMPLETED.json").is_file():return {**result,"missing":["completed capacity test matrix"]}
        method=method or "mlp_guided_2hop"
        if method not in c["variants"]:raise ValueError("Unknown prespecified capacity method")
        frame=pd.read_csv(run/"episode_results.csv")
        keys=["date","failure_scope","failure_type","failure_fraction","capacity_loss","repeat"]
        baseline=frame[frame.variant=="two_hop_greedy"][keys+["utility","service_rate"]]
        raw=frame[frame.variant==method].merge(baseline,on=keys,suffixes=("","_baseline"),validate="many_to_one")
        if len(raw)!=len(frame[frame.variant==method]):raise ValueError("Missing greedy reference")
        raw["utility_gain"]=raw.utility-raw.utility_baseline
        raw["service_gain"]=raw.service_rate-raw.service_rate_baseline
        raw=raw.groupby(["training_seed","failure_scope","failure_type","failure_fraction","capacity_loss"],as_index=False).mean(numeric_only=True)
    if len(done)!=result["required_training_units"]:raise ValueError("Missing complete training budgets")
    result.update(judge(raw,c["seeds"]))
    result.update(empirical_comparison_complete=True,method=method)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("outputs/conditional_recovery_v1"))
    p.add_argument("--method")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    result=check(args.run,args.method)
    print(json.dumps(result,indent=2))
    if args.write:
        args.run.mkdir(parents=True,exist_ok=True)
        (args.run/"DELIVERY_GATE.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
