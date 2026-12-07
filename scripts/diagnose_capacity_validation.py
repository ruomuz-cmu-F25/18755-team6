"""Full validation-only headroom diagnosis; never touches the running study."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import pandas as pd
from threadpoolctl import threadpool_limits
from transnet.airline_experiments import BTSOperationalData
from transnet.formal_training import load_operational_split
from run_complete_capacity import validation_cases,evaluate_models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/capacity_validation_diagnosis_20261126"))
    args=parser.parse_args()
    output=args.output
    if output.exists():
        raise FileExistsError("Use a fresh diagnosis output; existing results are preserved")
    output.mkdir(parents=True)
    config=json.loads(Path("configs/final_capacity_v2.json").read_text())
    cases=validation_cases(load_operational_split())
    protocol={"split":"validation only; no test scenarios or trained-model selection",
        "cases":cases,"config":config,"code_sha256":{name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ["src/transnet/capacity_study.py","src/transnet/operational_resilience.py","scripts/run_complete_capacity.py"]}}
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    data=BTSOperationalData()
    rows=[]
    for i,case in enumerate(cases):
        t=time.perf_counter()
        print("Validation diagnosis",i+1,"/",len(cases),case,flush=True)
        results=evaluate_models(data,case["scenario"],case["capacity_loss"],config,{})
        rows.extend({**case["scenario"],"capacity_loss":case["capacity_loss"],**record} for record in results)
        pd.DataFrame(rows).to_csv(output/"baseline_results.csv",index=False)
        print("Finished validation case seconds",round(time.perf_counter()-t,2),flush=True)
    raw=pd.DataFrame(rows)
    raw["utility_regret"]=raw.teacher_utility-raw.utility
    summary=raw.groupby("variant",as_index=False).agg(service_rate=("service_rate","mean"),
        utility=("utility","mean"),utility_regret=("utility_regret","mean"))
    summary.to_csv(output/"summary.csv",index=False)
    (output/"COMPLETED.json").write_text(json.dumps({"validation_cases":len(cases),"policy_rows":len(raw)}),encoding="utf-8")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
