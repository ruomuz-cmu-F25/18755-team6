"""Complete prespecified training-only capacity-headroom screen, not a test result."""
import argparse
import json
from pathlib import Path
import time
import pandas as pd
from threadpoolctl import threadpool_limits
from transnet.airline_experiments import BTSOperationalData
from transnet.formal_training import load_operational_split
from transnet.conditional_recovery import spare_capacity
from transnet.capacity_study import run_episode
from transnet.operational_resilience import solve_global_teacher
from run_complete_capacity import episode,scenario


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/training_headroom_screen_20261126"))
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Use a fresh screen output")
    args.output.mkdir(parents=True)
    c=json.loads(Path("configs/final_capacity_v2.json").read_text())
    dates={}
    for date in sorted(load_operational_split().train_dates):dates.setdefault(date[:7],date)
    cases=[dict(scenario=scenario(date,7000100,"edge",kind,.1),spare_fraction=fraction)
        for date in dates.values() for kind in ["random","targeted"] for fraction in [1.,.5,.2,.1]]
    (args.output/"protocol.json").write_text(json.dumps(dict(split="TRAIN ONLY",cases=cases,
        meaning="Synthetic allocatable-seat fractions after the declared 50% route-capacity shock, not observed aircraft occupancy"),indent=2),encoding="utf-8")
    data=BTSOperationalData();rows=[]
    for i,case in enumerate(cases):
        print("Training-only headroom case",i+1,"/",len(cases),case,flush=True)
        f,d=episode(data,case["scenario"],c,.5);f=spare_capacity(f,case["spare_fraction"])
        teacher=solve_global_teacher(f,d)
        greedy=run_episode(f,d,"two_hop_greedy")
        rows.append({**case["scenario"],"spare_fraction":case["spare_fraction"],
            "teacher_utility":teacher.objective_value,"greedy_utility":greedy["utility"],
            "utility_gap":teacher.objective_value-greedy["utility"],
            "joint_capacity_conflict":not teacher.solver_message.startswith("Jointly feasible"),
            "blocked_decisions":greedy["capacity_blocked_decisions"]})
        pd.DataFrame(rows).to_csv(args.output/"results.csv",index=False)
    summary=pd.DataFrame(rows).groupby("spare_fraction",as_index=False).agg(
        utility_gap=("utility_gap","mean"),capacity_conflict_cases=("joint_capacity_conflict","sum"),
        blocked_decisions=("blocked_decisions","mean"))
    summary.to_csv(args.output/"summary.csv",index=False)
    (args.output/"COMPLETED.json").write_text(json.dumps(dict(training_cases=len(cases))),encoding="utf-8")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
