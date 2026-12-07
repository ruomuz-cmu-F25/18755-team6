import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
pytest.importorskip("torch")
from transnet.study_evidence import (topology_evidence,capacity_evidence,
    comparison_table,expected_contexts,audit,build_evidence)
from transnet.capacity_study import run_episode
from transnet.operational_resilience import Flight,PassengerRequest


def topology_rows():
    context=dict(network="rail",scope="edge",attack="random",fraction=.1,repeat=0)
    rows=[]
    for method,success,steps in [("teacher",[1,1,0],[2,2,0]),
        ("two_hop_greedy",[1,0,0],[2,1,0]),("gnn_guided",[0,1,0],[1,3,0])]:
        rows.append({**context,"method":method,"mode":"zero_shot" if method=="gnn_guided" else "baseline",
            "training_seed":42 if method=="gnn_guided" else -1,"service_rate":np.mean(success),
            "od_success":json.dumps(success),"od_steps":json.dumps(steps)})
    structure=pd.DataFrame([{**context,"reachable_od_fraction":2/3}])
    return pd.DataFrame(rows),structure


def test_paired_outcomes_distinguish_equal_aggregate_service():
    raw,structure=topology_rows()
    result=topology_evidence(raw,structure)
    row=result[result.method=="gnn_guided"].iloc[0]
    assert row.delta_vs_two_hop==0
    assert row.wins_vs_two_hop==1 and row.losses_vs_two_hop==1
    assert row.mean_shortest_path_stretch==1.5
    assert row.service_rate+row.structural_loss+row.hop_budget_loss+row.routing_loss==pytest.approx(1)


def test_per_od_oracle_violation_is_caught_even_with_equal_aggregate():
    raw,structure=topology_rows()
    raw.loc[2,"od_success"]="[0, 0, 1]"
    with pytest.raises(ValueError,match="oracle"):
        topology_evidence(raw,structure)


def capacity_rows():
    rows=[]
    for loss in [0.,.5]:
        for variant in ["teacher","two_hop_greedy","gnn_guided_2hop"]:
            factor=1-loss
            utility={"teacher":100,"two_hop_greedy":80,"gnn_guided_2hop":90}[variant]*factor
            rows.append(dict(date="test",failure_scope="edge",failure_type="random",failure_fraction=.1,
                capacity_loss=loss,repeat=0,variant=variant,training_seed=42 if variant.startswith("gnn") else -1,
                service_rate=.5,utility=utility,teacher_utility=100*factor,requested_passengers=2))
    return pd.DataFrame(rows)


def test_capacity_pairing_and_monotone_teacher():
    result=capacity_evidence(capacity_rows())
    guided=result[(result.variant=="gnn_guided_2hop")&(result.capacity_loss==0)].iloc[0]
    assert guided.utility_delta_vs_two_hop==10 and guided.utility_regret==10
    rows=capacity_rows()
    rows.loc[(rows.variant=="teacher")&(rows.capacity_loss==.5),"utility"]=150
    rows.loc[rows.capacity_loss==.5,"teacher_utility"]=150
    with pytest.raises(ValueError,match="Capacity loss"):
        capacity_evidence(rows)


def test_comparison_table_matches_seed_and_baseline_without_pseudoreplication():
    rows=[dict(network="rail",fraction=.1,method="two_hop_greedy",mode="baseline",training_seed=-1,service_rate=.5)]
    rows += [dict(network="rail",fraction=.1,method="gnn_guided",mode="zero_shot",training_seed=s,service_rate=v)
             for s,v in [(42,.6),(43,.4),(44,.5)]]
    _,summary=comparison_table(pd.DataFrame(rows),[("test",dict(method="gnn_guided",mode="zero_shot"),
        dict(method="two_hop_greedy",mode="baseline"))],["network","fraction","training_seed"])
    assert summary.iloc[0].training_seeds==3
    assert summary.iloc[0].service_delta==pytest.approx(0)
    assert not summary.iloc[0].positive_every_seed


def test_capacity_validation_fully_crosses_shock_and_severity():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    from run_complete_capacity import validation_cases
    cases=validation_cases(SimpleNamespace(validation_dates=("2025-04-19","2025-04-20","2025-05-19","2025-06-19")))
    assert len(cases)==48
    for date in {x["scenario"]["date"] for x in cases}:
        for scope in ["vertex","edge"]:
            for kind in ["random","targeted"]:
                values={(x["scenario"]["failure_fraction"],x["capacity_loss"]) for x in cases
                    if x["scenario"]["date"]==date and x["scenario"]["failure_scope"]==scope and x["scenario"]["failure_type"]==kind}
                assert values=={(.1,0.),(.1,.5),(.2,0.),(.2,.5)}


def test_two_hop_airline_baseline_uses_visible_continuation():
    flights=[Flight("direct","A","D",0,400,2),Flight("via_b","A","B",60,100,2),Flight("to_d","B","D",150,200,2)]
    requests=[PassengerRequest("r","A","D",0)]
    one=run_episode(flights,requests,"greedy")
    two=run_episode(flights,requests,"two_hop_greedy")
    assert one["service_rate"]==two["service_rate"]==1
    assert two["utility"]>one["utility"]


def make_completed_fixture(root):
    # Entire small matrix with sealed units; synthetic workflow verification,
    # not a replacement for any real-network formal experiment.
    methods=["mlp_guided","gnn_bc","gnn_rl","gnn_guided","gnn_1hop","gnn_no_prior"]
    seeds=[42,43,44]
    configs={"transfer":dict(methods=methods,seeds=seeds,episodes=2,adapt_episodes=1,fractions=[0.,.05,.1,.2,.3],random_repeats=1),
        "capacity":dict(variants=["mlp_guided_2hop","gnn_guided_2hop","gnn_rl_2hop","gnn_guided_1hop","gnn_capacity_masked"],
                        seeds=seeds,episodes=2,test_dates=["test"],fractions=[0.,.1,.2,.3],capacity_losses=[0.,.5],repeats=1)}
    for task,c in configs.items():
        folder=root/task;folder.mkdir(parents=True)
        (folder/"protocol.json").write_text(json.dumps({"config":c}))
        rows=[];structures=[];run_names={}
        if task=="transfer":
            variants=[(m,"baseline",-1) for m in ["teacher","static_route","nominal_greedy","two_hop_greedy","random"]]
            variants += [(m,mode,s) for m in methods for mode in ["in_domain","zero_shot"] for s in seeds]
            variants += [(m,mode,s) for m in ["mlp_guided","gnn_guided"] for mode in ["target_only_short","fine_tuned"] for s in seeds]
            for domain in ["airline","rail"]:
                for m in methods:
                    for s in seeds: run_names[f"{domain}_{m}_{s}"]=2
            for source,target in [("airline","rail"),("rail","airline")]:
                for m in ["mlp_guided","gnn_guided"]:
                    for mode in ["target_only_short","fine_tuned"]:
                        for s in seeds: run_names[f"{source}_to_{target}_{m}_{mode}_{s}"]=1
            for context in sorted(expected_contexts(c,task)):
                base=dict(zip(["network","scope","attack","fraction","repeat"],context))
                structures.append({**base,"reachable_od_fraction":1.})
                for m,mode,s in variants:
                    rows.append({**base,"method":m,"mode":mode,"training_seed":s,"service_rate":1.,"oracle_service_rate":1.,
                        "od_success":"[1, 1]","od_steps":"[2, 2]"})
            pd.DataFrame(rows).to_csv(folder/"policy_results.csv",index=False)
            pd.DataFrame(structures).to_csv(folder/"structural_results.csv",index=False)
        else:
            variants=[(m,-1) for m in ["teacher","greedy","static_route","two_hop_greedy"]]
            variants += [(m,s) for m in c["variants"] for s in seeds]
            run_names={f"{m}_{s}":2 for m in c["variants"] for s in seeds}
            for context in sorted(expected_contexts(c,task)):
                base=dict(zip(["date","failure_scope","failure_type","failure_fraction","capacity_loss","repeat"],context))
                for m,s in variants:
                    rows.append({**base,"variant":m,"training_seed":s,"service_rate":1.,"utility":100.,"teacher_utility":100.,"requested_passengers":2.})
            pd.DataFrame(rows).to_csv(folder/"episode_results.csv",index=False)
        for name,episodes in run_names.items():
            path=folder/"models"/name;path.mkdir(parents=True)
            (path/"TRAINING_COMPLETE.json").write_text(json.dumps({"episodes":episodes,"parameters":10}))
            (path/("best.pt" if task=="transfer" else "best.npz")).write_bytes(b"fixture-not-an-experimental-model")
            metric="validation_service_rate" if task=="transfer" else "validation_utility"
            (path/"history.json").write_text(json.dumps([{"episode":episodes,metric:1.}]))
        (folder/"COMPLETED.json").write_text(json.dumps(dict(training_runs=len(run_names),evaluation_contexts=len(expected_contexts(c,task)),policy_rows=len(rows))))


def test_evidence_pipeline_and_strict_identity_audit(tmp_path):
    make_completed_fixture(tmp_path)
    build_evidence(tmp_path)
    assert (tmp_path/"evidence/AUDIT_PASSED.json").is_file()
    assert (tmp_path/"evidence/failure_decomposition.png").is_file()
    raw=pd.read_csv(tmp_path/"transfer/policy_results.csv")
    raw.loc[raw.method=="gnn_rl","method"]="renamed_missing_method"
    raw.to_csv(tmp_path/"transfer/policy_results.csv",index=False)
    with pytest.raises(ValueError,match="identities"):
        audit(tmp_path)


def test_completion_marker_cannot_hide_a_missing_evaluation(tmp_path):
    make_completed_fixture(tmp_path)
    path=tmp_path/"capacity/episode_results.csv"
    raw=pd.read_csv(path)
    raw.iloc[1:].to_csv(path,index=False)
    with pytest.raises(ValueError,match="incomplete"):
        audit(tmp_path)


def test_blocked_capacity_is_recorded_in_actual_episode():
    flights=[Flight("f","A","B",0,60,1)]
    requests=[PassengerRequest("r","A","B",0,passengers=2)]
    result=run_episode(flights,requests,"two_hop_greedy")
    assert result["service_rate"]==0
    assert result["capacity_blocked_decisions"]==1
    assert result["requests_with_capacity_blocks"]==1
