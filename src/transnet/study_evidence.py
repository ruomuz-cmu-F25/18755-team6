"""Paired evidence and strict completeness checks for the final study.

Uncertainty is described across training seeds. Reused OD tasks and attack
cases are not relabelled as independent networks or significance tests.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def decode(value):
    """Parse a JSON-encoded per-OD integer list stored in a CSV cell."""
    return np.asarray(json.loads(value) if isinstance(value,str) else value,dtype=int)


def topology_evidence(raw, structure):
    """Per-OD paired comparison of every policy with the teacher and two-hop greedy.

    For each attack context, checks that outcomes are 0/1, never exceed the
    teacher's, match the saved service rate, and never beat the shortest path.
    Splits lost service into structural loss (OD no longer reachable), hop-budget
    loss and routing loss, and counts per-OD wins/losses vs. two-hop greedy.
    """
    keys=["network","scope","attack","fraction","repeat"]
    reachable=structure.set_index(keys).reachable_od_fraction
    records=[]
    for context,group in raw.groupby(keys,sort=False):
        teacher=group[group.method=="teacher"].iloc[0]
        baseline=group[group.method=="two_hop_greedy"].iloc[0]
        feasible,oracle_steps=decode(teacher.od_success),decode(teacher.od_steps)
        greedy,greedy_steps=decode(baseline.od_success),decode(baseline.od_steps)
        potential=float(reachable.loc[context])
        for row in group.itertuples():
            success,steps=decode(row.od_success),decode(row.od_steps)
            if len(success)!=len(feasible) or np.any((success!=0)&(success!=1)):
                raise ValueError("Invalid or mismatched OD outcomes")
            if np.any(success>feasible):
                raise ValueError("Policy serves an OD that its matched oracle cannot serve")
            if not np.isclose(success.mean(),row.service_rate):
                raise ValueError("Aggregate service differs from saved per-OD outcomes")
            active=success.astype(bool)
            common=active & greedy.astype(bool)
            stretch=steps[active]/oracle_steps[active] if active.any() else np.array([])
            if len(stretch) and (stretch<1-1e-9).any():
                raise ValueError("A policy path is shorter than the matched shortest path")
            records.append({**dict(zip(keys,context)),"method":row.method,"mode":row.mode,
                "training_seed":row.training_seed,"service_rate":row.service_rate,
                "structural_loss":1-potential,"hop_budget_loss":potential-float(feasible.mean()),
                "routing_loss":float(feasible.mean()-success.mean()),
                "delta_vs_two_hop":float(np.mean(success-greedy)),
                "wins_vs_two_hop":int(np.sum(success>greedy)),
                "losses_vs_two_hop":int(np.sum(success<greedy)),
                "jointly_served":int(common.sum()),
                "hop_excess_on_jointly_served":float(np.mean(steps[common]-greedy_steps[common])) if common.any() else np.nan,
                "mean_shortest_path_stretch":float(stretch.mean()) if len(stretch) else np.nan})
    result=pd.DataFrame(records)
    if (result[["structural_loss","hop_budget_loss","routing_loss"]]<-1e-9).any().any():
        raise ValueError("Invalid failure decomposition")
    return result


def capacity_evidence(raw):
    """Pair each capacity-study row with the two-hop greedy row of the same context.

    Checks matched request counts, that no policy exceeds the exact teacher's
    utility, and that a seat loss never raises the teacher's optimum.
    """
    keys=["date","failure_scope","failure_type","failure_fraction","capacity_loss","repeat"]
    baseline=raw[raw.variant=="two_hop_greedy"][keys+["service_rate","utility","requested_passengers"]]
    if baseline.duplicated(keys).any():
        raise ValueError("Duplicate capacity baseline context")
    paired=raw.merge(baseline,on=keys,suffixes=("","_baseline"),validate="many_to_one")
    if len(paired)!=len(raw) or not np.allclose(paired.requested_passengers,paired.requested_passengers_baseline):
        raise ValueError("Capacity comparisons use unmatched requests")
    paired["service_delta_vs_two_hop"]=paired.service_rate-paired.service_rate_baseline
    paired["utility_delta_vs_two_hop"]=paired.utility-paired.utility_baseline
    paired["utility_regret"]=paired.teacher_utility-paired.utility
    if (paired.utility_regret < -1e-6).any():
        raise ValueError("Policy exceeds matched utility oracle")
    # Teacher feasibility is nested as seats decrease; service need not be
    # monotone because the teacher maximizes utility rather than passenger count.
    clean_keys=[k for k in keys if k!="capacity_loss"]
    teacher=raw[raw.variant=="teacher"]
    clean=teacher[teacher.capacity_loss==0][clean_keys+["utility"]]
    shocks=teacher[teacher.capacity_loss>0].merge(clean,on=clean_keys,suffixes=("","_clean"),validate="many_to_one")
    if len(shocks)!=len(teacher[teacher.capacity_loss>0]) or (shocks.utility>shocks.utility_clean+1e-6).any():
        raise ValueError("Capacity loss increased the exact teacher's feasible utility optimum")
    return paired


def expected_contexts(config, task):
    """Return the set of attack/condition tuples that a complete run must contain."""
    rows=[]
    if task=="transfer":
        for network in ["airline","rail"]:
            for scope in ["node","edge"]:
                for attack in ["random","targeted"]:
                    for fraction in config["fractions"]:
                        repeats=config["random_repeats"] if attack=="random" and fraction>0 else 1
                        rows.extend((network,scope,attack,fraction,r) for r in range(repeats))
    else:
        for date in config["test_dates"]:
            for scope in ["vertex","edge","compound"]:
                for attack in ["random","targeted"]:
                    for fraction in config["fractions"]:
                        repeats=config["repeats"] if attack=="random" and fraction>0 else 1
                        for loss in config["capacity_losses"]:
                            rows.extend((date,scope,attack,fraction,loss,r) for r in range(repeats))
    if len(rows)!=len(set(rows)):
        raise ValueError("Repeated configured evaluation conditions")
    return set(rows)


def audit(root):
    """Verify that every configured context, method and seed is present exactly once."""
    inventory=[]
    totals={}
    for task in ["transfer","capacity"]:
        folder=root/task
        protocol=json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
        config=protocol["config"]
        marker=json.loads((folder/"COMPLETED.json").read_text())
        raw=pd.read_csv(folder/("policy_results.csv" if task=="transfer" else "episode_results.csv"))
        if task=="transfer":
            keys=["network","scope","attack","fraction","repeat"]
            identity=keys+["method","mode","training_seed"]
            row_count=5+len(config["seeds"])*(2*len(config["methods"])+4)
            expected_runs=2*len(config["methods"])*len(config["seeds"])+8*len(config["seeds"])
            variants={(m,"baseline",-1) for m in ["teacher","static_route","nominal_greedy","two_hop_greedy","random"]}
            variants.update((m,mode,seed) for m in config["methods"] for mode in ["in_domain","zero_shot"] for seed in config["seeds"])
            variants.update((m,mode,seed) for m in ["mlp_guided","gnn_guided"] for mode in ["target_only_short","fine_tuned"] for seed in config["seeds"])
            variant_columns=["method","mode","training_seed"]
            run_names={f"{domain}_{m}_{seed}" for domain in ["airline","rail"] for m in config["methods"] for seed in config["seeds"]}
            run_names.update(f"{source}_to_{target}_{m}_{mode}_{seed}" for source,target in [("airline","rail"),("rail","airline")]
                for m in ["mlp_guided","gnn_guided"] for mode in ["target_only_short","fine_tuned"] for seed in config["seeds"])
        else:
            keys=["date","failure_scope","failure_type","failure_fraction","capacity_loss","repeat"]
            identity=keys+["variant","training_seed"]
            row_count=4+len(config["variants"])*len(config["seeds"])
            expected_runs=len(config["variants"])*len(config["seeds"])
            variants={(m,-1) for m in ["teacher","greedy","static_route","two_hop_greedy"]}
            variants.update((m,seed) for m in config["variants"] for seed in config["seeds"])
            variant_columns=["variant","training_seed"]
            run_names={f"{m}_{seed}" for m in config["variants"] for seed in config["seeds"]}
        if set(map(tuple,raw[variant_columns].drop_duplicates().itertuples(index=False,name=None)))!=variants:
            raise ValueError(f"{task}: wrong method or training seed identities")
        expected=expected_contexts(config,task)
        observed=set(map(tuple,raw[keys].drop_duplicates().itertuples(index=False,name=None)))
        if observed!=expected or raw.duplicated(identity).any():
            raise ValueError(f"{task}: missing/extra/duplicate evaluation conditions")
        if not (raw.groupby(keys).size()==row_count).all() or len(raw)!=len(expected)*row_count:
            raise ValueError(f"{task}: incomplete method/seed matrix")
        if marker!={**marker,"policy_rows":len(raw),"evaluation_contexts":len(expected),"training_runs":expected_runs}:
            raise ValueError(f"{task}: completion marker does not match actual outputs")
        numeric=["service_rate"]+(["utility","teacher_utility"] if task=="capacity" else ["oracle_service_rate"])
        if not np.isfinite(raw[numeric].to_numpy()).all() or not raw.service_rate.between(0,1).all():
            raise ValueError(f"{task}: invalid metrics")
        completed=list((folder/"models").glob("*/TRAINING_COMPLETE.json"))
        if len(completed)!=expected_runs or {p.parent.name for p in completed}!=run_names:
            raise ValueError(f"{task}: missing training runs")
        for path in completed:
            record=json.loads(path.read_text())
            episodes=config["adapt_episodes"] if task=="transfer" and "_to_" in path.parent.name else config["episodes"]
            if record.get("episodes")!=episodes:
                raise ValueError(f"Incomplete training budget: {path}")
            checkpoint=path.parent/("best.pt" if task=="transfer" else "best.npz")
            if not checkpoint.is_file() or checkpoint.stat().st_size==0:
                raise ValueError(f"Missing checkpoint: {checkpoint}")
            inventory.append({"task":task,"run":path.parent.name,"episodes":episodes,
                "parameters":record.get("parameters"),"updates":record.get("updates"),
                "teacher_queries":record.get("teacher_queries"),
                "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
        totals[task]={"training_runs":expected_runs,"contexts":len(expected),"policy_rows":len(raw)}
    return totals,pd.DataFrame(inventory)


def learning_curves(root,output):
    """Plot source-validation service from each model's history.json."""
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,task in zip(axes,["transfer","capacity"]):
        for path in sorted((root/task/"models").glob("*/history.json")):
            history=pd.DataFrame(json.loads(path.read_text()))
            metric="validation_service_rate" if task=="transfer" else "validation_utility"
            if history.empty or not np.isfinite(history[metric]).all():
                raise ValueError(f"Invalid learning history: {path}")
            x,y=history.episode,history[metric]
            rows.append({"task":task,"run":path.parent.name,"first_validation":y.iloc[0],
                "best_validation":y.max(),"last_validation":y.iloc[-1],
                "last_evaluation_episode":int(x.iloc[-1]),"best_evaluation_episode":int(x.iloc[int(np.argmax(y))])})
            # Highlight the main source-trained guided GNN; retain all curves in CSV.
            name=path.parent.name
            main=("gnn_guided_42" in name and "_to_" not in name) if task=="transfer" else name=="gnn_guided_2hop_42"
            if task=="transfer" and "_to_" in name:
                continue  # Adaptation budgets are retained in CSV, not overlaid as source training.
            color=("#2166ac" if name.startswith("airline_") else "#d6604d") if task=="transfer" else "#238b45"
            label=("Airline guided GNN" if name.startswith("airline_") else "Rail guided GNN") if task=="transfer" else "Guided two-hop GNN"
            ax.plot(x,y,alpha=1 if main else .12,linewidth=2 if main else .7,
                    color=color if main else "#888888",marker="." if main else None,label=label if main else None)
        if task=="transfer":
            ax.set_ylim(0,1.03)
        ax.set(title=task,xlabel="Training episode",ylabel="Validation service" if task=="transfer" else "Validation utility")
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/"learning_curves.png",dpi=180);plt.close(fig)
    pd.DataFrame(rows).to_csv(output/"learning_diagnostics.csv",index=False)


def comparison_table(frame, comparisons, keys):
    """Mean paired difference between two filtered method groups, per seed."""
    rows=[]
    for label,left_filter,right_filter in comparisons:
        left,right=frame,frame
        for column,value in left_filter.items():
            left=left[left[column]==value]
        for column,value in right_filter.items():
            right=right[right[column]==value]
        if left.empty or right.empty:
            raise ValueError(f"Missing comparison: {label}")
        merge_keys=keys if not (right.training_seed==-1).all() else [k for k in keys if k!="training_seed"]
        paired=left.merge(right,on=merge_keys,suffixes=("","_reference"),validate="many_to_one")
        if len(paired)!=len(left):
            raise ValueError(f"Unmatched comparison: {label}")
        paired["comparison"]=label
        paired["service_delta"]=paired.service_rate-paired.service_rate_reference
        rows.append(paired[keys+["comparison","service_delta"]])
    result=pd.concat(rows,ignore_index=True)
    summary=result.groupby([k for k in keys if k!="training_seed"]+["comparison"],as_index=False).agg(
        service_delta=("service_delta","mean"),seed_std=("service_delta","std"),
        worst_seed_delta=("service_delta","min"),training_seeds=("training_seed","size"))
    summary["positive_mean"]=summary.service_delta>1e-9
    summary["positive_every_seed"]=summary.worst_seed_delta>1e-9
    return result,summary


def cascade_comparisons(root,out):
    """Paired service differences between cascade rerouting rules, if run."""
    folder=Path(root)/"cascade"
    if not folder.exists():
        return None
    raw=pd.read_csv(folder/"results.csv")
    keys=["scope","attack","fraction","tolerance","repeat"]
    reference=raw[raw.policy=="shortest"][keys+["served_flow_fraction","secondary_route_failures"]]
    comparison=raw[raw.policy=="multi_factor"].merge(reference,on=keys,suffixes=("","_shortest"),validate="one_to_one")
    if len(comparison)!=len(reference):
        raise ValueError("Missing paired cascade policies")
    comparison["served_delta_vs_shortest"]=comparison.served_flow_fraction-comparison.served_flow_fraction_shortest
    comparison["secondary_failures_avoided"]=comparison.secondary_route_failures_shortest-comparison.secondary_route_failures
    comparison.to_csv(out/"cascade_paired_cases.csv",index=False)
    summary=comparison.groupby(keys[:-1],as_index=False).agg(
        served_delta=("served_delta_vs_shortest","mean"),avoided_secondary_failures=("secondary_failures_avoided","mean"),
        unadmitted_fraction=("unadmitted_flow_fraction","mean"))
    summary.to_csv(out/"cascade_comparison.csv",index=False)
    return summary


def build_evidence(root):
    """Regenerate the evidence folder; AUDIT_PASSED.json is written only on success."""
    root=Path(root)
    out=root/"evidence"
    out.mkdir(exist_ok=True)
    # A failed regeneration must not leave a stale successful audit marker.
    (out/"AUDIT_PASSED.json").unlink(missing_ok=True)
    totals,inventory=audit(root)
    inventory.to_csv(out/"training_inventory.csv",index=False)
    topo=topology_evidence(pd.read_csv(root/"transfer/policy_results.csv"),
                           pd.read_csv(root/"transfer/structural_results.csv"))
    topo.to_csv(out/"topology_paired_cases.csv",index=False)
    conditions=["network","scope","attack","fraction","method","mode","training_seed"]
    balanced=topo.groupby(conditions,as_index=False).mean(numeric_only=True)
    by_seed=balanced.groupby(["network","fraction","method","mode","training_seed"],as_index=False).mean(numeric_only=True)
    by_seed.to_csv(out/"topology_paired_by_seed.csv",index=False)
    paired=by_seed.groupby(["network","fraction","method","mode"],as_index=False).agg(
        service_delta=("delta_vs_two_hop","mean"),seed_std=("delta_vs_two_hop","std"),
        worst_seed_delta=("delta_vs_two_hop","min"),routing_loss=("routing_loss","mean"))
    paired.to_csv(out/"topology_comparison.csv",index=False)
    comparisons=[
        ("frozen_vs_static",dict(method="gnn_guided",mode="zero_shot"),dict(method="static_route",mode="baseline")),
        ("frozen_vs_two_hop",dict(method="gnn_guided",mode="zero_shot"),dict(method="two_hop_greedy",mode="baseline")),
        ("fine_tuning_vs_target_only",dict(method="gnn_guided",mode="fine_tuned"),dict(method="gnn_guided",mode="target_only_short")),
        ("guidance_vs_rl",dict(method="gnn_guided",mode="in_domain"),dict(method="gnn_rl",mode="in_domain")),
        ("graph_vs_mlp",dict(method="gnn_guided",mode="zero_shot"),dict(method="mlp_guided",mode="zero_shot")),
        ("two_vs_one_hop",dict(method="gnn_guided",mode="zero_shot"),dict(method="gnn_1hop",mode="zero_shot")),
        ("with_vs_without_prior",dict(method="gnn_guided",mode="zero_shot"),dict(method="gnn_no_prior",mode="zero_shot"))]
    contrasts,claims=comparison_table(by_seed,comparisons,["network","fraction","training_seed"])
    contrasts.to_csv(out/"contrasts_by_seed.csv",index=False)
    claims.to_csv(out/"claim_evidence.csv",index=False)
    capacity=capacity_evidence(pd.read_csv(root/"capacity/episode_results.csv"))
    capacity.to_csv(out/"capacity_paired_cases.csv",index=False)
    teacher=capacity[capacity.variant=="teacher"]
    shock_keys=["date","failure_scope","failure_type","failure_fraction","repeat"]
    reference=teacher[teacher.capacity_loss==0][shock_keys+["utility","seat_capacity"]] if "seat_capacity" in teacher else teacher[teacher.capacity_loss==0][shock_keys+["utility"]]
    shock=teacher[teacher.capacity_loss>0].merge(reference,on=shock_keys,suffixes=("","_clean"),validate="many_to_one")
    shock["teacher_utility_loss"]=shock.utility_clean-shock.utility
    shock["binding_capacity_loss"]=shock.teacher_utility_loss>1e-6
    shock.to_csv(out/"capacity_shock_diagnostics.csv",index=False)
    ckeys=["failure_scope","failure_type","failure_fraction","capacity_loss","variant","training_seed"]
    cb=capacity.groupby(ckeys,as_index=False).mean(numeric_only=True)
    cb.to_csv(out/"capacity_paired_by_seed.csv",index=False)
    learning_curves(root,out)
    cascade_summary=cascade_comparisons(root,out)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,domain in zip(axes,["airline","rail"]):
        selected=by_seed[(by_seed.network==domain)&(by_seed.method=="gnn_guided")&(by_seed["mode"]=="zero_shot")]
        group=selected.groupby("fraction").mean(numeric_only=True)
        ax.stackplot(group.index,group.service_rate,group.routing_loss,group.hop_budget_loss,group.structural_loss,
            labels=["Completed","Routing failure","Hop-budget limit","Disconnected"],alpha=.8)
        ax.set(title=domain,xlabel="Attack fraction",ylabel="Fraction of fixed held-out ODs",ylim=(0,1))
        ax.legend(fontsize=7,loc="upper right")
    fig.tight_layout();fig.savefig(out/"failure_decomposition.png",dpi=180);plt.close(fig)
    lines=["Final-study evidence audit", "", "Both full studies passed exact matrix and budget checks.",
           "No statistical significance or universal-network generalization is inferred.","",
           "Frozen guided GNN minus two-hop greedy (percentage points):"]
    for domain in ["airline","rail"]:
        for fraction in [.1,.3]:
            row=paired[(paired.network==domain)&(paired.fraction==fraction)&(paired.method=="gnn_guided")&(paired["mode"]=="zero_shot")].iloc[0]
            lines.append(f"  {domain}, {fraction:.0%} attack: {100*row.service_delta:+.2f} pp; training-seed SD {100*row.seed_std:.2f} pp; worst seed {100*row.worst_seed_delta:+.2f} pp")
    lines.extend(["", f"Capacity shocks lower the matched teacher optimum in {int(shock.binding_capacity_loss.sum())}/{len(shock)} tested cases.",
        "If this count is zero, these settings do not establish a binding-capacity recovery benefit.",
        "Local blocked-option counts are diagnostic, not proof that a globally feasible request was lost.",
        "", "Paired improvement checks at 10% attacks (positive is better; not significance tests):",
        claims[claims.fraction==.1].to_string(index=False), "", "What must be checked before claiming improvement:",
        "- Cross-domain frozen service against BOTH static routing and two-hop greedy.",
        "- Teacher guidance against RL-only on the same attacks and training budgets.",
        "- Fine tuning against matched-budget target-only learning, not zero training.",
        "- Information ablations and routing loss conditional on physical feasibility.",
        "- Capacity effect on matched tasks and utility regret against the exact teacher.",
        "- Learning diagnostics: a fixed budget is not proof of convergence.",
        "", "If the model loses to greedy, report that result and retain the strong baseline.",
        "Two real networks do not establish generalization to arbitrary transport networks.",
        "Formal statistics over new independent networks require additional real data, not renamed attack seeds."])
    if cascade_summary is not None:
        lines.extend(["", "Cascade multi-factor routing minus unconstrained shortest routing at 10% initial failure:",
            cascade_summary[cascade_summary.fraction==.1].to_string(index=False),
            "Capacity-aware admission can prevent overload by rejecting demand; always report its unadmitted fraction.",
            "Cascade capacities are tolerance proxies on monthly flight-equivalent flows; this is not real-time airline calibration.",
            "Cascade heuristics have current global graph access. Neural/local transfer and seat-based RL are separate experiments."])
    (out/"EVIDENCE_SUMMARY.txt").write_text("\n".join(lines),encoding="utf-8")
    inputs=[root/"transfer/policy_results.csv",root/"transfer/structural_results.csv",
            root/"capacity/episode_results.csv",root/"transfer/protocol.json",root/"capacity/protocol.json"]
    if (root/"cascade/results.csv").is_file():
        inputs.extend([root/"cascade/results.csv",root/"cascade/round_history.csv",root/"cascade/protocol.json"])
    record={"status":"passed","totals":totals,
            "analysis_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "results_sha256":{str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}}
    (out/"AUDIT_PASSED.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return totals
