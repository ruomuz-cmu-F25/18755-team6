"""Build a result bundle only after both extension matrices finish."""
from pathlib import Path
import sys
import shutil
import time
import hashlib
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from transnet.extension_delivery import merge_topology,verify_grid,paired_capacity,capacity_binding,enrich_structure,structural_auc,verify_cascade


def main():
    topology=ROOT/"outputs/freight_transfer_v1"
    capacity=ROOT/"outputs/unified_capacity_v1"
    old=ROOT/"outputs/final_study_v2/transfer"
    cascade=ROOT/"outputs/final_study_v2/cascade"
    for path in (topology/"FROZEN_COMPLETE.json",topology/"FREIGHT_TRAIN_COMPLETE.json",topology/"REVERSE_COMPLETE.json",capacity/"TEST_COMPLETE.json",cascade/"COMPLETED.json",cascade/"results.csv",cascade/"summary.csv",cascade/"cascade_robustness.png"):
        if not path.exists():raise SystemExit(f"Final synthesis waits for {path}")
    raw_topo=pd.read_csv(topology/"policy_results.csv")
    raw_cap=pd.read_csv(capacity/"policy_results.csv")
    if len(raw_topo)!=5460 or len(raw_cap)!=18720:raise ValueError("Final matrix counts do not match protocol")
    full_topology=merge_topology(pd.read_csv(old/"policy_results.csv"),raw_topo)
    cascade_rows=pd.read_csv(cascade/"results.csv")
    cascade_protocol=json.loads((cascade/"protocol.json").read_text())
    acceptance=dict(topology=verify_grid(full_topology),capacity=verify_grid(raw_cap,capacity=True),
        cascade=verify_cascade(cascade_rows,cascade_protocol["config"]))
    out=ROOT/"deliverables/three_domain_results";out.mkdir(parents=True,exist_ok=True)
    (out/"SYNTHESIS_COMPLETE.json").unlink(missing_ok=True)
    a=pd.read_csv(old/"summary.csv")
    a=a[a["mode"].isin(["zero_shot","in_domain","baseline"])].copy()
    a["source"]=a.apply(lambda r:("airline" if r.network=="rail" else "rail") if r["mode"]=="zero_shot" else r.network if r["mode"]=="in_domain" else "baseline",axis=1)
    b=pd.read_csv(topology/"summary.csv")
    combined=pd.concat([a,b],ignore_index=True)
    combined=combined.drop_duplicates(["source","network","fraction","method","mode"])
    combined.to_csv(out/"topology_generalization.csv",index=False)
    c=pd.read_csv(capacity/"summary.csv");c.to_csv(out/"unified_capacity_generalization.csv",index=False)
    structures=pd.concat([pd.read_csv(old/"structural_results.csv"),pd.read_csv(topology/"structural_results.csv")],ignore_index=True)
    structure_keys=["network","scope","attack","fraction","repeat"]
    for metric in ["largest_weak_component_fraction","reachable_od_fraction"]:
        spans=structures.groupby(structure_keys)[metric].agg(lambda x:x.max()-x.min())
        if (spans>1e-12).any():raise ValueError("Repeated structural contexts disagree")
    structures=structures.drop_duplicates(structure_keys)
    if set(structures[structure_keys].itertuples(index=False,name=None))!=set(full_topology[structure_keys].itertuples(index=False,name=None)):
        raise ValueError("Incomplete structural matrix")
    structures=enrich_structure(ROOT,structures,topology)
    structural_auc(structures).to_csv(out/"structural_auc_0_to_30pct.csv",index=False)
    structures.to_csv(out/"structural_resilience.csv",index=False)
    seeds,paired=paired_capacity(raw_cap)
    seeds.to_csv(out/"capacity_greedy_comparison_by_seed.csv",index=False)
    paired.to_csv(out/"capacity_greedy_comparison.csv",index=False)
    capacity_binding(raw_cap).to_csv(out/"capacity_binding_controls.csv",index=False)
    (out/"acceptance.json").write_text(json.dumps(acceptance,indent=2),encoding="utf-8")
    pd.read_csv(cascade/"summary.csv").to_csv(out/"airline_cascade_summary.csv",index=False)
    shutil.copyfile(cascade/"cascade_robustness.png",out/"airline_cascade_robustness.png")
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,target in zip(axes,["airline","rail","freight"]):
        chosen=structures[(structures.network==target)&(structures.scope=="node")]
        for kind,linestyle in [("random","-"),("targeted","--")]:
            curve=chosen[chosen.attack==kind].groupby("fraction").mean(numeric_only=True)
            for metric,label in [("largest_weak_component_fraction","Largest component"),("reachable_od_fraction","OD reachability")]:
                ax.plot(curve.index,curve[metric],linestyle,marker="o",label=kind+": "+label)
        ax.set(title=target,xlabel="Removed node fraction",ylim=(-.02,1.02));ax.grid(alpha=.25)
        ax.legend(fontsize=6)
    axes[0].set_ylabel("Fraction relative to original network/cohort")
    fig.tight_layout();fig.savefig(out/"structural_components_vs_reachability.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,target in zip(axes,["airline","rail","freight"]):
        chosen=c[(c.network==target)&(c.fraction==.1)]
        for source in ["airline","rail","freight"]:
            g=chosen[(chosen.source==source)&(chosen.method=="guided_two_hop")].sort_values("pressure")
            ax.errorbar(g.pressure,g.served_fraction,yerr=g.seed_std.fillna(0),marker="o",capsize=2,label=source+" source")
        for method in ["two_hop_multi_factor","global_teacher","global_teacher_unbounded"]:
            g=chosen[chosen.method==method].sort_values("pressure")
            ax.plot(g.pressure,g.served_fraction,"--",label=method)
        ax.set(title=target,xlabel="Expected initially remaining capacity",ylim=(-.02,1.02));ax.grid(alpha=.25)
    axes[0].set_ylabel("Served normalized flow fraction")
    axes[-1].legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/"capacity_transfer_10pct.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,target in zip(axes,["airline","rail","freight"]):
        chosen=combined[(combined.network==target)&(combined.method=="mlp_guided")]
        for source,g in chosen.groupby("source"):
            g=g.sort_values("fraction");ax.errorbar(g.fraction,g.service_rate,yerr=g.seed_std.fillna(0),marker="o",capsize=2,label=source+" source")
        for method in ["two_hop_greedy","teacher"]:
            g=combined[(combined.network==target)&(combined.method==method)].sort_values("fraction")
            ax.plot(g.fraction,g.service_rate,"--",label=method)
        ax.set(title=target,xlabel="Attack fraction",ylim=(-.02,1.02));ax.grid(alpha=.25);ax.legend(fontsize=6)
    axes[0].set_ylabel("Held-out topological route completion")
    fig.tight_layout();fig.savefig(out/"topology_transfer.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    capacity_methods=["guided_two_hop","rl_two_hop","guided_one_hop","guided_local_progress"]
    labels=["Guided\n2-hop","RL only\n2-hop","Guided\n1-hop","Local\nprogress"]
    for ax,target in zip(axes,["airline","rail","freight"]):
        chosen=c[(c.network==target)&(c.fraction==.1)&(c.pressure==.5)]
        for i,source in enumerate(["airline","rail","freight"]):
            group=chosen[(chosen.source==source)&chosen.method.isin(capacity_methods)].set_index("method").loc[capacity_methods]
            ax.bar([x+(i-1)*.24 for x in range(4)],group.served_fraction,width=.24,
                yerr=group.seed_std.fillna(0),capsize=2,label=source+" source")
        greedy=chosen[chosen.method=="two_hop_multi_factor"].served_fraction.iloc[0]
        ax.axhline(greedy,color="gray",linestyle="--",label="Two-hop heuristic")
        ax.set(title=target,ylim=(-.02,1.02));ax.set_xticks(range(4),labels,fontsize=7);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Served flow at 10% attacks, 50% initial capacity")
    axes[-1].legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/"capacity_ablation_10pct_50capacity.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    domains=["airline","rail","freight"]
    for ax,title,frame,method,metric in [(axes[0],"Topology",combined,"mlp_guided","service_rate"),
        (axes[1],"Simulated capacity (50% initially remaining)",c[c.pressure==.5],"guided_two_hop","served_fraction")]:
        selected=frame[(frame.fraction==.1)&(frame.method==method)]
        matrix=selected.pivot(index="source",columns="network",values=metric).loc[domains,domains]
        errors=selected.pivot(index="source",columns="network",values="seed_std").loc[domains,domains].fillna(0)
        ax.imshow(matrix,vmin=0,vmax=1,cmap="Blues")
        for i in range(3):
            for j in range(3):
                value=matrix.iloc[i,j];error=errors.iloc[i,j]
                ax.text(j,i,f"{100*value:.1f}%\n+/- {100*error:.1f} pp",ha="center",va="center",fontsize=8,
                    color="white" if value>.65 else "black")
        ax.set(title=title,xlabel="Target network");ax.set_xticks(range(3),domains);ax.set_yticks(range(3),domains)
    axes[0].set_ylabel("Source network")
    fig.suptitle("10% attacks: diagonal in-domain; off-diagonal frozen transfer",fontsize=11)
    fig.tight_layout();fig.savefig(out/"three_domain_transfer_matrices.png",dpi=180);plt.close(fig)
    files=[old/"protocol.json",topology/"protocol.json",capacity/"protocol.json",topology/"policy_results.csv",capacity/"policy_results.csv",old/"policy_results.csv",Path(__file__),ROOT/"src/transnet/extension_delivery.py",cascade/"protocol.json",cascade/"results.csv",cascade/"summary.csv",cascade/"cascade_robustness.png"]
    storage_adapter=capacity/"storage_runtime_adapter.json"
    if storage_adapter.exists():
        adapter_record=json.loads(storage_adapter.read_text())
        files.append(storage_adapter)
        for name,expected in adapter_record["code_sha256"].items():
            source=ROOT/name
            if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
                raise ValueError("Capacity storage adapter changed: "+name)
            files.append(source)
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out/"source_sha256.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    text="""Three-domain extension: completed matrices

Topology: original air/rail transfer plus incoming freight and freight-source reverse transfer. Freight is the author-published 2018 liner-service connectivity projection, not nonstop voyage adjacency.

Unified capacity: identical local six-feature NEXT_HOP/REJECT reservation task and common 30-input MLP schema with candidate-specific visible continuations. All capacities, background loads and delays are explicitly simulated normalized flow units on separate real topologies. All six transfer directions use source-only selection and frozen target evaluation. No claim of observed rail/freight operational recovery.

Read both served flow and cost/delay. Error bars show variation across three training seeds, not a confidence interval over all possible disruptions. Baseline random replicates are balanced within each attack condition.

Course connection: structural components and OD reachability measure topology; capacity reservation measures maintained function under resource constraints. Completed airline cascade analysis measures flow redistribution/overload separately. These are complementary experiments, not one validated end-to-end cross-domain capacity-cascade RL system.

Do not claim that the learned method beats the heuristic unless the matched completed tables support it. A completed experimental matrix is not proof of superiority. AUC, if reported, covers attack fractions 0 through 0.30, not an observed full critical threshold.
"""
    main_comparison=paired[(paired.method=="guided_two_hop")&(paired["mode"]=="zero_shot")&(paired.fraction==.1)&(paired.pressure==.5)]
    text+="\nMatched main-method differences at 10% attacks and 50% initial remaining capacity:\n"
    text+=main_comparison[["source","network","service_delta_pp","service_delta_seed_std","utility_delta","minimum_seed_service_delta_pp"]].to_string(index=False)
    text+="\nPositive/negative differences must both be reported. Seed consistency does not establish statistical significance.\n"
    (out/"READ_RESULTS.txt").write_text(text,encoding="utf-8")
    output_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()
        if p.is_file() and p.name!="SYNTHESIS_COMPLETE.json"}
    marker=dict(finished_unix=time.time(),topology_units=9204,capacity_units=18720,cascade_units=504,
        output_sha256=output_hashes)
    temporary=out/"SYNTHESIS_COMPLETE.tmp"
    temporary.write_text(json.dumps(marker,indent=2),encoding="utf-8")
    temporary.replace(out/"SYNTHESIS_COMPLETE.json")
    print("Final three-domain evidence bundle:",out)

if __name__=="__main__":main()
