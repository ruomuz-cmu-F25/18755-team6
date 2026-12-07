"""Build final-report tables/figures from completed, hash-verified evidence.

No training is run. Random attack repeats are averaged within condition before
averaging conditions and training seeds. All reported percentages retain the
original request/flow/node denominators declared in the experiment protocols.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from build_three_domain_evidence import extract

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"report/final"
D=ROOT/"deliverables/three_domain_results"
DOMAINS=["airline","rail","freight"]
LABEL={"airline":"Airline","rail":"Tube","freight":"Freight"}
COLORS={"airline":"#147D92","rail":"#C36A26","freight":"#78539A"}


def tabular(name,layout,head,rows):
    """Write a booktabs LaTeX tabular to report/final/tables/<name>.

    layout: LaTeX column spec such as "lrrr"; head: header row (LaTeX source,
    without the trailing ``\\``); rows: lists of pre-formatted cell strings.
    """
    body=[r"\begin{tabular}{"+layout+"}",r"\toprule",head+r" \\",r"\midrule"]
    body += [" & ".join(row)+r" \\" for row in rows]
    body += [r"\bottomrule",r"\end{tabular}"]
    (OUT/"tables"/name).write_text("\n".join(body)+"\n",encoding="utf-8")


def main():
    """Regenerate all report tables, figures and result_audit.json. No training.

    Data flow: extract() verifies sealed evidence -> condition-balanced summary CSVs
    in deliverables/three_domain_results -> tables/*.tex and figures/*.pdf under
    report/final. Random repeats are averaged within each condition before
    conditions and seeds, matching Section V of the report.
    """
    evidence=extract(ROOT)  # Complete grids + sealed byte identities, never partial runs.
    (OUT/"figures").mkdir(parents=True,exist_ok=True)
    (OUT/"tables").mkdir(exist_ok=True)
    shutil.copyfile(ROOT/"report/IEEEtran.cls",OUT/"IEEEtran.cls")
    topo=pd.read_csv(D/"topology_generalization.csv")
    cap=pd.read_csv(D/"unified_capacity_generalization.csv")
    structural=pd.read_csv(D/"structural_resilience.csv")
    cascade=pd.read_csv(D/"airline_cascade_summary.csv")
    op=pd.read_csv(ROOT/"outputs/conditional_recovery_memoryfix_v2/study/test_by_seed.csv")
    def at(frame,source,target,method,fraction=.1,pressure=None):
        """Return the single summary row for source -> target and method.

        fraction is the attack fraction (default 10%); pressure selects the capacity
        level for the common-capacity frame. Raises ValueError unless exactly one row
        matches, so a missing or duplicated condition cannot silently enter a table.
        """
        x=frame[(frame.source==source)&(frame.network==target)&(frame.method==method)&(frame.fraction==fraction)]
        if pressure is not None:x=x[x.pressure==pressure]
        if len(x)!=1:raise ValueError((source,target,method,len(x)))
        return x.iloc[0]
    metric=lambda row:100*row.service_rate
    selected=[("airline","rail"),("airline","freight"),("freight","airline")]
    rows=[];details=[]
    for source,target in selected:
        a=at(topo,source,target,"mlp_guided");b=at(topo,target,target,"mlp_guided");c=at(topo,"baseline",target,"static_route")
        rows.append([LABEL[source]+r" $\to$ "+LABEL[target],f"{metric(a):.2f} $\\pm$ {100*a.seed_std:.2f}",f"{metric(b)+1e-9:.2f}",f"{metric(c)+1e-9:.2f}"])
        details.append(dict(source=source,target=target,service=metric(a),seed_sd=100*a.seed_std,target_trained=metric(b),fixed_routes=metric(c)))
    tabular("main_transfer.tex","lrrr",r"Transfer & Frozen & Target-trained & Fixed",rows)
    for frame,method,file,column in [(topo,"mlp_guided","topology_matrix.tex","service_rate"),(cap,"guided_two_hop","capacity_matrix.tex","served_fraction")]:
        rows=[]
        for source in DOMAINS:
            values=[100*at(frame,source,target,method,pressure=.5 if frame is cap else None)[column] for target in DOMAINS]
            rows.append([LABEL[source],*[f"{v:.1f}" for v in values]])
        baseline="two_hop_multi_factor" if frame is cap else "two_hop_greedy"
        rows.append(["Two-hop rule",*[f"{100*at(frame,'baseline',target,baseline,pressure=.5 if frame is cap else None)[column]:.1f}" for target in DOMAINS]])
        tabular(file,"lrrr",r"Source / target & Airline & Tube & Freight",rows)
    # All nine source-target tests, with seed variation and a matched strong rule.
    rows=[]; matched=[]
    for source in DOMAINS:
        for target in DOMAINS:
            learner=at(topo,source,target,"mlp_guided")
            rule=at(topo,"baseline",target,"two_hop_greedy")
            gap=100*(learner.service_rate-rule.service_rate)
            rows.append([LABEL[source]+r" $\to$ "+LABEL[target],rf"{100*learner.service_rate+1e-9:.2f} $\pm$ {100*learner.seed_std:.2f}",f"{100*rule.service_rate+1e-9:.2f}",f"{gap:+.2f}"])
            matched.append(dict(source=source,target=target,service_percent=100*learner.service_rate,training_seed_sd_pp=100*learner.seed_std,two_hop_percent=100*rule.service_rate,learner_minus_rule_pp=gap))
    tabular("topology_matrix.tex","lrrr",r"Source $\to$ target & Guided MLP & Rule & Gap",rows)
    (OUT/"topology_matched_comparison.json").write_text(json.dumps(matched,indent=2),encoding="utf-8")
    rows=[]
    for network in DOMAINS:
        g=structural[(structural.network==network)&(structural.scope=="node")&(structural.fraction==.1)]
        targeted=g[g.attack=="targeted"].mean(numeric_only=True);random=g[g.attack=="random"].mean(numeric_only=True)
        rows.append([LABEL[network],f"{100*targeted.largest_weak_component_fraction:.2f}",f"{100*targeted.reachable_od_fraction:.1f}",f"{100*random.reachable_od_fraction:.1f}"])
    tabular("structural.tex","lrrr",r"Network & Target LCC & Target OD & Random OD",rows)
    binding=pd.read_csv(D/"capacity_binding_controls.csv").groupby(["network","scope","attack","fraction","pressure"],as_index=False).mean(numeric_only=True)
    binding=binding[(binding.fraction==.1)&(binding.pressure==.5)].groupby("network").mean(numeric_only=True)
    tabular("capacity_controls.tex","lrrr",r"Network & Limited & Unbounded & Gap (pp)",[[LABEL[n],f"{100*binding.loc[n,'served_fraction_limited']:.2f}",f"{100*binding.loc[n,'served_fraction_unbounded']:.2f}",f"{binding.loc[n,'service_difference_unbounded_minus_limited_pp']:.2f}"] for n in DOMAINS])
    case=cascade[(cascade.scope=="compound")&(cascade.fraction==.1)&(cascade.tolerance==.2)].set_index(["policy","attack"])
    names=[("static","Fixed paths"),("shortest","Shortest rerouting"),("capacity_only","Capacity admission"),("multi_factor","Multi-factor admission")]
    tabular("cascade.tex","lrr",r"Routing rule & Random & Targeted",[[label,f"{100*case.loc[(name,'random'),'served_flow_fraction']:.2f}",f"{100*case.loc[(name,'targeted'),'served_flow_fraction']:.2f}"] for name,label in names])
    op_seed=op.groupby(["method","training_seed"],as_index=False)[["utility","service_rate"]].mean()
    op_mean=op_seed.groupby("method")[["utility","service_rate"]].mean()
    op_sd=op_seed.groupby("method")["utility"].std()
    op_names=[("linked_local","Linked + local teacher"),("linked_batch","Linked + joint teacher"),("pooled_batch","Pooled + joint teacher"),("two_hop_greedy","Two-hop rule"),("static_route","Fixed original route"),("teacher","Full-information teacher")]
    rows=[]
    for name,label in op_names:
        utility=f"{op_mean.loc[name,'utility']:,.1f}"
        if name in ("linked_local","linked_batch","pooled_batch"):utility+=f" $\\pm$ {op_sd[name]:.1f}"
        rows.append([label,utility,f"{100*op_mean.loc[name,'service_rate']:.2f}"])
    tabular("operational.tex","lrr",r"Method & Batch utility & Service (\%)",rows)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight","pdf.fonttype":42})
    fig,axes=plt.subplots(1,3,figsize=(7.12,2.35),sharey=True)
    for ax,n in zip(axes,DOMAINS):
        g=structural[(structural.network==n)&(structural.scope=="node")]
        for attack,metric,label,color,style in [("random","reachable_od_fraction","Random OD","#147D92","-"),("targeted","reachable_od_fraction","Targeted OD","#C36A26","-"),("targeted","largest_weak_component_fraction","Targeted LCC","#728290","--")]:
            s=g[g.attack==attack].groupby("fraction")[metric].mean();ax.plot(100*s.index,100*s.values,label=label,color=color,linestyle=style,marker="o",markersize=2.5)
        ax.set(title=LABEL[n],xlabel="Nodes removed (%)",ylim=(-2,102),xticks=[0,10,20,30]);ax.grid(alpha=.2)
    axes[0].set_ylabel("Original fraction retained (%)");axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.27),ncol=3,frameon=False,fontsize=8)
    fig.subplots_adjust(bottom=.28,wspace=.16);fig.savefig(OUT/"figures/structural_curves.pdf");plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.12,2.4),sharey=True)
    for ax,n in zip(axes,DOMAINS):
        for source in DOMAINS:
            g=topo[(topo.network==n)&(topo.source==source)&(topo.method=="mlp_guided")].sort_values("fraction")
            ax.plot(100*g.fraction,100*g.service_rate,label=LABEL[source]+" source",color=COLORS[source],marker="o",markersize=2.5,linewidth=1.2)
            ax.fill_between(100*g.fraction,100*(g.service_rate-g.seed_std).clip(lower=0),100*(g.service_rate+g.seed_std).clip(upper=1),color=COLORS[source],alpha=.13,linewidth=0)
        for method,label,color,style in [("two_hop_greedy","Two-hop rule","#263B4D","--"),("static_route","Fixed routes","#888888",":")]:
            g=topo[(topo.network==n)&(topo.source=="baseline")&(topo.method==method)].sort_values("fraction")
            ax.plot(100*g.fraction,100*g.service_rate,label=label,color=color,linestyle=style,linewidth=1.3)
        ax.set(title="Target: "+LABEL[n],xlabel="Attack fraction (%)",ylim=(-2,102),xticks=[0,10,20,30]);ax.grid(alpha=.2)
    axes[0].set_ylabel("Requests completed (%)");handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False,fontsize=7.2)
    fig.subplots_adjust(bottom=.27,wspace=.16);fig.savefig(OUT/"figures/topology_curves.pdf");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.12,2.35),sharey=True)
    for ax,kind in zip(axes,["random","targeted"]):
        for (name,label),color in zip(names,["#728290","#147D92","#C36A26","#78539A"]):
            g=cascade[(cascade.scope=="compound")&(cascade.attack==kind)&(cascade.tolerance==.2)&(cascade.policy==name)].sort_values("fraction")
            ax.plot(100*g.fraction,100*g.served_flow_fraction,label=label,color=color,marker="o",markersize=2.5)
        ax.set(title=kind.capitalize()+" compound damage",xlabel="Attack fraction (%)",ylim=(-2,102),xticks=[0,10,20,30]);ax.grid(alpha=.2)
    axes[0].set_ylabel("Original flow served (%)");handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=7.1)
    fig.subplots_adjust(bottom=.28,wspace=.15);fig.savefig(OUT/"figures/cascade_curves.pdf");plt.close(fig)
    selected_op=op_mean.loc["linked_local"];baseline_op=op_mean.loc["two_hop_greedy"]
    summary=dict(main_transfers=details,operational_utility_gain_percent=100*(selected_op.utility/baseline_op.utility-1),operational_service_delta_pp=100*(selected_op.service_rate-baseline_op.service_rate),capacity_controls=binding[["served_fraction_limited","served_fraction_unbounded","service_difference_unbounded_minus_limited_pp"]].to_dict("index"),source_sha256=evidence["source_sha256"])
    from summarize_freight_corridor import build as build_corridor
    summary["corridor_source_sha256"]=build_corridor(ROOT)
    (OUT/"result_audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    files=[*sorted((OUT/"tables").glob("*.tex")),*sorted((OUT/"figures").glob("*.pdf"))]
    print("Generated",len(files),"report assets; utility gain",summary["operational_utility_gain_percent"])

if __name__=="__main__":main()
