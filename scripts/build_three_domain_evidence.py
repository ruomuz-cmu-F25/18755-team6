"""Bind the nine-slide final talk to completed three-domain evidence only."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from transnet.extension_delivery import merge_topology,verify_grid
from build_presentation_evidence import extract as operational_evidence

DOMAINS=["airline","rail","freight"]
LABELS=["Airline","TfL Tube","Freight"]


def aggregate(raw,capacity=False):
    """Collapse raw policy records into one mean +/- seed-SD row per comparison.

    Averaging order: (1) random repeats within each scope/attack/seed condition,
    (2) the four node/edge x random/targeted conditions with equal weight,
    (3) training seeds. Without step (1), five random repeats would outweigh one
    targeted realization. ``seed_std`` is the SD across seeds after step (2);
    it is 0 when only one seed exists (baselines). ``capacity=True`` also keys on
    the expected-remaining-capacity ``pressure`` and uses ``served_fraction``.
    """
    conditions=["source","network","scope","attack","fraction"]+(["pressure"] if capacity else [])+["method","mode","training_seed"]
    metric="served_fraction" if capacity else "service_rate"
    balanced=raw.groupby(conditions,as_index=False)[metric].mean()
    seed_keys=[k for k in conditions if k not in ("scope","attack")]
    seeds=balanced.groupby(seed_keys,as_index=False)[metric].mean()
    keys=[k for k in seed_keys if k!="training_seed"]
    result=seeds.groupby(keys,as_index=False).agg(mean=(metric,"mean"),seed_std=(metric,"std"))
    result["seed_std"]=result.seed_std.fillna(0.)
    return result


def extract(root=ROOT):
    """Verify sealed evidence, then compute every number used by the talk and report.

    Checks, in order: hashes of completed synthesis outputs (SYNTHESIS_COMPLETE.json),
    completion flags for the topology/capacity/cascade grids (acceptance.json), and
    hashes of source records (source_sha256.json). Any mismatch raises ValueError,
    so partial or edited results can never become report numbers.
    Returns a dict of tables, callouts and the source hashes that were used.
    """
    root=Path(root)
    folder=root/"deliverables/three_domain_results"
    sealed=json.loads((folder/"SYNTHESIS_COMPLETE.json").read_text())
    for name,expected in sealed["output_sha256"].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Completed result artifact changed: "+name)
    acceptance=json.loads((folder/"acceptance.json").read_text())
    if not all(acceptance.get(name,{}).get("complete") for name in ("topology","capacity","cascade")):
        raise ValueError("All three completed evidence grids are required")
    manifest=json.loads((folder/"source_sha256.json").read_text())
    for name,expected in manifest.items():
        # Manifest keys were recorded on Windows (backslashes); normalize so POSIX can open them.
        if hashlib.sha256((root/name.replace(chr(92),"/")).read_bytes()).hexdigest()!=expected:
            raise ValueError("Final evidence source changed: "+name)
    old=root/"outputs/final_study_v2/transfer"
    extension=root/"outputs/freight_transfer_v1"
    capacity=root/"outputs/unified_capacity_v1"
    topo=merge_topology(pd.read_csv(old/"policy_results.csv"),pd.read_csv(extension/"policy_results.csv"))
    cap=pd.read_csv(capacity/"policy_results.csv")
    verify_grid(topo);verify_grid(cap,capacity=True)
    ts,cs=aggregate(topo),aggregate(cap,capacity=True)
    def at(frame,source,target,method):
        selected=frame[(frame.source==source)&(frame.network==target)&(frame.method==method)&(frame.fraction==.1)]
        if "pressure" in frame:selected=selected[selected.pressure==.5]
        if len(selected)!=1:raise ValueError("Missing or ambiguous slide comparison")
        return selected.iloc[0]
    def matrix(frame,method,baseline):
        rows=[["Source / target",*LABELS]]
        for source,label in zip(DOMAINS,LABELS):
            rows.append([label,*[f"{100*at(frame,source,target,method)['mean']:.1f}%" for target in DOMAINS]])
        rows.append(["Two-hop rule",*[f"{100*at(frame,'baseline',target,baseline)['mean']:.1f}%" for target in DOMAINS]])
        return rows
    structure=pd.read_csv(folder/"structural_resilience.csv")
    structural=[]
    for metric,attack,label in [("largest_weak_component_fraction","targeted","Largest component, targeted"),
        ("reachable_od_fraction","targeted","OD reachability, targeted"),("reachable_od_fraction","random","OD reachability, random")]:
        values=[]
        for target in DOMAINS:
            group=structure[(structure.network==target)&(structure.scope=="node")&(structure.attack==attack)&(structure.fraction==.1)]
            values.append(100*float(group[metric].mean()))
        structural.append(dict(name=label,values=values))
    op=operational_evidence(root=root,run=root/"outputs/conditional_recovery_memoryfix_v2/study")
    if not op["recovery_final"]:raise ValueError("Complete independent airline timetable test is required")
    selected=op["selected_method"]
    op_rows=pd.read_csv(root/"outputs/conditional_recovery_memoryfix_v2/study/test_by_seed.csv")
    main=op_rows[op_rows.method==selected]
    baseline=op_rows[op_rows.method=="two_hop_greedy"]
    utility_gain=100*float(main.utility_gain.mean())/float(baseline.utility.mean())
    service_gain=100*float(main.service_gain.mean())
    linked=op_rows[op_rows.method=='linked_batch'];pooled=op_rows[op_rows.method=='pooled_batch']
    association_utility=100*(float(linked.utility.mean())/float(pooled.utility.mean())-1)
    association_service=100*(float(linked.service_rate.mean())-float(pooled.service_rate.mean()))
    variants=[("guided_two_hop","Guided two-hop"),("rl_two_hop","RL without teacher"),
        ("guided_one_hop","Guided one-hop"),("guided_local_progress","Local progress"),
        ("two_hop_multi_factor","Two-hop rule")]
    ablation=[dict(name=label,values=[100*float(at(cs,"baseline" if method=="two_hop_multi_factor" else "airline",target,method)["mean"]) for target in DOMAINS]) for method,label in variants]
    paired=pd.read_csv(folder/"capacity_greedy_comparison.csv")
    main_pairs=paired[(paired.method=="guided_two_hop")&(paired["mode"]=="zero_shot")&(paired.fraction==.1)&(paired.pressure==.5)]
    if len(main_pairs)!=6:raise ValueError("Six frozen transfer directions required")
    wins=int((main_pairs.service_delta_pp>1e-9).sum())
    sources={**manifest,**op["source_sha256"]}
    for name in ["structural_resilience.csv","capacity_greedy_comparison.csv"]:
        path=folder/name;sources[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ["scripts/build_three_domain_evidence.py","scripts/build_three_domain_presentation.mjs","scripts/refresh_three_domain_presentation.py"]:
        sources[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    return dict(synthetic_fixture=False,complete=True,source_sha256=sources,
        dataset_table=[["Network","Observed topology","Shared capacity experiment"],
            ["US airline","352 airports, 6,088 directed routes","Frequency-based capacity proxy"],
            ["TfL Tube","272 stations, 624 directed sections","Degree-based capacity proxy"],
            ["Freight shipping","887 ports, 14,052 service links","Published-weight capacity proxy"]],
        structural_chart=structural,cascade_chart=op["cascade_chart"],
        topology_matrix=matrix(ts,"mlp_guided","two_hop_greedy"),
        capacity_matrix=matrix(cs,"guided_two_hop","two_hop_multi_factor"),capacity_ablation=ablation,
        transfer_callout=f"Airline to Tube: frozen topology policy {100*float(at(ts,'airline','rail','mlp_guided')['mean']):.1f}% service, versus {100*float(at(ts,'rail','rail','mlp_guided')['mean']):.1f}% for its Tube-trained counterpart.",
        capacity_comparison=f"At this setting, mean service exceeds the two-hop rule in {wins} of six transfer directions.",
        association_callout=f"Matched airline ablation: linked inputs add {association_service:+.2f} pp service and {association_utility:+.2f}% utility versus pooling",
        operational_callout=f"Separate timetable test: utility {utility_gain:+.1f}%, passenger service {service_gain:+.2f} pp versus two-hop greedy",
        recovery_table=op["recovery_table"],selected_method=selected,
        recovery_advantage=bool(op["recovery_assessment"]["method_advantage_supported"]))
