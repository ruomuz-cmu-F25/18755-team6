"""Independent condition-grid and matched-comparison checks for final delivery."""
from itertools import product
import numpy as np
import pandas as pd

DOMAINS=("airline","rail","freight")
TOPO_METHODS=("mlp_guided","gnn_bc","gnn_rl","gnn_guided","gnn_1hop","gnn_no_prior")
TOPO_BASELINES=("teacher","static_route","nominal_greedy","two_hop_greedy","random")
CAP_METHODS=("guided_two_hop","rl_two_hop","guided_one_hop","guided_local_progress")
CAP_BASELINES=("static_route","two_hop_multi_factor","global_teacher","global_teacher_unbounded")
CONTEXT=["network","scope","attack","fraction","repeat"]


def attach_original_sources(rows):
    rows=rows[rows["mode"].isin(["zero_shot","in_domain","baseline"])].copy()
    rows["source"]=rows.apply(lambda row:"baseline" if row["mode"]=="baseline" else
        row.network if row["mode"]=="in_domain" else "airline" if row.network=="rail" else "rail",axis=1)
    return rows


def merge_topology(original,extension):
    data=pd.concat([attach_original_sources(original),extension],ignore_index=True)
    keys=CONTEXT+["source","method","training_seed","mode"]
    duplicates=data[data.duplicated(keys,keep=False)]
    if len(duplicates):
        if set(duplicates["mode"])!={"baseline"}:raise ValueError("Repeated learned-policy units")
        for metric in ["service_rate","oracle_service_rate"]:
            spans=duplicates.groupby(keys)[metric].agg(lambda s:s.max()-s.min())
            if (spans>1e-12).any():raise ValueError("Repeated baseline results disagree")
    return data.drop_duplicates(keys).reset_index(drop=True)


def verify_grid(data,capacity=False,*,domains=DOMAINS,seeds=(42,43,44),fractions=(0.,.05,.1,.2,.3),repeats=5):
    methods=CAP_METHODS if capacity else TOPO_METHODS
    baselines=CAP_BASELINES if capacity else TOPO_BASELINES
    contexts=CONTEXT+(["pressure"] if capacity else [])
    keys=contexts+["source","method","training_seed","mode"]
    if data.duplicated(keys).any():raise ValueError("Duplicate final evaluation unit")
    expected=set()
    for network,scope,kind,fraction in product(domains,("node","edge"),("random","targeted"),fractions):
        n=repeats if kind=="random" and fraction>0 else 1
        for repeat in range(n):
            for pressure in ([.25,.5,1.] if capacity else [None]):
                context=(network,scope,kind,float(fraction),repeat)+((pressure,) if capacity else ())
                expected.update(context+("baseline",method,-1,"baseline") for method in baselines)
                expected.update(context+(source,method,seed,"in_domain" if source==network else "zero_shot")
                    for source,method,seed in product(domains,methods,seeds))
    actual=set(data[keys].itertuples(index=False,name=None))
    if actual!=expected:
        raise ValueError(f"Condition grid mismatch: missing={len(expected-actual)}, unexpected={len(actual-expected)}")
    metric="served_fraction" if capacity else "service_rate"
    if not np.isfinite(data[metric]).all() or not data[metric].between(0,1).all():raise ValueError("Invalid service fractions")
    return dict(policy_units=len(expected),contexts=len(data[contexts].drop_duplicates()),
        domains=list(domains),transfer_directions=len(domains)*(len(domains)-1),seeds=list(seeds),complete=True)


def paired_capacity(data,requests=64):
    keys=CONTEXT+["pressure"]
    baseline=data[data.method=="two_hop_multi_factor"][keys+["served_fraction","total_cost","total_delay"]]
    students=data[data["mode"]!="baseline"]
    pairs=students.merge(baseline,on=keys,suffixes=("","_greedy"),validate="many_to_one",how="left")
    if pairs.served_fraction_greedy.isna().any():raise ValueError("Missing matched greedy control")
    pairs["service_delta_pp"]=100*(pairs.served_fraction-pairs.served_fraction_greedy)
    pairs["utility_delta"]=pairs.served_fraction-pairs.served_fraction_greedy-.01*(
        pairs.total_cost+pairs.total_delay-pairs.total_cost_greedy-pairs.total_delay_greedy)/requests
    conditions=keys[:-2]+["pressure","source","method","mode","training_seed"]
    # Average random repeats first. Each attack type has equal weight.
    balanced=pairs.groupby(conditions,as_index=False).mean(numeric_only=True)
    by_seed=balanced.groupby(["network","fraction","pressure","source","method","mode","training_seed"],as_index=False).mean(numeric_only=True)
    summary=by_seed.groupby(["network","fraction","pressure","source","method","mode"],as_index=False).agg(
        service_delta_pp=("service_delta_pp","mean"),service_delta_seed_std=("service_delta_pp","std"),
        utility_delta=("utility_delta","mean"),minimum_seed_service_delta_pp=("service_delta_pp","min"),
        minimum_seed_utility_delta=("utility_delta","min"))
    return by_seed,summary


def capacity_binding(data):
    keys=CONTEXT+["pressure"]
    fields=["served_fraction","consumed_capacity_units","capacity_saturated_resource_fraction","initial_capacity_saturated_resource_fraction"]
    limited=data[data.method=="global_teacher"][keys+fields]
    unbounded=data[data.method=="global_teacher_unbounded"][keys+["served_fraction"]]
    paired=limited.merge(unbounded,on=keys,suffixes=("_limited","_unbounded"),validate="one_to_one")
    paired["service_difference_unbounded_minus_limited_pp"]=100*(paired.served_fraction_unbounded-paired.served_fraction_limited)
    return paired



def od_distance_metrics(graph,pairs):
    import networkx as nx
    origins={u for u,v in pairs if u in graph}
    distances={u:nx.single_source_shortest_path_length(graph,u) for u in origins}
    lengths=[distances[u][v] for u,v in pairs if u in distances and v in distances[u]]
    positive=[length for length in lengths if length>0]
    return dict(reachable_od_fraction=len(lengths)/len(pairs),
        mean_shortest_hops_when_reachable=float(np.mean(lengths)) if lengths else None,
        fixed_od_reciprocal_hop_efficiency=sum(1/length for length in positive)/len(pairs))


def enrich_structure(root,structures,topology_folder):
    from .topology_transfer import load_networks
    from .freight_transfer import load_freight,attack
    import json
    networks=load_networks(root);networks["freight"]=load_freight(root)
    saved_pairs=json.loads((topology_folder/"test_od_order.json").read_text())
    rows=[]
    for row in structures.to_dict("records"):
        network=networks[row["network"]]
        graph=attack(network,row["scope"],row["attack"],row["fraction"],2000100+row["repeat"])
        metrics=od_distance_metrics(graph,[tuple(pair) for pair in saved_pairs[row["network"]]])
        if abs(metrics["reachable_od_fraction"]-row["reachable_od_fraction"])>1e-12:
            raise ValueError("Reconstructed structural context differs from sealed evaluation")
        rows.append({**row,**metrics})
    return pd.DataFrame(rows)


def structural_auc(structures):
    from scipy.integrate import trapezoid
    rows=[]
    for key,group in structures.groupby(["network","scope","attack"]):
        curve=group.groupby("fraction").mean(numeric_only=True).sort_index()
        width=float(curve.index.max()-curve.index.min())
        if width<=0:raise ValueError("AUC requires a nonzero attack interval")
        for metric in ["largest_weak_component_fraction","reachable_od_fraction","fixed_od_reciprocal_hop_efficiency"]:
            rows.append(dict(network=key[0],scope=key[1],attack=key[2],metric=metric,
                attack_interval_min=float(curve.index.min()),attack_interval_max=float(curve.index.max()),
                normalized_auc=float(trapezoid(curve[metric],curve.index)/width)))
    return pd.DataFrame(rows)



def verify_cascade(data,config):
    keys=["scope","attack","fraction","tolerance","repeat","policy"]
    expected=set()
    for scope,kind,fraction,tolerance in product(config["scopes"],config["attacks"],config["fractions"],config["tolerances"]):
        n=config["random_repeats"] if kind=="random" and fraction>0 else 1
        expected.update((scope,kind,float(fraction),float(tolerance),repeat,policy)
            for repeat in range(n) for policy in config["policies"])
    if data.duplicated(keys).any() or set(data[keys].itertuples(index=False,name=None))!=expected:
        raise ValueError("Cascade simulation grid is incomplete")
    fields=["served_flow_fraction","inaccessible_endpoint_fraction","unadmitted_flow_fraction"]
    if not np.isfinite(data[fields].to_numpy()).all() or (data[fields]<-1e-12).any().any():
        raise ValueError("Invalid cascade flow fractions")
    if ((data[fields].sum(axis=1)-1).abs()>1e-10).any():
        raise ValueError("Cascade flow accounting does not close")
    return dict(complete=True,policy_units=len(expected),contexts=len(data[keys[:-1]].drop_duplicates()),
        claim_scope="Airline flow-redistribution heuristics, not cross-domain learned cascade control")
