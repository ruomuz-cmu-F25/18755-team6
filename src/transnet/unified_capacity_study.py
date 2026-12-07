"""Declared normalized capacity simulation on observed, separate topologies."""
from dataclasses import replace
import hashlib
import random
import networkx as nx
import numpy as np
import pandas as pd
from .freight_transfer import attack
from .unified_capacity_domain import CapacityScenario, CapacityReservationDomain, REJECT


METHODS={"guided_two_hop":(2,(),True),"rl_two_hop":(2,(),False),
         "guided_one_hop":(1,(),True),"guided_local_progress":(2,(),True)}


def profile(root,network):
    """Target nominal covariates may normalize themselves; no target labels used.

    Capacity is rank-mapped to 2..8 artificial flow units. Air flight frequency,
    freight published shared-service weight, and rail endpoint degree are only
    proxies. Great-circle distance, route distance and unit rail link length
    are cost proxies. Nothing here estimates operational spare seats/TEU.
    """
    if network.name=="airline":
        rows=pd.read_csv(root/"data/processed/routes.csv")
        lookup={(str(r.ORIGIN),str(r.DEST)):(r.flights,r.mean_distance) for r in rows.itertuples()}
    elif network.name=="freight":
        rows=pd.read_excel(root/"data/raw/freight_glsn_2018/Edge 2018_with great circle distance (GC) and weight.xlsx")
        lookup={(r.port1,r.port2):(r.weight,r.GC) for r in rows.itertuples()}
    else:
        lookup={e:(network.graph.out_degree(e[0])+network.graph.in_degree(e[1]),1.) for e in network.graph.edges()}
    edges=sorted(network.graph.edges())
    weights=np.array([lookup[e][0] for e in edges],dtype=float)
    costs=np.array([lookup[e][1] for e in edges],dtype=float)
    if not np.isfinite(weights).all() or not np.isfinite(costs).all() or np.any(weights<=0) or np.any(costs<=0):
        raise ValueError("Source proxy values must be finite and positive")
    # Same values always have identical rank; reciprocal freight arcs agree.
    unique=np.unique(weights)
    ranks=np.searchsorted(unique,weights)/max(1,len(unique)-1)
    capacity={e:int(2+np.floor(6*ranks[i])) for i,e in enumerate(edges)}
    denominator=float(np.quantile(costs,.95))
    normalized_cost={e:float(np.clip(costs[i]/denominator,.01,1.)) for i,e in enumerate(edges)}
    return capacity,normalized_cost


def scenario(network,capacity,cost,split,seed,scope,kind,fraction,pressure,requests=64,pool_size=16):
    if not 0<pressure<=1 or requests<1 or pool_size<1:raise ValueError("Invalid scenario size/pressure")
    rng=random.Random(seed)
    pool=rng.sample(network.splits[split],min(pool_size,len(network.splits[split])))
    demands=[pool[i%len(pool)] for i in range(requests)]
    rng.shuffle(demands)
    graph=attack(network,scope,kind,fraction,seed+3000000)
    available=frozenset(graph.edges())
    generator=np.random.default_rng(seed)
    background,delay={},{}
    resources={}
    for edge in sorted(capacity):
        resource=tuple(sorted(edge)) if network.name=="freight" else edge
        if resource not in resources:
            remaining=int(np.count_nonzero(generator.random(capacity[edge]) < pressure))
            load=capacity[edge]-remaining
            resources[resource]=(load,float(.4*load/capacity[edge]+generator.uniform(0,.2)))
        background[edge],delay[edge]=resources[resource]
    return CapacityScenario(capacity,background,cost,delay,available,tuple(demands),network.name=="freight")


def uncapacitated(scenario):
    return replace(scenario,capacity={e:1000000 for e in scenario.capacity},background={e:0 for e in scenario.capacity})


def fingerprint(model):
    return hashlib.sha256(model.hidden.tobytes()+model.output.tobytes()+
        model.hidden_bias.tobytes()+np.asarray([model.output_bias],dtype=float).tobytes()).hexdigest()


def choose(env,policy,model=None,nominal_path=None):
    if policy in ("global_teacher","global_teacher_unbounded"):
        return env.teacher_next_action()
    observation=env.current_observation()
    options=[e for e in observation.local_edges if e.edge_id!=REJECT]
    if policy=="static_route":
        if nominal_path is None or env.current not in nominal_path:return REJECT
        i=nominal_path.index(env.current)
        if i+1==len(nominal_path):return REJECT
        edge=(env.current,nominal_path[i+1]);candidate=env.ids.get(edge)
        return candidate if candidate in env.available_actions() else REJECT
    if policy=="two_hop_multi_factor":
        if not options:return REJECT
        # Only the current two-hop edges and nominal destination progress.
        distances=env._nominal_distances[env.destination]
        def score(edge):
            node=edge.destination
            continuations=[w for w in env.graph.successors(node) if env._feasible((node,w))]
            tail=0 if node==env.destination else min((1+distances.get(w,10000) for w in continuations),default=10000)
            return (tail+.1*(edge.normalized_cost+edge.normalized_delay)-.05*edge.remaining_capacity_ratio,edge.edge_id)
        return min(options,key=score).edge_id
    if policy=="student":
        # Deterministic ties; inference never advances the training RNG.
        return observation.local_edges[int(np.argmax(model.values(observation)))].edge_id
    raise ValueError(policy)


def evaluate(network,case,policy,model=None,method="guided_two_hop"):
    radius,mask,_=METHODS[method]
    actual=uncapacitated(case) if policy=="global_teacher_unbounded" else case
    observation_radius=radius if policy in ("student","two_hop_multi_factor") else 1
    env=CapacityReservationDomain(network.graph,actual,radius=observation_radius,mask=mask,max_hops=64,
        progress_prior="local" if method=="guided_local_progress" else "nominal")
    initial=fingerprint(model) if model is not None else None
    success=[]
    for origin,destination in case.requests:
        env.begin_request(origin,destination)
        nominal_path=nx.shortest_path(network.graph,origin,destination) if policy=="static_route" else None
        while not env.done:
            env.step(choose(env,policy,model,nominal_path))
        success.append(int(env.current==destination and env.done))
    env.assert_capacity_invariant()
    if model is not None and fingerprint(model)!=initial:raise AssertionError("Frozen capacity weights changed")
    return {**env.metrics(),"od_success":success,
        "capacity_saturated_resource_fraction":sum(v==0 for v in env.remaining.values())/max(1,len(env.remaining)),
        "initial_capacity_saturated_resource_fraction":sum(v==0 for v in env.initial_remaining.values())/max(1,len(env.remaining))}
