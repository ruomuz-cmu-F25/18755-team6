"""Route-traffic overload cascades with policy-dependent redistribution.

A stylized network-science model, separate from seat/timetable recovery.
Flow is observed monthly route flight count; capacity is a tolerance proxy,
not measured airport throughput. A trip denotes route unavailability.
"""
from __future__ import annotations
import heapq
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from .topology_transfer import make_network, attack

POLICIES=("static", "shortest", "capacity_only", "multi_factor")


def load_cascade_network(root):
    path=Path(root)/"data/processed/routes.csv"
    frame=pd.read_csv(path)
    graph=nx.DiGraph()
    distance_scale=max(float(frame.mean_distance.median()),1.)
    delay_scale=max(float(frame.mean_arrival_delay.clip(lower=0).median()),1.)
    for row in frame.itertuples():
        if row.flights<=0 or str(row.ORIGIN)==str(row.DEST):
            continue
        graph.add_edge(str(row.ORIGIN),str(row.DEST),flow=float(row.flights),
            distance=max(float(row.mean_distance)/distance_scale,.001),
            delay=max(float(row.mean_arrival_delay),0.)/delay_scale)
    return make_network("airline",graph,str(path))


def initial_attack(network,scope,kind,fraction,seed):
    if scope!="compound":
        return attack(network,scope,kind,fraction,seed)
    nodes=attack(network,"node",kind,fraction,seed)
    edges=attack(network,"edge",kind,fraction,seed+10000)
    # Both attack sets are selected against the original graph.
    graph=network.graph.copy()
    graph.remove_nodes_from(set(graph)-set(nodes))
    graph.remove_edges_from(set(network.graph.edges())-set(edges.edges()))
    return graph


def choose_path(graph,origin,target,amount,loads,capacity,policy,weights,max_hops):
    """Hop-bounded Dijkstra; positive costs imply the optimum is loop-free."""
    frontier=[(0.,0,origin)]
    best={(origin,0):0.}
    previous={}
    while frontier:
        score,hops,node=heapq.heappop(frontier)
        if score!=best.get((node,hops)):
            continue
        if node==target:
            state=(node,hops)
            path=[node]
            while state in previous:
                state=previous[state]
                path.append(state[0])
            return list(reversed(path))
        if hops==max_hops:
            continue
        for nxt,data in graph[node].items():
            edge=(node,nxt)
            if policy in ("capacity_only","multi_factor") and loads[edge]+amount>capacity[edge]+1e-9:
                continue
            if policy=="multi_factor":
                utilization=(loads[edge]+amount)/capacity[edge]
                cost=(weights["distance"]*data["distance"]+weights["delay"]*data["delay"]
                      +weights["utilization"]*utilization**2+weights["connections"])
            else:
                cost=data["distance"]
            state=(nxt,hops+1)
            candidate=score+cost
            if candidate<best.get(state,float("inf")):
                best[state]=candidate
                previous[state]=(node,hops)
                heapq.heappush(frontier,(candidate,hops+1,nxt))
    return None


def simulate(network,graph,tolerance,policy,weights,max_hops=3):
    if policy not in POLICIES or tolerance<0 or max_hops<1:
        raise ValueError("Invalid cascade settings")
    graph=graph.copy()
    baseline=network.graph
    # Fixed full OD demand: all original routes, including failed endpoints.
    flows=sorted([(u,v,float(data["flow"])) for u,v,data in baseline.edges(data=True)],
                 key=lambda item:(-item[2],item[0],item[1]))
    total=sum(amount for _,_,amount in flows)
    capacity={(u,v):(1+tolerance)*float(data["flow"]) for u,v,data in baseline.edges(data=True)}
    paths={i:[u,v] for i,(u,v,_) in enumerate(flows)}
    history=[]
    secondary=set()
    rerouted=set()
    initial_edges=graph.number_of_edges()
    for round_number in range(baseline.number_of_edges()+1):
        loads={edge:0. for edge in graph.edges()}
        pending=[]
        for index,(origin,target,amount) in enumerate(flows):
            path=paths[index]
            if path is not None and (origin not in graph or target not in graph or
                    any(not graph.has_edge(u,v) for u,v in zip(path,path[1:]))):
                path=None
                paths[index]=None
            if path is None:
                pending.append(index)
            else:
                for edge in zip(path,path[1:]):
                    loads[edge]+=amount
        # Existing valid assignments stay put. Only disrupted/unadmitted flows
        # seek a new path; every policy receives the same descending-flow order.
        if policy!="static":
            for index in pending:
                origin,target,amount=flows[index]
                if origin not in graph or target not in graph:
                    continue
                path=choose_path(graph,origin,target,amount,loads,capacity,policy,weights,max_hops)
                if path is not None:
                    paths[index]=path
                    rerouted.add(index)
                    for edge in zip(path,path[1:]):
                        loads[edge]+=amount
        overloaded=[edge for edge,load in loads.items() if load>capacity[edge]+1e-9]
        routed=sum(flows[i][2] for i,path in paths.items() if path is not None)
        history.append({"round":round_number,"active_edges":graph.number_of_edges(),
            "assigned_flow_fraction":routed/total,"new_overload_failures":len(overloaded),
            "max_utilization":max((load/capacity[e] for e,load in loads.items()),default=0.)})
        if not overloaded:
            break
        # Synchronous trips: all overloads see the same round's allocation.
        secondary.update(overloaded)
        graph.remove_edges_from(overloaded)
    else:
        raise RuntimeError("Cascade did not reach a stable state")
    served=sum(flows[i][2] for i,path in paths.items() if path is not None)
    inaccessible=sum(amount for origin,target,amount in flows if origin not in graph or target not in graph)
    rejected=total-served-inaccessible
    travel=sum(flows[i][2]*sum(baseline[u][v]["distance"] for u,v in zip(path,path[1:]))
               for i,path in paths.items() if path is not None)
    delay=sum(flows[i][2]*sum(baseline[u][v]["delay"] for u,v in zip(path,path[1:]))
              for i,path in paths.items() if path is not None)
    # Stable capacity feasibility, mass bookkeeping, original denominators.
    assert max((loads[e]-capacity[e] for e in loads),default=0.)<=1e-8
    assert abs(sum(loads.values())-sum(flows[i][2]*(len(path)-1) for i,path in paths.items() if path is not None))<1e-6
    return {"served_flow_fraction":served/total,"inaccessible_endpoint_fraction":inaccessible/total,
        "unadmitted_flow_fraction":max(0.,rejected/total),"secondary_route_failures":len(secondary),
        "cascade_waves":sum(row["new_overload_failures"]>0 for row in history),
        "initial_active_edges":initial_edges,"final_active_edges":graph.number_of_edges(),
        "largest_component_fraction":max((len(c) for c in nx.weakly_connected_components(graph)),default=0)/len(baseline),
        "rerouted_od_count":len(rerouted),"weighted_distance_per_served_unit":travel/served if served else None,
        "weighted_delay_per_served_unit":delay/served if served else None,
        "history":history}
