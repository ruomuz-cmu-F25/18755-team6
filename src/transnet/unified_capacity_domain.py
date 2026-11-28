"""Shared multi-request capacity-reservation task on separate real topologies.

All units are normalized flow units, not passengers/TEU. The caller supplies
explicitly declared simulated capacity, background occupancy, delay and cost.
A request reserves edges locally; success commits them, rejection rolls them
back. Earlier completed requests retain capacity consumption for the batch.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
import math
import networkx as nx
import numpy as np
from .decision_contract import ActionKind, CORE_FEATURES
from .domains import LocalEdge, LocalObservation

SCHEMA = "transnet-unified-capacity-reservation-v2"
REJECT = "__reject__"


@dataclass(frozen=True)
class CapacityObservation(LocalObservation):
    # IDs associate visible edges; only numeric summaries enter the model.
    successors: dict[str,tuple[LocalEdge,...]] = field(default_factory=dict,compare=False,repr=False)

    @cached_property
    def action_feature_matrix(self):
        first=self.local_feature_matrix
        first_context=np.concatenate((first.mean(0),first.max(0)))
        rows=[]
        for i,edge in enumerate(self.local_edges):
            continuation=self._matrix(self.successors.get(edge.edge_id,()))
            if not len(continuation):continuation=np.zeros((1,6))
            context=np.concatenate((continuation.mean(0),continuation.max(0)))
            rows.append(np.concatenate((first[i],first_context,context)))
        result=np.asarray(rows,dtype=float).reshape(-1,30)
        result.setflags(write=False)
        return result

    def with_feature_mask(self,feature_indices):
        masked=super().with_feature_mask(feature_indices)
        lookup={edge.edge_id:edge for edge in masked.second_hop_edges}
        successors={key:tuple(lookup[e.edge_id] for e in values) for key,values in self.successors.items()}
        return CapacityObservation(masked.current_node,masked.destination_node,masked.local_edges,
            masked.observation_radius,masked.masked_feature_indices,masked.second_hop_edges,successors)


@dataclass(frozen=True)
class CapacityScenario:
    capacity: dict[tuple[str,str], int]
    background: dict[tuple[str,str], int]
    cost: dict[tuple[str,str], float]
    delay: dict[tuple[str,str], float]
    available_edges: frozenset[tuple[str,str]]
    requests: tuple[tuple[str,str], ...]
    # Sharing a resource across reciprocal freight arcs is explicit.
    shared_reciprocal_capacity: bool = False


class CapacityReservationDomain:
    """NEXT_HOP/REJECT with six identity-free values at one or two hops."""
    def __init__(self, graph, scenario, *, radius=2, mask=(), max_hops=64, progress_prior="nominal"):
        if radius not in (1,2) or max_hops<1:
            raise ValueError("Invalid observation radius or hop limit")
        if any(i<0 or i>=len(CORE_FEATURES) for i in mask):
            raise ValueError("Invalid feature mask")
        if progress_prior not in ("nominal","local"):raise ValueError("Unknown progress prior")
        self.progress_prior=progress_prior
        self.graph=graph
        self.scenario=scenario
        self.radius,self.mask,self.max_hops=radius,tuple(mask),max_hops
        self.edges=sorted(graph.edges())
        self.ids={edge:str(i) for i,edge in enumerate(self.edges)}
        self.by_id={value:key for key,value in self.ids.items()}
        expected=set(self.edges)
        for table in (scenario.capacity,scenario.background,scenario.cost,scenario.delay):
            if set(table)!=expected:
                raise ValueError("Scenario fields must cover every nominal graph edge")
        if not scenario.available_edges.issubset(expected):
            raise ValueError("Available edges must belong to nominal graph")
        for edge in self.edges:
            cap,load=scenario.capacity[edge],scenario.background[edge]
            if isinstance(cap,bool) or int(cap)!=cap or cap<1 or int(load)!=load or not 0<=load<=cap:
                raise ValueError("Capacity and background must be valid integer flow counts")
            if any(not math.isfinite(x) or x<0 for x in (scenario.cost[edge],scenario.delay[edge])):
                raise ValueError("Costs and delays must be finite and nonnegative")
            if scenario.shared_reciprocal_capacity:
                reverse=edge[::-1]
                if reverse not in expected or any(table[edge]!=table[reverse] for table in (scenario.capacity,scenario.background)):
                    raise ValueError("Shared reciprocal resources need matching capacities and occupancy")
        self._nominal_distances={}
        self.reset_batch()

    def resource(self,edge):
        return tuple(sorted(edge)) if self.scenario.shared_reciprocal_capacity else edge

    def reset_batch(self):
        self.remaining={self.resource(e):int(self.scenario.capacity[e]-self.scenario.background[e]) for e in self.edges}
        self.held=[]; self.current=None; self.done=True
        self.served=self.rejected=self.capacity_blocked=self.decisions=0
        self.total_cost=self.total_delay=0.
        self.initial_remaining=self.remaining.copy()

    def begin_request(self,origin,destination):
        if not self.done:
            raise RuntimeError("Finish or reject the active request first")
        if origin==destination or origin not in self.graph or destination not in self.graph:
            raise ValueError("Requests need distinct nominal endpoints")
        self.origin,self.destination=origin,destination
        self.current=origin; self.visited={origin}; self.held=[]
        self._cached_observation=None; self._teacher_plan=None; self._request_feature_cache={};self._local_progress={}
        self.request_cost=self.request_delay=0.; self.done=False
        if destination not in self._nominal_distances:
            self._nominal_distances[destination]=dict(nx.single_source_shortest_path_length(self.graph.reverse(copy=False),destination))
        return self.current_observation()

    def reset(self,seed=None):
        # Reset this request's tentative reservation only, never the batch.
        if self.current is None:
            raise RuntimeError("Call begin_request first")
        if not self.done:
            self._rollback()
        return self.begin_request(self.origin,self.destination)

    def _feasible(self,edge):
        return edge in self.scenario.available_edges and self.remaining[self.resource(edge)]>=1 and edge[1] not in self.visited

    def available_actions(self):
        if self.done:return ()
        return tuple(self.ids[(self.current,v)] for v in sorted(self.graph.successors(self.current)) if self._feasible((self.current,v)))+(REJECT,)

    def _edge_features(self,edge):
        u,v=edge; cap=self.scenario.capacity[edge]
        remaining=self.remaining[self.resource(edge)]
        cache_key=(edge,remaining)
        if cache_key in self._request_feature_cache:return self._request_feature_cache[cache_key]
        fraction=remaining/cap
        distances=self._nominal_distances[self.destination] if self.progress_prior=="nominal" else self._local_progress
        before,after=distances.get(u),distances.get(v)
        progress=0. if before is None or after is None else (before-after)/max(1,before)
        values=[fraction,1-fraction,self.scenario.delay[edge],self.scenario.cost[edge],
            edge in self.scenario.available_edges,max(-1.,min(1.,progress))]
        for index in self.mask:values[index]=0.
        result=LocalEdge(self.ids[edge],v,*values)
        self._request_feature_cache[cache_key]=result
        return result

    def current_observation(self):
        if self.done:return None
        if self._cached_observation is not None:return self._cached_observation
        first_keys=[(self.current,v) for v in sorted(self.graph.successors(self.current)) if self._feasible((self.current,v))]
        second_keys=[]
        if self.radius==2:
            for _,candidate in first_keys:
                second_keys.extend((candidate,w) for w in sorted(self.graph.successors(candidate))
                    if self._feasible((candidate,w)) and w!=candidate)
        if self.progress_prior=="local":
            # A destination visible inside the ego graph remains identifiable.
            # No remote edge/failure information enters this local BFS.
            visible=nx.DiGraph();visible.add_edges_from(first_keys+second_keys)
            self._local_progress=(dict(nx.single_source_shortest_path_length(visible.reverse(copy=False),self.destination))
                if self.destination in visible else {})
            self._request_feature_cache.clear()
        first=tuple(self._edge_features(edge) for edge in first_keys)
        second=tuple(self._edge_features(edge) for edge in second_keys)
        reject=LocalEdge(REJECT,self.current,0.,0.,0.,0.,False,0.,ActionKind.REJECT)
        grouped={node:[] for _,node in first_keys}
        for key,edge in zip(second_keys,second):grouped[key[0]].append(edge)
        successors={self.ids[(self.current,node)]:tuple(values) for node,values in grouped.items()}
        successors[REJECT]=()
        obs=CapacityObservation(self.current,self.destination,first+(reject,),self.radius,self.mask,tuple(second),successors)
        self._cached_observation=obs
        return self._cached_observation

    def _rollback(self):
        for resource in self.held:self.remaining[resource]+=1
        self.held=[]; self.done=True

    def step(self,action):
        if self.done:raise RuntimeError("No active request")
        self.decisions+=1
        self._cached_observation=None
        if action==REJECT or action not in self.available_actions():
            self._rollback(); self.rejected+=1
            return None,-1.,True,{"served":0.,"rejected":1.,"cost":0.,"delay":0.}
        edge=self.by_id[action]
        if self._teacher_plan and self._teacher_plan[:2]==[self.current,edge[1]]:
            self._teacher_plan=self._teacher_plan[1:]
        else:self._teacher_plan=None
        resource=self.resource(edge)
        self.remaining[resource]-=1; self.held.append(resource)
        self.current=edge[1]; self.visited.add(self.current)
        cost,delay=self.scenario.cost[edge],self.scenario.delay[edge]
        self.request_cost+=cost; self.request_delay+=delay
        if self.current==self.destination:
            self.done=True; self.held=[]; self.served+=1
            self.total_cost+=self.request_cost; self.total_delay+=self.request_delay
            self.assert_capacity_invariant()
            return None,1.-.02*(self.request_cost+self.request_delay),True,{"served":1.,"rejected":0.,"cost":self.request_cost,"delay":self.request_delay}
        if len(self.visited)-1>=self.max_hops:
            self._rollback(); self.rejected+=1
            return None,-1.,True,{"served":0.,"rejected":1.,"cost":0.,"delay":0.}
        return self.current_observation(),0.,False,{"served":0.,"rejected":0.,"cost":0.,"delay":0.,
            "reserved_cost":self.request_cost,"reserved_delay":self.request_delay}

    def teacher_next_action(self):
        if self.done:return None
        if self._teacher_plan and self._teacher_plan[0]==self.current and len(self._teacher_plan)>1:
            return self.ids[(self._teacher_plan[0],self._teacher_plan[1])]
        # Full current residual graph, one request at a time. This is a
        # sequential shortest-cost reference, not a global batch optimum.
        allowed=nx.DiGraph()
        allowed.add_nodes_from([self.current,self.destination])
        for edge in self.edges:
            if self._feasible(edge) and edge[0] not in self.visited-{self.current}:
                allowed.add_edge(*edge,weight=self.scenario.cost[edge]+self.scenario.delay[edge])
        try:
            path=nx.shortest_path(allowed,self.current,self.destination,weight="weight")
            if len(path)-1>self.max_hops-(len(self.visited)-1):return REJECT
            self._teacher_plan=path
            return self.ids[(path[0],path[1])]
        except nx.NetworkXNoPath:return REJECT

    def assert_capacity_invariant(self):
        if any(value<0 or value>self.initial_remaining[key] for key,value in self.remaining.items()):
            raise AssertionError("Capacity conservation violated")

    def metrics(self):
        if not self.done:raise RuntimeError("Metrics require completed requests")
        total=self.served+self.rejected
        return dict(served_fraction=self.served/max(1,total),served=self.served,rejected=self.rejected,
            total_cost=self.total_cost,total_delay=self.total_delay,
            mean_cost_when_served=self.total_cost/self.served if self.served else None,
            decisions=self.decisions,consumed_capacity_units=sum(self.initial_remaining.values())-sum(self.remaining.values()))
