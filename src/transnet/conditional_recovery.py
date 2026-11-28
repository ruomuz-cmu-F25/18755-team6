"""Isolated action-conditioned recovery policy; existing runs are unchanged.

Both pooled and linked variants see identical local edges. Parent IDs only
associate observations; no airport/flight identifier is a numerical feature.
"""
from dataclasses import dataclass,replace
import hashlib
import json
from pathlib import Path
import numpy as np
from .airline_domain import REJECT_ACTION
from .operational_resilience import SequentialFlightReroutingEnv,solve_global_teacher

SCHEMA="conditional-recovery-v1"
INPUT_FEATURES=("remaining_capacity","unavailable_fraction","delay","relative_cost","available","is_destination","request_load_fraction","remaining_legs_fraction","remaining_requests_fraction")
METHODS=("pooled_batch","linked_batch","linked_local")


def spare_capacity(flights, fraction):
    """Declared synthetic booking headroom, not measured background occupancy."""
    if not 0<fraction<=1:raise ValueError("Spare capacity fraction must lie in (0,1]")
    return [replace(f,seats=int(np.floor(f.seats*fraction)),
        nominal_seats=f.nominal_seats if f.nominal_seats is not None else f.seats) for f in flights]


@dataclass
class ActionBatch:
    actions: tuple
    values: np.ndarray


def _flight_features(environment,flight,destination,reference,legs):
    remaining=environment.remaining_seats[flight.flight_id]
    nominal=flight.nominal_seats if flight.nominal_seats is not None else flight.seats
    return [remaining/max(nominal,1),1-remaining/max(nominal,1),min(flight.delay_minutes/360,1),
        (flight.scheduled_arrival-reference)/max(environment.current.service_value,1.),float(True),float(flight.destination==destination),
        min(1.,environment.current.passengers/max(remaining,1)),max(legs,0)/environment.max_legs,
        (len(environment.requests)-environment.request_position)/max(len(environment.requests),1)]


def summarize_actions(first,children,linked):
    """Same information, differing only in retention of parent-child relations."""
    common=np.concatenate((first.mean(0),first.max(0)))
    nonempty=[x for x in children if len(x)]
    pooled=np.vstack(nonempty) if nonempty else np.zeros((1,first.shape[1]))
    rows=[]
    # Pooled context is identical for every action; reduce it once.
    pooled_mean=pooled.mean(0) if not linked else None
    pooled_max=pooled.max(0) if not linked else None
    for values,child in zip(first,children):
        if linked:
            context=child if len(child) else np.zeros((1,first.shape[1]))
            context_mean,context_max=context.mean(0),context.max(0)
        else:
            context_mean,context_max=pooled_mean,pooled_max
        rows.append(np.concatenate((values,common,context_mean,context_max)))
    return np.asarray(rows)


def observe(adapter,linked):
    environment=adapter.environment
    request=environment.current
    if request is None:return None
    legs=environment.max_legs-len(environment.held_flights)
    flights=environment.available_actions()
    actions=tuple(f.flight_id for f in flights)+(REJECT_ACTION,)
    first=[_flight_features(environment,f,request.destination,environment.time,legs) for f in flights]
    first.append([0.,0.,0.,0.,1.,-1.,0.,legs/environment.max_legs,
        (len(environment.requests)-environment.request_position)/max(len(environment.requests),1)])
    children=[]
    for flight in flights:
        values=[]
        if legs>=2:
            for child in adapter.outgoing.get(flight.destination,()):
                if (not child.cancelled and child.scheduled_departure>=flight.scheduled_arrival+environment.minimum_connection
                    and environment.remaining_seats[child.flight_id]>=request.passengers):
                    values.append(_flight_features(environment,child,request.destination,flight.scheduled_arrival,legs-1))
        children.append(np.asarray(values,dtype=float).reshape(-1,len(INPUT_FEATURES)))
    children.append(np.empty((0,len(INPUT_FEATURES))))
    return ActionBatch(actions,summarize_actions(np.asarray(first),children,linked))


class ConditionalQPolicy:
    def __init__(self,seed=42,alpha=.001):
        self.rng=np.random.default_rng(seed)
        self.alpha=alpha
        self.discount=.95
        # 45*41+41=1886 parameters; old pooled MLP has 1891.
        self.hidden=self.rng.normal(0,.1,(45,41))
        self.output=self.rng.normal(0,.1,41)

    def scores(self,data):
        return np.maximum(0.,data.values@self.hidden)@self.output

    def choose(self,data,epsilon=0.):
        if epsilon and self.rng.random()<epsilon:return int(self.rng.integers(len(data.actions)))
        return int(np.argmax(self.scores(data)))

    def _learn(self,features,target,weight=1.):
        pre=features@self.hidden
        active=np.maximum(pre,0.)
        error=np.clip(target-float(active@self.output),-10.,10.)
        previous=self.output.copy()
        self.output+=self.alpha*weight*error*active
        self.hidden+=self.alpha*weight*error*np.outer(features,previous*(pre>0))

    def imitate(self,data,index):
        scores=self.scores(data)
        alternative=np.max(np.delete(scores,index)) if len(scores)>1 else 0.
        self._learn(data.values[index],max(float(scores[index]),1.+float(alternative)),.2)

    def update(self,data,index,reward,next_data,done):
        future=0. if done or next_data is None else float(self.scores(next_data).max())
        self._learn(data.values[index],reward+self.discount*future)
        if not np.isfinite(self.hidden).all() or not np.isfinite(self.output).all():
            raise RuntimeError("Nonfinite conditional-policy weights")

    def save(self,path,method,seed):
        path=Path(path);temporary=path.with_name(path.stem+".tmp.npz")
        np.savez(temporary,schema=SCHEMA,method=method,seed=seed,hidden=self.hidden,output=self.output,
                 rng_state=json.dumps(self.rng.bit_generator.state),features=INPUT_FEATURES)
        temporary.replace(path)

    @classmethod
    def load(cls,path,method,seed):
        model=cls(seed)
        with np.load(path,allow_pickle=False) as data:
            if str(data["schema"])!=SCHEMA or str(data["method"])!=method or int(data["seed"])!=seed or tuple(data["features"])!=INPUT_FEATURES:
                raise ValueError("Conditional checkpoint schema/method mismatch")
            if data["hidden"].shape!=(45,41):raise ValueError("Conditional input contract mismatch")
            model.hidden=data["hidden"].copy();model.output=data["output"].copy()
            model.rng.bit_generator.state=json.loads(str(data["rng_state"]))
        return model


def rollout(flights,demand,method,model,training=False,epsilon=0.):
    from .airline_domain import AirlineDomainAdapter
    if method not in METHODS:raise ValueError(method)
    if not demand:raise ValueError("Empty conditional demand batch")
    environment=SequentialFlightReroutingEnv(flights,demand)
    adapter=AirlineDomainAdapter(environment,2,include_reject=True)
    # Avoid constructing the old flattened observation: this module directly
    # retains each first action's own downstream observations.
    environment.reset();adapter.outgoing=environment.outgoing
    linked=method!="pooled_batch"
    data=observe(adapter,linked)
    utility=served=requested=0.
    teacher_queries=0;position=None;planned=None
    max_steps=len(demand)*(len({u for f in flights for u in [f.origin,f.destination]})+1)
    for _ in range(max_steps):
        if data is None:break
        request=environment.current
        if training and position!=environment.request_position:
            position=environment.request_position
            if method.endswith("batch"):
                residual=[replace(f,seats=environment.remaining_seats[f.flight_id]) for f in environment.flights.values()]
                future=environment.requests[position:]
                teacher=solve_global_teacher(residual,future,max_legs=environment.max_legs)
                if not teacher.is_optimal:raise RuntimeError("Conditional guidance requires an optimal teacher")
                planned=teacher.assignments[request.request_id]
                planned=planned.flight_ids if planned is not None else ()
                teacher_queries+=1
        if training:
            label=None
            if method=="linked_local":
                action=adapter.teacher_next_action()
                label=action if action is not None else REJECT_ACTION
                teacher_queries+=1
            else:
                prefix=tuple(environment.held_flights)
                if not planned and not prefix:label=REJECT_ACTION
                elif prefix==planned[:len(prefix)] and len(prefix)<len(planned):
                    suffix=planned[len(prefix):]
                    if all(environment.remaining_seats[f]>=request.passengers for f in suffix):label=suffix[0]
            if label in data.actions:model.imitate(data,data.actions.index(label))
        choice=model.choose(data,epsilon if training else 0.)
        action=data.actions[choice]
        old_request=request
        reward,request_done,done=environment.step(None if action==REJECT_ACTION else action)
        served+=old_request.passengers*float(environment.last_request_served)
        requested+=old_request.passengers*float(request_done)
        utility+=reward
        next_data=observe(adapter,linked)
        if training:model.update(data,choice,reward/max(old_request.service_value,1.),next_data,done)
        data=next_data
    else:
        if data is not None:raise RuntimeError("Incomplete conditional episode")
    if requested!=sum(x.passengers for x in demand):raise RuntimeError("Conditional demand mismatch")
    return dict(service_rate=served/requested,utility=utility,requested_passengers=requested,
                served_passengers=served,teacher_queries=teacher_queries)
