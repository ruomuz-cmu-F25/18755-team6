"""Complete controlled Shanghai-Hamburg corridor study; no new model training.

Physical locations/corridor motivation are sourced; every numerical quote,
transit time and capacity is an explicit scenario assumption in the config.
Existing CapacityReservationDomain and frozen weights remain unchanged.
"""
import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sys
import time
import networkx as nx
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from transnet.capacity_student import CapacityMLP
from transnet.unified_capacity_domain import CapacityScenario,CapacityReservationDomain,REJECT
from transnet.unified_capacity_study import choose,fingerprint

BASELINES=['fixed_suez','cape_only','hybrid_only','two_hop_rule','global_cost_delay','deadline_reference']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)


def contexts(c):
    for i,(disruption,price,remaining,deadline,seed) in enumerate(itertools.product(c['disruptions'],c['sea_price_multipliers'],c['remaining_capacity_fractions'],c['delivery_deadlines_days'],c['scenario_seeds'])):
        yield dict(case_id=i,disruption=disruption,sea_price_multiplier=price,remaining_fraction=remaining,deadline_days=deadline,scenario_seed=seed)


def build(c,k):
    graph=nx.DiGraph();cost={};delay={};capacity={};background={};usd={};days={};mode={}
    rng=np.random.default_rng(k['scenario_seed'])
    for u,v,kind,quote,base_days,cap in c['legs']:
        edge=(u,v);graph.add_edge(u,v)
        # Shared seeded perturbations across prices, pressures and deadlines.
        factor=float(rng.uniform(1-c['scenario_variation'],1+c['scenario_variation']))
        extra=float(rng.uniform(0,c['scenario_variation'])*base_days)
        usd[edge]=quote*factor*(k['sea_price_multiplier'] if kind=='sea' else 1.)
        days[edge]=base_days+extra;mode[edge]=kind
        capacity[edge]=cap;background[edge]=cap-int(np.floor(cap*k['remaining_fraction']))
        cost[edge]=usd[edge]/c['cost_scale_usd']
        # Preserve normalized_delay as extra delay, not total travel time.
        delay[edge]=extra*c['delay_value_usd_per_day']/c['cost_scale_usd']
    available=set(graph.edges())
    if k['disruption'] in ('suez_closed','suez_and_rail_closed'):
        available.discard(('Singapore_port','Suez_gateway'))
    if k['disruption'] in ('rail_closed','suez_and_rail_closed'):
        available.discard(('Karachi_rail','Istanbul_rail_via_Iran'))
    requests=(('Shanghai_port','Hamburg_port'),)*c['requests_per_case']
    return graph,CapacityScenario(capacity,background,cost,delay,frozenset(available),requests),usd,days,mode


def route_edges(path):return list(zip(path,path[1:]))


def evaluate(c,k,graph,case,usd,days,mode,method,model=None):
    env=CapacityReservationDomain(graph,case,radius=2,max_hops=64)
    before=fingerprint(model) if model is not None else None
    traces=[]
    for index,(origin,destination) in enumerate(case.requests):
        env.begin_request(origin,destination);planned=None;path=[origin]
        if method in ('fixed_suez','cape_only','hybrid_only'):
            planned=c['routes'][{'fixed_suez':'suez','cape_only':'cape','hybrid_only':'hybrid'}[method]]
        if method=='deadline_reference':
            candidates=[]
            for name,p in c['routes'].items():
                edges=route_edges(p)
                if all(env._feasible(e) for e in edges) and sum(days[e] for e in edges)<=k['deadline_days']:
                    candidates.append((sum(case.cost[e]+case.delay[e] for e in edges),name,p))
            planned=min(candidates)[2] if candidates else None
        while not env.done:
            if method in ('fixed_suez','cape_only','hybrid_only','deadline_reference'):
                if planned is None or env.current not in planned:action=REJECT
                else:
                    position=planned.index(env.current)
                    edge=(env.current,planned[position+1]) if position+1<len(planned) else None
                    action=env.ids.get(edge,REJECT)
                    if action not in env.available_actions():action=REJECT
            elif method=='two_hop_rule':action=choose(env,'two_hop_multi_factor')
            elif method=='global_cost_delay':action=choose(env,'global_teacher')
            elif model is not None:action=choose(env,'student',model)
            else:raise ValueError(method)
            if action!=REJECT and action in env.by_id:path.append(env.by_id[action][1])
            env.step(action)
        delivered=env.current==destination
        edges=route_edges(path) if delivered else []
        price=sum(usd[e] for e in edges) if delivered else 0.
        duration=sum(days[e] for e in edges) if delivered else 0.
        route=next((name for name,p in c['routes'].items() if p==path),'none') if delivered else 'rejected'
        traces.append(dict(request=index,served=int(delivered),on_time=int(delivered and duration<=k['deadline_days']),cost_usd=price,transit_days=duration,route=route))
    env.assert_capacity_invariant()
    if model is not None and fingerprint(model)!=before:raise AssertionError('Frozen weights changed')
    n=len(traces);served=sum(x['served'] for x in traces)
    result={**k,'method':method,'served':served,'requests':n,'service_rate':served/n,'on_time_rate':sum(x['on_time'] for x in traces)/n,
        'total_cost_usd':sum(x['cost_usd'] for x in traces),'mean_cost_served_usd':sum(x['cost_usd'] for x in traces)/served if served else None,
        'mean_days_served':sum(x['transit_days'] for x in traces)/served if served else None,
        'cape_shipments':sum(x['route']=='cape' for x in traces),'hybrid_shipments':sum(x['route']=='hybrid' for x in traces),
        'suez_shipments':sum(x['route']=='suez' for x in traces),'consumed_capacity_units':env.metrics()['consumed_capacity_units']}
    return result,traces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/freight_corridor_v1.json')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/freight_corridor_v1')
    args=parser.parse_args();c=json.loads(args.config.read_text(encoding='utf-8'));out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);(out/'evaluation').mkdir(exist_ok=True)
    models={};weights={}
    for source,seed in itertools.product(c['model_sources'],c['training_seeds']):
        folder=ROOT/'outputs/unified_capacity_v1/models'/f"{source}_{c['method']}_{seed}"
        payload=pickle.loads((folder/'best.pkl').read_bytes());done=json.loads((folder/'TRAINING_COMPLETE.json').read_text())
        model=payload['model'];assert done['requests']==2560
        assert fingerprint(model)==done['selected_weight_fingerprint']
        assert payload['contract']['protocol_sha256']==sha(ROOT/'outputs/unified_capacity_v1/protocol.json')
        name=f'frozen_{source}_{seed}';models[name]=model
        weights[str((folder/'best.pkl').relative_to(ROOT))]=sha(folder/'best.pkl')
    source_files=[Path(__file__),args.config,ROOT/'src/transnet/unified_capacity_domain.py',ROOT/'src/transnet/capacity_student.py',ROOT/'src/transnet/unified_capacity_study.py']
    protocol=dict(config=c,code_sha256={str(p.resolve().relative_to(ROOT)):sha(p) for p in source_files},frozen_weight_sha256=weights,
        objective='Existing reward: successful normalized quote plus extra-delay cost, reject rollback. Total journey time/deadline is separately audited. Deadline reference uses global route feasibility; local models do not receive deadline as a new input.',
        no_training=True,scope='Scenario study with assumed prices/durations/capacities, conditional rail availability; not observed operational or monetary-saving evidence.')
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Protocol changed; use fresh output')
    save(out/'protocol.json',protocol);started=time.time();rows=[];paired=[];expected_methods=BASELINES+list(models)
    for k in contexts(c):
        target=out/'evaluation'/f"case_{k['case_id']:04d}.json"
        if target.exists():batch=json.loads(target.read_text())
        else:
            graph,case,usd,days,mode=build(c,k);batch=[]
            for name in expected_methods:
                values,traces=evaluate(c,k,graph,case,usd,days,mode,name,models.get(name));batch.append(dict(row=values,traces=traces))
            save(target,batch)
        if {b['row']['method'] for b in batch}!=set(expected_methods) or len(batch)!=len(expected_methods):raise ValueError('Incomplete case')
        rows.extend(b['row'] for b in batch)
        cape=next(b for b in batch if b['row']['method']=='cape_only')['traces']
        for b in batch:
            matches=[(a,t) for a,t in zip(cape,b['traces']) if a['served'] and t['served']]
            paired.append({**k,'method':b['row']['method'],'both_served':len(matches),'cost_delta_vs_cape_usd':sum(t['cost_usd']-a['cost_usd'] for a,t in matches)/len(matches) if matches else None,
                'service_delta_vs_cape_pp':100*(b['row']['service_rate']-sum(t['served'] for t in cape)/len(cape))})
        if (k['case_id']+1)%30==0:print('CORRIDOR',k['case_id']+1,'cases',round(time.time()-started,1),'seconds',flush=True)
    raw=pd.DataFrame(rows);expected_cases=len(list(contexts(c)));assert len(raw)==expected_cases*len(expected_methods)
    assert not raw.duplicated(['case_id','method']).any();assert raw.requests.eq(c['requests_per_case']).all();assert raw.on_time_rate.le(raw.service_rate).all()
    raw.to_csv(out/'policy_results.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_cape_comparison.csv',index=False)
    summary=raw.groupby(['disruption','sea_price_multiplier','remaining_fraction','deadline_days','method'],as_index=False).mean(numeric_only=True)
    summary.to_csv(out/'summary.csv',index=False)
    nominal=[]
    for multiplier in c['sea_price_multipliers']:
        for name,p in c['routes'].items():
            lookup={(u,v):(mode,price,days) for u,v,mode,price,days,cap in c['legs']};edges=route_edges(p)
            nominal.append(dict(sea_price_multiplier=multiplier,route=name,assumed_cost_usd=sum(lookup[e][1]*(multiplier if lookup[e][0]=='sea' else 1.) for e in edges),assumed_days=sum(lookup[e][2] for e in edges)))
    pd.DataFrame(nominal).to_csv(out/'assumed_route_totals.csv',index=False)
    save(out/'COMPLETE.json',dict(cases=expected_cases,policies=len(expected_methods),policy_units=len(raw),shipment_evaluations=len(raw)*c['requests_per_case'],elapsed_seconds=time.time()-started,no_training=True,
        sha256={p.name:sha(p) for p in [out/'protocol.json',out/'policy_results.csv',out/'summary.csv',out/'paired_cape_comparison.csv',out/'assumed_route_totals.csv']}))
    print('COMPLETE',len(raw),'policy units;',len(raw)*c['requests_per_case'],'shipment evaluations;',round(time.time()-started,1),'seconds',flush=True)

if __name__=='__main__':main()
