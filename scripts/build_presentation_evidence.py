"""Evidence for the presentation draft. Never promote validation to final test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/conditional_recovery_memoryfix_v2/study'
OUT=ROOT/'deliverables/presentation_draft'


def read_csv(path):
    """Read a CSV file into a list of dicts."""
    with Path(path).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))


def extract(root=ROOT,run=RUN):
    """Collect the transfer and cascade numbers quoted in the draft presentation."""
    root=Path(root);run=Path(run)
    tpath=root/'outputs/final_study_v2/transfer/summary.csv'
    cpath=root/'outputs/final_study_v2/cascade/summary.csv'
    for stage in ['transfer','cascade']:
        if not (root/'outputs/final_study_v2'/stage/'COMPLETED.json').exists():
            raise ValueError('Completed evidence missing: '+stage)
    transfer=read_csv(tpath);cascade=read_csv(cpath)
    spath=root/'outputs/final_study_v2/transfer/structural_results.csv'
    structural=read_csv(spath)
    structural_curves={}
    for attack in ['random','targeted']:
        series=[]
        for metric,label in [('largest_weak_component_fraction','Largest weak component'),('reachable_od_fraction','Reachable OD pairs')]:
            values=[]
            for fraction in [0.,.05,.1,.2,.3]:
                subset=[r for r in structural if r['network']=='airline' and r['scope']=='node' and r['attack']==attack and float(r['fraction'])==fraction]
                if not subset:raise ValueError('Missing structural attack condition')
                values.append(100*statistics.mean(float(r[metric]) for r in subset))
            series.append(dict(name=label,values=values))
        structural_curves[attack]=series
    def rate(network,method,mode,fraction=.1):
        rows=[x for x in transfer if x['network']==network and x['method']==method and x['mode']==mode and float(x['fraction'])==fraction]
        if len(rows)!=1:raise ValueError('Ambiguous transfer evidence')
        return 100*float(rows[0]['service_rate'])
    methods=[('static_route','baseline','Fixed route'),('gnn_guided','zero_shot','Frozen GNN'),
             ('mlp_guided','zero_shot','Frozen MLP'),('two_hop_greedy','baseline','Two-hop greedy'),('teacher','baseline','Global teacher')]
    transfer_chart=[dict(name=label,values=[rate(net,method,mode) for net in ['airline','rail']]) for method,mode,label in methods]
    curves={net:[dict(name=label,values=[rate(net,method,mode,f) for f in [0.,.05,.1,.2,.3]]) for method,mode,label in methods] for net in ['airline','rail']}
    ablation=dict(categories=['Two-hop GNN','One-hop GNN','GNN without prior','Two-hop MLP'],values=[
        rate('rail','gnn_guided','zero_shot'),rate('rail','gnn_1hop','zero_shot'),rate('rail','gnn_no_prior','zero_shot'),rate('rail','mlp_guided','zero_shot')])
    adaptation=[]
    for method,label in [('gnn_guided','GNN'),('mlp_guided','MLP')]:
        adaptation.append([label]+[f'{rate("rail",method,mode):.2f}%' for mode in ['zero_shot','fine_tuned','target_only_short']])
    policies=[('static','Fixed paths'),('shortest','Shortest paths'),('capacity_only','Capacity admission'),('multi_factor','Multiple factors')]
    cs=[];cascade_details=[]
    for policy,label in policies:
        values=[]
        for attack in ['random','targeted']:
            rows=[r for r in cascade if r['scope']=='compound' and r['attack']==attack and float(r['fraction'])==.1 and float(r['tolerance'])==.2 and r['policy']==policy]
            if len(rows)!=1:raise ValueError('Ambiguous cascade evidence')
            row=rows[0];values.append(100*float(row['served_flow_fraction']))
            cascade_details.append(dict(policy=policy,attack=attack,served_percent=values[-1],
                secondary_failures=float(row['secondary_route_failures']),waves=float(row['cascade_waves'])))
        cs.append(dict(name=label,values=values))
    labels={'pooled_batch':'Pooled + joint teacher','linked_batch':'Linked + joint teacher','linked_local':'Linked + local teacher',
            'two_hop_greedy':'Two-hop greedy','greedy':'One-hop greedy','static_route':'Fixed original route','teacher':'Global teacher'}
    order=['pooled_batch','linked_batch','linked_local','two_hop_greedy','greedy','static_route','teacher']
    table=[[labels[m],'Pending','Pending','Pending','Pending'] for m in order]
    final=False;selected=None;assessment=None
    sources=[tpath,cpath,spath,root/'configs/conditional_recovery_v1.json',root/'data/processed/2025_q2/operational_date_split.json']
    if (run/'TEST_COMPLETE.json').exists():
        from check_recovery_delivery import check
        gates={m:check(run,m) for m in ['pooled_batch','linked_batch','linked_local']}
        if not all(g['empirical_comparison_complete'] for g in gates.values()):raise ValueError('Incomplete frozen final comparison')
        raw=read_csv(run/'test_by_seed.csv')
        frozen=json.loads((run/'FROZEN_SELECTION.json').read_text());selected=frozen['selected_method']
        table=[]
        for method in order:
            group=[r for r in raw if r['method']==method]
            seeds=sorted({r['training_seed'] for r in group})
            means={key:[statistics.mean(float(r[key]) for r in group if r['training_seed']==seed) for seed in seeds]
                   for key in ['utility','service_rate','utility_gain','service_gain']}
            mean=lambda key:statistics.mean(means[key])
            sd=statistics.stdev(means['utility']) if len(seeds)>1 else None
            utility=f'{mean("utility"):.0f}'+(f' +/- {sd:.0f}' if sd is not None else '')
            table.append([labels[method],utility,f'{100*mean("service_rate"):.2f}%',f'{mean("utility_gain"):+.0f}',f'{100*mean("service_gain"):+.2f} pp'])
        sources += [run/'TEST_COMPLETE.json',run/'FROZEN_SELECTION.json',run/'test_by_seed.csv']
        final=True;assessment=gates[selected]
    hashes={(str(p.relative_to(root)) if p.is_relative_to(root) else str(p)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return dict(structural_node_curves=structural_curves,transfer_chart=transfer_chart,transfer_curves=curves,ablation=ablation,adaptation=adaptation,
        cascade_chart=cs,cascade_details=cascade_details,recovery_table=table,recovery_final=final,
        selected_method=selected,recovery_assessment=assessment,source_sha256=hashes,
        counts=dict(transfer_models=60,transfer_contexts=104,cascade_contexts=126,cascade_runs=504),
        assumptions=dict(nominal_prior=True,rail_capacity_observed=False,seat_fractions=[1.,.5,.2,.1],
                         training_seeds=[42,43,44],training_dates=54,validation_dates_used=3,test_dates_used=6))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN);parser.add_argument('--output',type=Path,default=OUT/'evidence.json')
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(extract(run=args.run),indent=2),encoding='utf-8')
    print(args.output)
