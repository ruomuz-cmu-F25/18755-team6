"""Build final tables/figures only after the full frozen test comparison exists."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from check_recovery_delivery import check

ROOT=Path(__file__).resolve().parents[1]


def summarize(frame,groups):
    result=frame.groupby(groups,as_index=False).agg(
        n_seeds=('training_seed','nunique'),utility_mean=('utility','mean'),
        utility_seed_sd=('utility','std'),service_mean=('service_rate','mean'),
        service_seed_sd=('service_rate','std'),utility_gain_mean=('utility_gain','mean'),
        utility_gain_seed_sd=('utility_gain','std'),service_gain_mean=('service_gain','mean'),
        service_gain_seed_sd=('service_gain','std'))
    result['service_gain_pp']=100*result.service_gain_mean
    result['service_gain_pp_seed_sd']=100*result.service_gain_seed_sd
    return result


def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig)


def build(run,out):
    run=Path(run);out=Path(out)
    c=json.loads((run/'protocol.json').read_text())['config']
    gates={method:check(run,method) for method in c['methods']}
    if not all(v['empirical_comparison_complete'] for v in gates.values()):
        raise ValueError('Full frozen independent-test comparison is not complete')
    out.mkdir(parents=True,exist_ok=True)
    figures=out/'figures';figures.mkdir(exist_ok=True)
    frozen=json.loads((run/'FROZEN_SELECTION.json').read_text())
    raw=pd.read_csv(run/'test_by_seed.csv')
    # Existing file balances date/repeat counts within every declared condition.
    overall_seed=raw.groupby(['method','training_seed'],as_index=False).mean(numeric_only=True)
    overall=summarize(overall_seed,['method'])
    spare=summarize(raw,['method','spare_fraction'])
    overall.to_csv(out/'method_comparison.csv',index=False)
    spare.to_csv(out/'capacity_comparison.csv',index=False)
    overall_seed.to_csv(out/'paired_gains_by_seed.csv',index=False)
    linked=overall_seed[overall_seed.method.eq('linked_batch')][['training_seed','utility','service_rate']]
    pooled=overall_seed[overall_seed.method.eq('pooled_batch')][['training_seed','utility','service_rate']]
    association=linked.merge(pooled,on='training_seed',suffixes=('_linked','_pooled'),validate='one_to_one')
    association['utility_delta']=association.utility_linked-association.utility_pooled
    association['service_delta_pp']=100*(association.service_rate_linked-association.service_rate_pooled)
    association.to_csv(out/'linked_vs_pooled_by_seed.csv',index=False)
    for name in ['test_summary.csv','validation_gain_by_seed.csv','test_paired.csv']:
        shutil.copy2(run/name,out/name)
    (out/'acceptance.json').write_text(json.dumps(gates,indent=2))
    labels=overall.method.tolist();positions=np.arange(len(labels))
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for axis,mean,sd,title,scale in [(axes[0],'utility_mean','utility_seed_sd','Mean utility',1),
                                  (axes[1],'service_mean','service_seed_sd','Passengers served (%)',100)]:
        axis.bar(positions,overall[mean]*scale,yerr=overall[sd].fillna(0)*scale,capsize=3)
        axis.set_xticks(positions,labels,rotation=40,ha='right');axis.set_ylabel(title);axis.grid(axis='y',alpha=.25)
    fig.suptitle('Frozen independent test: mean and SD across training seeds')
    save(fig,figures/'method_comparison.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for method in c['methods']:
        group=spare[spare.method.eq(method)].sort_values('spare_fraction')
        for axis,mean,sd in [(axes[0],'utility_gain_mean','utility_gain_seed_sd'),
                             (axes[1],'service_gain_pp','service_gain_pp_seed_sd')]:
            axis.errorbar(group.spare_fraction,group[mean],yerr=group[sd].fillna(0),marker='o',capsize=3,label=method)
    for axis,title in zip(axes,['Utility gain over two-hop greedy','Service gain over two-hop greedy (pp)']):
        axis.axhline(0,color='gray',linestyle='--');axis.set_xlabel('Synthetic allocatable-seat fraction')
        axis.set_ylabel(title);axis.grid(alpha=.25);axis.legend(fontsize=8)
    save(fig,figures/'capacity_gains.png')
    fig,axes=plt.subplots(1,len(c['methods']),figsize=(14,4),squeeze=False)
    for axis,method in zip(axes[0],c['methods']):
        for seed in c['seeds']:
            history=pd.read_json(run/'models'/f'{method}_{seed}'/'history.json')
            axis.plot(history.episode,history.validation_utility,label=f'Seed {seed}')
        axis.set_title(method);axis.set_xlabel('Training episode');axis.set_ylabel('Validation utility')
        axis.grid(alpha=.25);axis.legend(fontsize=8)
    save(fig,figures/'learning_curves.png')
    pairs=pd.read_csv(run/'test_paired.csv')
    conditions=['method','training_seed','failure_scope','failure_type','failure_fraction','spare_fraction','capacity_loss']
    balanced=pairs.groupby(conditions,as_index=False).mean(numeric_only=True)
    curves=balanced.groupby(['method','failure_scope','failure_type','failure_fraction'],as_index=False).mean(numeric_only=True)
    curves.to_csv(out/'attack_curves.csv',index=False)
    for metric,label,name in [('service_rate','Passengers served (%)','attack_service.png'),
                              ('utility_gain','Utility gain over two-hop greedy','attack_utility_gain.png')]:
        fig,axes=plt.subplots(3,2,figsize=(12,11),sharex=True)
        for i,scope in enumerate(['vertex','edge','compound']):
            for j,kind in enumerate(['random','targeted']):
                axis=axes[i,j]
                for method in [frozen['selected_method'],'two_hop_greedy','static_route','teacher']:
                    group=curves[curves.method.eq(method)&curves.failure_scope.eq(scope)&curves.failure_type.eq(kind)].sort_values('failure_fraction')
                    axis.plot(group.failure_fraction,group[metric]*(100 if metric=='service_rate' else 1),marker='o',label=method)
                axis.set_title(scope+' / '+kind);axis.set_xlabel('Attack fraction');axis.set_ylabel(label)
                axis.grid(alpha=.25);axis.legend(fontsize=7)
        save(fig,figures/name)
    lines=['FINAL RESULTS','',f"Primary method frozen from validation: {frozen['selected_method']}",
        'All declared methods, seeds and synthetic seat fractions are retained.',
        'Utility is total declared reward per request batch; service is passenger-weighted.',
        'Seed SD is descriptive variability, not a significance test.',
        'Baselines have no training seeds; missing seed SD is not estimated as zero uncertainty.','']
    for row in overall.itertuples():
        lines.append(f'{row.method}: utility {row.utility_mean:.3f}; service {100*row.service_mean:.3f}%; '
                     f'utility gain {row.utility_gain_mean:.3f}; service gain {row.service_gain_pp:.3f} pp')
    linked_mean=association.utility_linked.mean();pooled_mean=association.utility_pooled.mean()
    lines+=['','Matched information-structure ablation (same joint-teacher variant):',
        f'Linked versus pooled: mean utility {100*(linked_mean/pooled_mean-1):+.3f}%; mean service {association.service_delta_pp.mean():+.3f} pp.',
        'Each of three seeds has positive mean utility and service differences: '+str(bool((association.utility_delta>0).all() and (association.service_delta_pp>0).all())),
        'These are means over all declared test conditions, not gains in every individual condition.',
        'Three seeds do not establish statistical significance.']
    lines+=['','Acceptance by method:']
    for method,gate in gates.items():
        lines.append(method+': '+gate.get('reason','See acceptance.json'))
    lines+=['','Scope: topology transfer, route-flow cascades and seat/timetable recovery are separate studies.',
        'Proxy capacities and synthetic allocatable recovery seats are not measured passenger occupancy.',
        'No claim of a unified cascade-trained cross-domain RL system.']
    (out/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for study in ['transfer','cascade']:
        source=ROOT/'outputs/final_study_v2'/study/'summary.csv'
        if source.exists():shutil.copy2(source,out/(study+'_summary_reference.csv'))
    inputs=['protocol.json','FROZEN_SELECTION.json','TEST_COMPLETE.json','test_by_seed.csv','test_paired.csv']
    hashes={name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in inputs}
    (out/'BUILD_COMPLETE.json').write_text(json.dumps(dict(source_run=str(run),input_sha256=hashes,
        figure_count=5,primary_method=frozen['selected_method'],all_declared_methods_reported=True),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'outputs/conditional_recovery_memoryfix_v2/study')
    parser.add_argument('--output',type=Path,default=ROOT/'deliverables/final_results')
    args=parser.parse_args();build(args.run,args.output)
