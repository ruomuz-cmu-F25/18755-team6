"""Export complete corridor evidence and report assets; no policy reruns."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def build(root=ROOT):
    """Verify the completed corridor run and export its summaries and report assets.

    Steps: check output hashes listed in COMPLETE.json and the code/frozen-weight
    hashes pinned in protocol.json (raise ValueError on any change); average the
    three training seeds of each policy family, then the five exogenous scenario
    repeats; write deliverables/freight_corridor/* plus report/final/tables/corridor.tex
    and report/final/figures/corridor_case.pdf. Runs no policy and no training.
    Returns the hashes of the verified run records.
    """
    root=Path(root);run=root/'outputs/freight_corridor_v1';out=root/'deliverables/freight_corridor';out.mkdir(parents=True,exist_ok=True)
    report=root/'report/final';(report/'tables').mkdir(parents=True,exist_ok=True);(report/'figures').mkdir(exist_ok=True)
    done=json.loads((run/'COMPLETE.json').read_text());protocol=json.loads((run/'protocol.json').read_text())
    for name,expected in done['sha256'].items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=expected:raise ValueError('Output changed: '+name)
    for name,expected in {**protocol['code_sha256'],**protocol['frozen_weight_sha256']}.items():
        # Protocol keys use Windows separators; normalize before opening on macOS/Linux.
        if hashlib.sha256((root/name.replace(chr(92),"/")).read_bytes()).hexdigest()!=expected:raise ValueError('Source changed: '+name)
    raw=pd.read_csv(run/'policy_results.csv');assert done['cases']==360 and done['policy_units']==4320 and len(raw)==4320
    assert raw.groupby('case_id').size().eq(12).all() and not raw.duplicated(['case_id','method']).any()
    # Retain every seed, then balance the five matched exogenous repeats.
    raw['family']=raw.method.str.replace(r'_4[234]$','',regex=True)
    single=raw.groupby(['case_id','disruption','sea_price_multiplier','remaining_fraction','deadline_days','scenario_seed','family'],as_index=False).mean(numeric_only=True)
    summary=single.groupby(['disruption','sea_price_multiplier','remaining_fraction','deadline_days','family'],as_index=False).mean(numeric_only=True)
    summary.to_csv(out/'method_summary.csv',index=False)
    sample=summary[(summary.disruption=='suez_closed')&(summary.sea_price_multiplier==2)&(summary.remaining_fraction==1)&(summary.deadline_days==70)].set_index('family')
    labels=[('fixed_suez','Fixed Suez route'),('cape_only','Cape only'),('hybrid_only','Hybrid only'),('frozen_freight','Frozen freight student'),('two_hop_rule','Two-hop rule'),('deadline_reference','Full-route deadline ref.')]
    table=[r'\begin{tabular}{lrr}',r'\toprule',r'Policy & Served (\%) & Rail shipments \\',r'\midrule']
    for name,label in labels:
        row=sample.loc[name];table.append(f'{label} & {100*row.service_rate:.1f} & {row.hybrid_shipments:.1f}'+r' \\')
    table += [r'\bottomrule',r'\end{tabular}'];(report/'tables/corridor.tex').write_text('\n'.join(table)+'\n',encoding='utf-8')
    routes=pd.read_csv(run/'assumed_route_totals.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.12,2.55))
    for name,label,color in [('cape','Cape: assumed input','#147D92'),('hybrid','Hybrid: assumed input','#C36A26')]:
        g=routes[routes.route==name];axes[0].plot(g.sea_price_multiplier,g.assumed_cost_usd/1000,marker='o',color=color,label=label)
    axes[0].set(xlabel='Sea price multiplier',ylabel='Assumed route cost (USD thousands)',xticks=[1,2,3],title='Assumed route-cost sensitivity');axes[0].legend(frameon=False,fontsize=7);axes[0].grid(alpha=.2)
    policies=['cape_only','hybrid_only','frozen_freight','two_hop_rule','deadline_reference'];names=['Cape','Hybrid','Frozen\nfreight','Two-hop','Full-route\nreference']
    axes[1].bar(np.arange(len(policies)),[100*sample.loc[n,'service_rate'] for n in policies],color=['#728290','#C36A26','#78539A','#147D92','#263B4D'])
    axes[1].set(xticks=np.arange(len(policies)),xticklabels=names,ylabel='Requests delivered (%)',ylim=(0,100),title='Suez closed; rail conditionally available');axes[1].grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(report/'figures/corridor_case.pdf',bbox_inches='tight');fig.savefig(out/'corridor_case.png',dpi=180,bbox_inches='tight');plt.close(fig)
    summary[(summary.disruption=='suez_closed')&(summary.sea_price_multiplier==2)].to_csv(out/'deadline_capacity_sensitivity.csv',index=False)
    text="""CONTROLLED FREIGHT CORRIDOR CASE -- COMPLETE
360 contexts, 12 policies each, 64 requests each = 276480 shipment evaluations.
No new training. Nine-node aggregate graph, ten legs, two port/rail transfers.

Every price, transit duration, capacity and perturbation is a scenario assumption.
Locations and published corridor descriptions motivate the topology. This is NOT
an observed shipment, current quote or operational monetary-saving validation.
Rail is conditional on Pakistan-Iran-Turkiye connectivity, terminal access and transfers.

Suez closure, full simulated capacity, 70-day deadline: Cape-only serves 32/64=50%;
hybrid-only 16/64=25%; two-hop and full-route rules combine routes for 48/64=75%.
Frozen freight students serve 50%, retaining all three seeds. This is added assumed
route capacity, not an RL advantage. A rail closure removes the hybrid capacity gain.

Unperturbed assumed costs: Cape=4000*m, hybrid=2700*m+2600 USD. Hybrid costs 5300
versus 4000 at m=1; both equal 8000 at m=2; hybrid costs 10700 versus 12000 at m=3.
The 10.83% difference at m=3 is an ASSUMED input cost difference, not real savings.
Assumed nominal durations are 49 and 61 days, plus nonnegative seeded extra delay
up to 10% per leg. These are not measured operational transit times.
For five declared repeats, 50 days admits neither disrupted option; 70 admits both.

Frozen local models retain their six quantities, feature meanings and weights.
Normalized delay remains extra delay, rather than total journey time. Existing
local policies do not receive a new deadline input. Timeliness is audited externally.
The complete-route deadline reference has global path-time and feasibility knowledge.
Scenario parameters were fixed before evaluating policy outcomes.

Report service, on-time service and route use alongside costs. Conditional cost
means may compare different delivered mixes. paired_cape_comparison.csv matches
only requests delivered by both methods and records that matched sample count.
All closure/normal/price/capacity/deadline/seed conditions remain in raw outputs.
"""
    (out/'READ_RESULTS.txt').write_text(text,encoding='utf-8')
    hashes={str((run/name).relative_to(root)):hashlib.sha256((run/name).read_bytes()).hexdigest() for name in ['protocol.json','COMPLETE.json','policy_results.csv','summary.csv','paired_cape_comparison.csv','assumed_route_totals.csv']}
    record=dict(cases=360,policy_units=4320,shipment_evaluations=276480,assumed_cost_break_even_sea_multiplier=2.,sample=sample.reset_index().replace({np.nan:None}).to_dict('records'),source_sha256=hashes)
    (out/'BUILD_COMPLETE.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8');print('Complete verified corridor summary and report assets built.')
    return hashes

if __name__=='__main__':build()
