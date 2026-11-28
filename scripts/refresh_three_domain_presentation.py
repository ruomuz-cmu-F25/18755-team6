"""Render the completed three-domain talk, or an explicitly private layout fixture."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from build_three_domain_evidence import ROOT,extract


def notes(data):
    return [
"Our project studies transportation network resilience. We ask how much connectivity and transport function survive disruption, and whether a local recovery policy can transfer to a different network. We now test airline, London Tube and freight shipping graphs separately. The presentation connects structural vulnerability to capacity constraints and local decision making.",
"Albert and colleagues studied network tolerance to random failures and targeted attacks. Motter and Lai studied overload cascades after load redistribution. We extend these perspectives by testing local recovery across three transport topologies. Airline edges represent airport routes, and Tube edges represent station sections. Freight edges connect ports sharing a liner service, rather than consecutive voyage legs. Our shared task uses simulated capacities, background loads and delays. It supports controlled comparisons while retaining these distinct graph meanings.",
"We first measure structural resilience before comparing recovery policies. This chart shows ten percent node removal. Targeted failures use baseline betweenness rankings, and random failures average five realizations. Component size uses the original number of nodes. OD reachability uses a fixed sample of pairs, including failed endpoints. The two quantities capture different effects of damage. Their relationship explains why retaining a large component alone gives an incomplete account of transport function. Full curves cover attacks up to thirty percent.",
"Traffic redistribution adds another failure mechanism. We keep original airline route flow fixed and set capacity from a headroom proxy. Overloaded routes fail and trigger further redistribution. Under ten percent random compound damage, fixed paths serve about seventy-six percent of original flow. Unrestricted shortest-path rerouting retains only about three percent. Capacity admission retains about seventy-seven percent by refusing assignments that exceed capacity. Rejected traffic stays in the denominator. Extra cost factors provide little improvement over capacity admission in this setting.",
"Our shared task routes one unit through locally feasible movements or rejects it. Each action has the same six features in every network. The observation preserves which visible successors belong to each candidate direction. A small Q network learns from rewards, with teacher guidance on source training states. The teacher sees the current residual graph. At deployment, the student acts from its local observation. Successful route plans consume capacity for later requests, while rejected plans release their reservations.",
"Generalization means freezing the source policy and testing it on another network without target updates. Rows identify the source and columns the target. The diagonal contains held-out source-network tests. The off-diagonal entries contain all six transfer directions. The topology and shared-capacity matrices use separate policies. Each policy can use the target nominal map, while remote current failures stay hidden. Both tables show ten percent attacks, and the capacity table uses fifty percent initially remaining capacity. Each table includes its matched two-hop heuristic, so transfer performance can be assessed against a strong local rule.",
"The practical question is which feasible connection to use after disruption. For airlines, our separate timetable test evaluates passenger rerouting under seat constraints. For the Tube, we examine reachable trips and simulated flow around station failures. For freight, we evaluate alternative service connections between ports. Frozen transfer tests whether learned decision rules remain useful on another graph. These experiments support vulnerability assessment and comparison of rerouting options. Operational deployment still needs measured capacities, network-specific constraints and prospective validation.",
"The findings connect network structure to retained function. "+data['transfer_callout']+" "+data['capacity_comparison']+" The separate airline timetable test reports utility together with passenger service. "+data['operational_callout']+" Our conclusions retain the distinction between service links, normalized capacity simulations and timetable recovery. Our main lesson is to assess connectivity, service and utility together. Future work should use measured spare capacity and couple learning with cascade dynamics. We do not model an observed physical repair timeline.",
"Backup for questions. This is the separate independent airline timetable test. Utility accumulates the declared request-batch reward, while service weights passengers. Validation fixed the primary method before the test. All three seeds and declared seat fractions remain included. AI supported coding, analysis and drafting. Authors are responsible for checking the final claims and sources."
    ]


def fixture():
    domains=['Airline','TfL Tube','Freight']
    matrix=[['Source / target',*domains],*[[label,'50.0%','50.0%','50.0%'] for label in domains],['Two-hop rule','50.0%','50.0%','50.0%']]
    return dict(synthetic_fixture=True,complete=True,source_sha256={},
        dataset_table=[['Network','Observed topology','Shared capacity experiment'],['US airline','352 airports, 6,088 directed routes','Frequency-based capacity proxy'],['TfL Tube','272 stations, 624 directed sections','Degree-based capacity proxy'],['Freight shipping','887 ports, 14,052 service links','Published-weight capacity proxy']],
        structural_chart=[dict(name=name,values=[50.,50.,50.]) for name in ['Largest component, targeted','OD reachability, targeted','OD reachability, random']],
        cascade_chart=[dict(name=name,values=[50.,50.]) for name in ['Fixed paths','Shortest paths','Capacity admission','Multiple factors']],
        topology_matrix=matrix,capacity_matrix=matrix,
        capacity_ablation=[dict(name=name,values=[50.,50.,50.]) for name in ['Guided two-hop','RL without teacher','Guided one-hop','Local progress','Two-hop rule']],
        transfer_callout='Synthetic layout check. Frozen transfer values will come from the completed tests.',
        association_callout='Synthetic layout check. Matched ablation values will come from the completed test.',
        capacity_comparison='Synthetic layout check. These percentages are not experimental results.',
        operational_callout='Synthetic layout check. Final timetable values will come from the completed test.',
        recovery_table=[[name,'10000 +/- 100','50.00%','+0','+0.00 pp'] for name in ['Pooled + joint teacher','Linked + joint teacher','Linked + local teacher','Two-hop greedy','One-hop greedy','Fixed original route','Global teacher']],
        selected_method='layout_fixture',recovery_advantage=False)


def main():
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout-fixture',action='store_true')
    args=parser.parse_args()
    try:data=fixture() if args.layout_fixture else extract()
    except (FileNotFoundError,ValueError) as exc:
        raise SystemExit("Final deck waits for completed, matching evidence: "+str(exc))
    build=ROOT/'.codex-build/three_domain_presentation'/('fixture' if args.layout_fixture else 'final')
    output=build/'output' if args.layout_fixture else ROOT/'deliverables/three_domain_results/presentation'
    output.mkdir(parents=True,exist_ok=True)
    spoken=notes(data)
    word_count=sum(len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*",text)) for text in spoken[:8])
    (output/'speaker_notes.json').write_text(json.dumps(spoken,indent=2),encoding='utf-8')
    (output/'speaker_notes.txt').write_text('Eight main slides plus one backup. Target 5 minutes 20 seconds; hard limit 6 minutes.\nRuomu Zhao: slides 1-4. Sujie Yan: slides 5-8. Slide 9 is backup.\nIndividual project contributions still require confirmation.\n\n'+'\n\n'.join(f'{i+1}. {text}' for i,text in enumerate(spoken)),encoding='utf-8')
    (output/'talk_timing.json').write_text(json.dumps(dict(slides=9,main_slides=8,spoken_words_main=word_count,target_seconds=320,hard_limit_seconds=360,measured_rehearsal=False,presenters={'Ruomu Zhao':[1,2,3,4],'Sujie Yan':[5,6,7,8]},backup_slide=9,project_contribution_attribution='Pending member confirmation; speaking assignment is not project authorship'),indent=2),encoding='utf-8')
    (output/'evidence.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    runtime=json.loads((ROOT/'.codex-build/final_presentation/runtime.json').read_text())
    command=[runtime['node'],str(ROOT/'scripts/build_three_domain_presentation.mjs'),
        '--evidence',str(output/'evidence.json'),'--output',str(output),'--build-dir',str(build)]
    subprocess.run(command,cwd=ROOT,check=True)
    print('Main spoken word count:',word_count,'Output:',output)

if __name__=='__main__':main()
