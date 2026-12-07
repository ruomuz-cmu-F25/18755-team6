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
"Our proposal asks whether recovery strategies can generalize across transportation networks. We now test airline, London Tube and freight shipping. The goal is to reuse learned local decisions when a new network is disrupted. We connect this transfer question to network resilience and the transport function that survives failure.",
"Real transport systems share a recovery problem: after a connection fails, which alternative should carry the next trip? Our three observed graphs represent airport routes, station sections and shared liner services between ports. They differ in size and connectivity, but all support a routing task. Albert and colleagues motivate attack tolerance, while Motter and Lai motivate overload cascades. Our tasks are to assess disruption, learn local recovery and test transfer between passenger and freight networks in all six directions. Common-task capacity and delay values are simulated.",
"The network analysis explains why recovery matters. Under ten percent node failures, Tube OD reachability is eleven percent after targeted damage, compared with forty percent after random damage. This helps identify disruption scenarios where alternative connections are most needed. The airline cascade simulation adds capacity: unrestricted shortest-path redistribution serves about three percent of original flow, while capacity admission retains about seventy-seven percent. Together these experiments show why planners should evaluate reachable trips and feasible flow, rather than component size alone.",
"Our method trains and validates a student on one source network, freezes its weights and deploys it on another. Rewards and guidance from a global source expert train local routing decisions. Shared features describe available neighbors, destination progress and visible conditions without node identities or domain labels. Capacity policies additionally observe residual capacity, load, delay and cost. The nominal target map is available, while remote live failures are hidden. Topology and capacity have separate policies. The frozen transfer tests use no target weight updates.",
"Rows show the training source and columns the target. The shaded cells are all six frozen transfers. Airline to Tube serves thirty-two point six percent, close to thirty-three percent for the Tube-trained counterpart. Airline to freight serves eighty-four point eight percent. Freight to airline serves fifty-six point seven percent. These results support the proposal goal: learned local topology decisions remain useful beyond the training network. The two-hop rule provides a strong local reference. The contribution is demonstrated cross-network reuse, with no target retraining.",
"What does this mean in a disruption scenario? On Tube, the Airline-trained policy completes thirty-two point six percent of requests, close to thirty-three percent for a Tube-trained policy, and above nineteen point nine percent for fixed original routes. On freight, the same Airline-trained policy completes about eighty-five percent, compared with forty-one percent for fixed routes. Reverse transfer from freight to airline also improves service over fixed routes. These are matched simulated comparisons. They illustrate how a source-trained strategy can recover alternative paths in a different transport system, supporting the passenger-and-freight scope of our proposal.",
"Applications include airline rebooking and freight planning. A future within-domain test could train on one airline graph and evaluate on a completely unseen airline graph. For freight, consider an illustrative Asia-Europe shipment: a strait is restricted and quoted sea rates rise. A trader could compare all-sea routing with a sea-rail-sea alternative, including freight charges, handling, delay and capacity. Our current graphs are tested separately; connected multimodal planning is an extension. Separately, our airline timetable test improves utility by five point one percent with almost unchanged passenger service.",
"Our main result is cross-network reuse of local topology decisions. Shared features aim to capture patterns such as destination progress and bottleneck avoidance. Current policies do not clearly outperform strong local heuristics. We would extend them through multi-network training, demand-aware planning across requests, and learned corrections to heuristic scores. These are proposals to test, not guaranteed gains. Ruomu led graph construction and structural analysis. I led recovery learning and evaluation. We jointly interpret the results. The lesson is to evaluate transfer through retained transport function.",
"Backup: the complete capacity matrix retains every direction and all three seeds. Freight-to-airline is near the two-hop rule. Source learning is unstable in other settings, motivating the capacity extension. Capacities and delays are simulated. AI supported coding, analysis and drafting; authors verify the results."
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
    (output/'speaker_notes.txt').write_text('Eight main slides plus one backup. Target 5 minutes 20 seconds; hard limit 6 minutes.\nRuomu Zhao: slides 1-4. Sujie Yan: slides 5-8. Slide 9 is backup.\nProject contributions follow the recorded Milestone 1 division.\n\n'+'\n\n'.join(f'{i+1}. {text}' for i,text in enumerate(spoken)),encoding='utf-8')
    (output/'talk_timing.json').write_text(json.dumps(dict(slides=9,main_slides=8,spoken_words_main=word_count,target_seconds=320,hard_limit_seconds=360,measured_rehearsal=False,presenters={'Ruomu Zhao':[1,2,3,4],'Sujie Yan':[5,6,7,8]},backup_slide=9,project_contribution_attribution='Milestone 1 report, Conclusion and Short-Term Plans', slide_seconds=[20,40,50,45,55,50,35,25]),indent=2),encoding='utf-8')
    (output/'evidence.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    runtime=json.loads((ROOT/'.codex-build/final_presentation/runtime.json').read_text())
    command=[runtime['node'],str(ROOT/'scripts/build_three_domain_presentation.mjs'),
        '--evidence',str(output/'evidence.json'),'--output',str(output),'--build-dir',str(build)]
    subprocess.run(command,cwd=ROOT,check=True)
    print('Main spoken word count:',word_count,'Output:',output)

if __name__=='__main__':main()
