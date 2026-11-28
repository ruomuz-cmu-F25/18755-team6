import json
from pathlib import Path
import sys
from types import SimpleNamespace
import networkx as nx
import pytest
pytest.importorskip("torch")
from transnet.cascading import POLICIES,simulate,choose_path

WEIGHTS=dict(distance=.55,delay=.15,utilization=.25,connections=.05)


def toy():
    graph=nx.DiGraph()
    for u,v,flow,distance in [("A","D",5,1),("A","B",1,1),("B","D",1,1),
        ("A","C",10,2),("C","D",10,2),("C","B",1,1),("B","C",1,1)]:
        graph.add_edge(u,v,flow=flow,distance=distance,delay=0.)
    return SimpleNamespace(graph=graph,source_sha256="toy",node_ranking=sorted(graph),edge_ranking=sorted(graph.edges()))


@pytest.mark.parametrize("policy",POLICIES)
def test_healthy_network_has_no_spontaneous_failures(policy):
    n=toy()
    result=simulate(n,n.graph,.2,policy,WEIGHTS)
    assert result["served_flow_fraction"]==1
    assert result["secondary_route_failures"]==0
    assert result["cascade_waves"]==0
    assert n.graph.number_of_edges()==7


def test_redistributed_load_causes_multiple_cascade_waves():
    n=toy();damaged=n.graph.copy();damaged.remove_edge("A","D")
    result=simulate(n,damaged,.2,"shortest",WEIGHTS)
    assert result["cascade_waves"]>=2
    assert result["secondary_route_failures"]>=4
    assert result["final_active_edges"]<result["initial_active_edges"]
    assert result["history"][-1]["new_overload_failures"]==0
    assert sum(result[k] for k in ["served_flow_fraction","inaccessible_endpoint_fraction","unadmitted_flow_fraction"])==pytest.approx(1.)


def test_capacity_admission_prevents_overload_but_reports_rejected_flow():
    n=toy();damaged=n.graph.copy();damaged.remove_edge("A","D")
    result=simulate(n,damaged,.2,"capacity_only",WEIGHTS)
    assert result["secondary_route_failures"]==0
    assert result["unadmitted_flow_fraction"]>0
    roomy=simulate(n,damaged,1.,"multi_factor",WEIGHTS)
    assert roomy["served_flow_fraction"]==1
    assert roomy["secondary_route_failures"]==0


def test_multifactor_routing_uses_delay_and_capacity_not_only_distance():
    graph=nx.DiGraph()
    for u,v,distance,delay in [("X","A",1,10),("A","D",1,10),("X","B",1.2,0),("B","D",1.2,0)]:
        graph.add_edge(u,v,distance=distance,delay=delay)
    loads={edge:1 for edge in graph.edges()};capacity={edge:10 for edge in graph.edges()}
    assert choose_path(graph,"X","D",1,loads,capacity,"capacity_only",WEIGHTS,3)==["X","A","D"]
    assert choose_path(graph,"X","D",1,loads,capacity,"multi_factor",WEIGHTS,3)==["X","B","D"]
    capacity["X","B"]=1
    assert choose_path(graph,"X","D",1,loads,capacity,"multi_factor",WEIGHTS,3)==["X","A","D"]


def test_complete_cascade_runner_and_audit(tmp_path,monkeypatch):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    import run_cascade_study as runner
    monkeypatch.setattr(runner,"load_cascade_network",lambda root:toy())
    c=dict(policies=list(POLICIES),scopes=["node","edge","compound"],attacks=["random","targeted"],
        fractions=[0.,.1,.2,.3],tolerances=[.2,1.],random_repeats=1,max_hops=3,weights=WEIGHTS)
    config=tmp_path/"cascade.json";config.write_text(json.dumps(c))
    out=tmp_path/"results"
    monkeypatch.setattr(sys,"argv",["run","--config",str(config),"--output",str(out)])
    runner.main()
    marker=runner.audit_cascade(out)
    assert marker["evaluation_contexts"]==48
    assert marker["policy_rows"]==192 and marker["training_runs"]==0
    runner.main()
    import pandas as pd
    raw=pd.read_csv(out/"results.csv")
    raw.iloc[1:].to_csv(out/"results.csv",index=False)
    with pytest.raises(ValueError,match="Incomplete"):
        runner.audit_cascade(out)
