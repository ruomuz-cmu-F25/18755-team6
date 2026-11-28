import copy
import json
from pathlib import Path
import random
import sys

import networkx as nx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from transnet.robust_learning import (METHODS, RoutingNetwork, Method, fingerprint,
    optimize, teacher_distribution, train)
from transnet.topology_transfer import make_network, observation
from transnet.capacity_study import (capacity_shock, run_episode, new_student,
    save_student, load_student)
from transnet.airline_domain import AirlineDomainAdapter
from transnet.airline_experiments import AirlineScenario, BTSOperationalData
from transnet.local_policy import LocalGraphQStudent, LocalNeighborhoodQStudent
from transnet.operational_resilience import Flight, PassengerRequest, SequentialFlightReroutingEnv
from transnet.domains import LocalObservation, LocalEdge


def toy():
    return make_network("toy", nx.cycle_graph(10).to_directed())


@pytest.mark.parametrize("architecture", ["mlp", "gnn"])
def test_dqn_updates_hidden_layers_and_keeps_target_frozen(architecture):
    torch.set_num_threads(1)
    n = toy()
    data = observation(n,n.graph,"0","4",{"0"})
    torch.manual_seed(11)
    model = RoutingNetwork(Method(architecture))
    target = copy.deepcopy(model)
    before, frozen = fingerprint(model), fingerprint(target)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    loss = optimize(model,target,optimizer,[(data,0,1.,None,torch.tensor([.5,.5]))],random.Random(1),"guided")
    assert np.isfinite(loss) and fingerprint(model) != before
    assert fingerprint(target) == frozen
    first = next(model.parameters())
    assert first.grad is not None and first.grad.abs().sum() > 0


@pytest.mark.parametrize("architecture", ["mlp", "gnn"])
def test_new_checkpoint_roundtrip_and_legacy_rejection(tmp_path,architecture):
    model = RoutingNetwork(Method(architecture))
    path = tmp_path / "model.pt"
    model.save(path,{"test": True})
    assert fingerprint(RoutingNetwork.load(path)) == fingerprint(model)
    torch.save({"schema": "topology-transfer-v1"},path)
    with pytest.raises(ValueError,match="schema"):
        RoutingNetwork.load(path)


def test_teacher_ties_and_no_visited_node_leak():
    graph=nx.DiGraph([(str(i),str(j)) for i,j in [(0,1),(0,2),(1,3),(2,3),(3,4),(1,0)]])
    labels=teacher_distribution(graph,"0","4",{"0"},["1","2"])
    assert torch.equal(labels,torch.tensor([.5,.5]))
    graph.remove_edge("1","3")
    labels=teacher_distribution(graph,"0","4",{"0"},["1","2"])
    assert torch.equal(labels,torch.tensor([0.,1.]))


@pytest.mark.parametrize("method",["gnn_rl","gnn_guided","gnn_bc"])
def test_actual_training_completes_without_test_selection(tmp_path,method):
    torch.set_num_threads(1)
    n=toy()
    model=train(n,method,2,42,tmp_path,validation_pairs=3)
    assert model.method == METHODS[method]
    meta=json.loads((tmp_path/"TRAINING_COMPLETE.json").read_text())
    assert meta["episodes"]==2 and meta["updates"]>0
    assert (meta["teacher_queries"]==0) == (method=="gnn_rl")
    assert len(json.loads((tmp_path/"history.json").read_text()))==2


def test_legacy_encoder_update_matches_numerical_gradient():
    edge=LocalEdge("f","B",.8,.2,.1,.4,True,0.)
    downstream=LocalEdge("g","C",.6,.4,.2,.3,True,1.)
    obs=LocalObservation("A","C",(edge,),2,second_hop_edges=(downstream,))
    model=LocalGraphQStudent(seed=4,alpha=.001)
    # Positive weights avoid nondifferentiable ReLU zeros in finite differences.
    model.encoder[:]=.1; model.message[:]=.1; model.output[:]=.1
    before=model.encoder.copy()
    prediction=model.value(obs,edge)
    h=1e-6
    model.encoder[0,0]+=h; model._cached_observation=None
    plus=model.value(obs,edge)
    model.encoder[0,0]-=2*h; model._cached_observation=None
    minus=model.value(obs,edge)
    model.encoder[:]=before; model._cached_observation=None
    model._learn(obs,"f",prediction+1.)
    assert (model.encoder[0,0]-before[0,0])/.001 == pytest.approx((plus-minus)/(2*h),rel=1e-5)
    assert not np.array_equal(before,model.encoder)


def test_old_18_dimensional_checkpoint_has_clear_error():
    model=LocalNeighborhoodQStudent()
    model.hidden=np.zeros((18,24))
    edge=LocalEdge("f","B",1,0,0,.2,True)
    with pytest.raises(ValueError,match="expected 30"):
        model.value(LocalObservation("A","B",(edge,)),edge)


def test_capacity_shocks_are_paired_and_visible_against_nominal_seats():
    flights=[Flight("f","A","B",0,60,100),Flight("g","B","C",100,160,100)]
    shocked=capacity_shock(flights,.5,1.,42)
    assert [f.seats for f in shocked]==[50,50]
    assert [f.seats for f in flights]==[100,100]
    env=SequentialFlightReroutingEnv(shocked,[PassengerRequest("r","A","C",0)])
    adapter=AirlineDomainAdapter(env,2)
    data=adapter.reset()
    assert data.local_edges[0].remaining_capacity_ratio==.5
    assert data.second_hop_edges[0].remaining_capacity_ratio==.5
    masked=data.with_feature_mask((0,1))
    assert masked.local_edges[0].remaining_capacity_ratio==0
    assert masked.second_hop_edges[0].remaining_capacity_ratio==0


def test_operational_episode_processes_every_request_beyond_old_32_limit():
    flights=[Flight("f","A","B",60,120,100)]
    demand=[PassengerRequest(str(i),"A","B",0) for i in range(50)]
    result=run_episode(flights,demand,"greedy")
    assert result["requested_passengers"]==50
    assert result["decisions"]==50
    assert result["service_rate"]==1.


def test_capacity_shock_changes_service_not_just_reported_metadata():
    flights=[Flight("f","A","B",0,60,2)]
    demand=[PassengerRequest(str(i),"A","B",0) for i in range(2)]
    before=run_episode(flights,demand,"greedy")
    after=run_episode(capacity_shock(flights,.5,1.,42),demand,"greedy")
    assert before["service_rate"]==1 and after["service_rate"]==.5


def test_teacher_and_student_have_same_three_leg_budget():
    flights=[Flight(str(i),str(i),str(i+1),i*100,i*100+50,10) for i in range(4)]
    env=SequentialFlightReroutingEnv(flights,[PassengerRequest("r","0","4",0)])
    env.reset()
    for i in range(3): env.step(str(i))
    assert env.available_actions()==[]


def test_operational_checkpoint_roundtrip_and_variant_guard(tmp_path):
    student=new_student("gnn_guided_2hop",42)
    path=tmp_path/"model.npz"
    save_student(student,path,"gnn_guided_2hop",42)
    loaded=load_student(path,"gnn_guided_2hop",42)
    assert np.array_equal(student.encoder,loaded.encoder)
    with pytest.raises(ValueError,match="schema"):
        load_student(path,"mlp_guided_2hop",42)


def test_zero_failure_operational_selectors_remove_nothing():
    flights=[Flight("f","A","B",0,60,10)]
    scenario=AirlineScenario("2025-04-01",42,"random",0.,0)
    assert BTSOperationalData._failed_airports(flights,scenario)==set()
    assert BTSOperationalData._failed_routes(flights,scenario)==set()


def test_complete_transfer_runner_seals_all_declared_contexts(tmp_path,monkeypatch):
    # This is a workflow test on toy graphs, never a reported experiment.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    import run_complete_transfer as runner
    n=toy()
    monkeypatch.setattr(runner,"load_networks",lambda root:{"airline":n,"rail":n})
    def fake_train(network,method,episodes,seed,folder,validation_pairs,initial=None):
        folder.mkdir(parents=True,exist_ok=True)
        model=RoutingNetwork(METHODS[method])
        model.save(folder/"best.pt",{})
        runner.atomic_json(folder/"TRAINING_COMPLETE.json",{"scenario_sha256":str(seed)})
        return model
    monkeypatch.setattr(runner,"train",fake_train)
    config={"episodes":1,"adapt_episodes":1,"seeds":[42,43,44],"test_pairs":2,"random_repeats":1,
            "methods":list(METHODS),"fractions":[0.,.05,.1,.2,.3],"validation_pairs":2}
    path=tmp_path/"config.json"; path.write_text(json.dumps(config))
    out=tmp_path/"results"
    monkeypatch.setattr(sys,"argv",["run","--config",str(path),"--output",str(out)])
    runner.main()
    complete=json.loads((out/"COMPLETED.json").read_text())
    assert complete["training_runs"]==60
    assert complete["evaluation_contexts"]==40
    assert complete["policy_rows"]==40*53
    # Exactly matched resume is a no-op after completion.
    runner.main()


def test_complete_capacity_runner_seals_every_condition(tmp_path,monkeypatch):
    import pandas as pd
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    import run_complete_capacity as runner
    root=tmp_path/"repo"
    for rel in ["data/processed/2025_q2/t100_route_capacity.csv",
                "data/processed/2025_q2/operational_date_split.json",
                "data/raw/bts_2025_q2/ontime/sample.zip", "data/raw/bts_2025_q2/db1b/sample.zip",
                "src/transnet/capacity_study.py", "src/transnet/local_policy.py",
                "src/transnet/airline_domain.py", "src/transnet/airline_experiments.py",
                "src/transnet/domains.py", "src/transnet/decision_contract.py", "src/transnet/schedule_clock.py",
                "src/transnet/operational_resilience.py", "scripts/run_complete_capacity.py",
                "scripts/run_complete_transfer.py"]:
        path=root/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("fixture")
    monkeypatch.setattr(runner,"ROOT",root)
    split=SimpleNamespace(train_dates=("train",),validation_dates=("val",),test_dates=("test",))
    monkeypatch.setattr(runner,"load_operational_split",lambda:split)
    class Data:
        schedule=pd.DataFrame({"FlightDate":["train","val","test"]})
        def build_episode(self,scenario,**kwargs):
            return [Flight("f","A","B",0,60,10)],[PassengerRequest("r","A","B",0)],set()
    monkeypatch.setattr(runner,"BTSOperationalData",Data)
    config={"episodes":1,"requests":1,"airport_limit":30,"seeds":[42,43,44],
            "variants":list(runner.VARIANTS),"test_dates":["test"],"fractions":[0.,.1,.2,.3],
            "capacity_losses":[0.,.5],"affected_route_fraction":1.,"repeats":1}
    path=tmp_path/"capacity.json";path.write_text(json.dumps(config))
    out=tmp_path/"results"
    monkeypatch.setattr(sys,"argv",["run","--config",str(path),"--output",str(out)])
    runner.main()
    complete=json.loads((out/"COMPLETED.json").read_text())
    assert complete["training_runs"]==15
    assert complete["evaluation_contexts"]==48
    assert complete["policy_rows"]==48*19
    runner.main()


def test_v2_prior_ablation_hides_distance_and_degrees_at_both_hops():
    n=toy()
    data=observation(n,n.graph,"0","4",{"0"})
    original=data[0].clone()
    model=RoutingNetwork(METHODS["gnn_no_prior"])
    captured=[]
    hook=model.network.register_forward_pre_hook(lambda module,args:captured.append(args[0][0].clone()))
    model(data)
    hook.remove()
    assert torch.count_nonzero(captured[0][:,2:5])==0
    assert torch.equal(data[0],original)


def test_operational_policy_can_explicitly_reject_an_unprofitable_route():
    from transnet.airline_domain import REJECT_ACTION
    flights=[Flight("f","A","B",0,1400,10)]
    env=SequentialFlightReroutingEnv(flights,[PassengerRequest("r","A","B",0)])
    adapter=AirlineDomainAdapter(env,include_reject=True)
    data=adapter.reset()
    assert any(edge.edge_id==REJECT_ACTION for edge in data.local_edges)
    assert adapter.teacher_next_action() is None
    _,reward,done,info=adapter.step(REJECT_ACTION)
    assert done and reward==0 and info["requested_passengers"]==1


def test_operational_evaluation_does_not_advance_exploration_rng():
    import json
    student=new_student("gnn_guided_2hop",42)
    before=json.dumps(student.rng.bit_generator.state)
    run_episode([Flight("f","A","B",0,60,10)],[PassengerRequest("r","A","B",0)],"gnn_guided_2hop",student)
    assert json.dumps(student.rng.bit_generator.state)==before


def test_topology_architectures_have_matched_parameter_budgets():
    sizes=[sum(p.numel() for p in RoutingNetwork(Method(kind)).parameters()) for kind in ["mlp","gnn"]]
    assert abs(sizes[0]-sizes[1])/max(sizes)<.01


def test_schedule_clock_corrects_timezones_and_midnight():
    import pandas as pd
    from transnet.schedule_clock import align_schedule_clock
    frame=pd.DataFrame([
        dict(Origin="MSP",Dest="SLC",CRSDepTime=1447,CRSArrTime=1640,CRSElapsedTime=173),
        dict(Origin="SLC",Dest="MSP",CRSDepTime=1800,CRSArrTime=2100,CRSElapsedTime=120),
        dict(Origin="MSP",Dest="SLC",CRSDepTime=2330,CRSArrTime=123,CRSElapsedTime=173)])
    aligned,metadata=align_schedule_clock(frame)
    assert (aligned.arrival-aligned.departure).tolist()==[173,120,173]
    assert metadata["airport_relative_offsets_minutes"]["SLC"]-metadata["airport_relative_offsets_minutes"]["MSP"]==-60
    assert aligned.iloc[1].departure>=aligned.iloc[0].arrival+40
    assert aligned.iloc[2].arrival>1440


def test_residual_dynamic_teacher_matches_enumerated_optimum():
    from transnet.operational_resilience import enumerate_itineraries
    for seed in range(10):
        rng=random.Random(seed)
        flights=[]
        for i in range(20):
            origin,dest=rng.sample(["A","B","C","D","E"],2)
            depart=rng.randrange(0,400)
            flights.append(Flight(str(i),origin,dest,depart,depart+rng.randrange(20,150),2))
        request=PassengerRequest("r","A","E",0)
        domain=AirlineDomainAdapter(SequentialFlightReroutingEnv(flights,[request]))
        domain.reset()
        options=enumerate_itineraries(flights,request)
        best=max((path.utility for path in options),default=0)
        choice=domain.teacher_next_action()
        if best>0:
            assert choice in {path.flight_ids[0] for path in options if path.utility==best}
        else:
            assert choice is None


def test_indexed_outgoing_edges_follow_disruption_after_reset():
    flights=[Flight("f","A","B",0,60,10)]
    domain=AirlineDomainAdapter(SequentialFlightReroutingEnv(flights,[PassengerRequest("r","A","B",0)]))
    domain.apply_disruption(42,"random",1.)
    assert domain.reset().local_edges==()


def test_operational_architectures_have_matched_parameter_budgets():
    counts=[]
    for name in ["mlp_guided_2hop","gnn_guided_2hop"]:
        model=new_student(name,42)
        counts.append(sum(getattr(model,field).size for field in ["encoder","message","hidden","output"] if hasattr(model,field)))
    assert abs(counts[0]-counts[1])/max(counts)<.01
