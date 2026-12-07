import json
import numpy as np
import pytest
from transnet.conditional_recovery import (summarize_actions,ActionBatch,ConditionalQPolicy,rollout)
from transnet.operational_resilience import Flight,PassengerRequest


def test_linking_resolves_states_that_flat_pooling_cannot_distinguish():
    first=np.zeros((2,9));first[:,4]=1
    good=np.zeros((1,9));good[0,5]=1
    bad=np.zeros((1,9))
    pooled_a=summarize_actions(first,[good,bad],False)
    pooled_b=summarize_actions(first,[bad,good],False)
    assert np.array_equal(pooled_a,pooled_b)
    linked_a=summarize_actions(first,[good,bad],True)
    linked_b=summarize_actions(first,[bad,good],True)
    assert not np.array_equal(linked_a,linked_b)
    assert np.array_equal(linked_a[0],linked_b[1])
    model=ConditionalQPolicy(42)
    a=ActionBatch(("a","b"),linked_a);b=ActionBatch(("a","b"),linked_b)
    for _ in range(300):model.imitate(a,0);model.imitate(b,1)
    assert model.choose(a)==0 and model.choose(b)==1


def test_batch_guidance_reserves_capacity_for_future_requests():
    class Recorder:
        def __init__(self):self.labels=[];self.last=0
        def imitate(self,data,index):self.labels.append(data.actions[index]);self.last=index
        def choose(self,data,epsilon):return self.last
        def update(self,*args):pass
    flights=[Flight("f","A","B",0,60,1)]
    demand=[PassengerRequest("low","A","B",0,service_value=100),PassengerRequest("high","A","B",0,service_value=1000)]
    teacher=Recorder()
    result=rollout(flights,demand,"linked_batch",teacher,training=True)
    assert teacher.labels==["__reject_request__","f"]
    assert result["utility"]==940 and result["requested_passengers"]==2
    local=Recorder();rollout(flights,demand,"linked_local",local,training=True)
    assert local.labels==["f","__reject_request__"]


def test_conditional_checkpoint_restores_policy_randomness(tmp_path):
    m=ConditionalQPolicy(42)
    x=ActionBatch(("a","b"),np.ones((2,45)))
    m.choose(x,.5)
    path=tmp_path/"policy.npz";m.save(path,"linked_batch",42)
    loaded=ConditionalQPolicy.load(path,"linked_batch",42)
    assert np.array_equal(m.scores(x),loaded.scores(x))
    assert json.dumps(m.rng.bit_generator.state)==json.dumps(loaded.rng.bit_generator.state)
    with pytest.raises(ValueError):ConditionalQPolicy.load(path,"pooled_batch",42)


def test_full_isolated_runner_freezes_before_final_testing(tmp_path,monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    import run_conditional_recovery as runner
    split=SimpleNamespace(train_dates=("train",),validation_dates=("val",),test_dates=("test",))
    monkeypatch.setattr(runner,"load_operational_split",lambda:split)
    monkeypatch.setattr(runner,"data_fingerprints",lambda:{"fixture":"not-real-experiment"})
    class Data:
        def build_episode(self,scenario,**kwargs):
            return [Flight("f","A","B",0,60,2)],[PassengerRequest("r","A","B",0)],set()
    monkeypatch.setattr(runner,"BTSOperationalData",Data)
    c=dict(methods=["pooled_batch","linked_batch","linked_local"],episodes=2,seeds=[42,43,44],
        requests=1,airport_limit=30,test_dates=["test"],fractions=[0.,.1,.2,.3],
        capacity_losses=[0.,.5],affected_route_fraction=1.,repeats=1)
    config=tmp_path/"config.json";config.write_text(json.dumps(c))
    out=tmp_path/"run"
    monkeypatch.setattr(sys,"argv",["run","--config",str(config),"--output",str(out)])
    runner.main()
    assert (out/"FROZEN_SELECTION.json").exists()
    assert not (out/"TEST_COMPLETE.json").exists()
    assert json.loads((out/"VALIDATION_COMPLETE.json").read_text())["models"]==9
    monkeypatch.setattr(sys,"argv",["run","--config",str(config),"--output",str(out),"--evaluate-test"])
    runner.main()
    complete=json.loads((out/"TEST_COMPLETE.json").read_text())
    assert complete==dict(cases=48,policy_rows=48*13,models=9)
