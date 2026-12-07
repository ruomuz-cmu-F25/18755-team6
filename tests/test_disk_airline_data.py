import json
from collections import OrderedDict
from pathlib import Path
import pandas as pd
import pytest
from transnet.airline_experiments import BTSOperationalData,AirlineScenario
from transnet.disk_airline_data import DiskBTSOperationalData,ensure_daily_cache


def fixture_data():
    obj=BTSOperationalData.__new__(BTSOperationalData)
    rows=[]
    for date in ['2025-04-01','2025-04-02','2025-04-03']:
        for u,v,t in [('A','B',0),('B','C',80),('A','C',10),('C','A',150),('B','A',170)]:
            rows.append(dict(FlightDate=date,Origin=u,Dest=v,departure=t,arrival=t+30,
                             mean_seats_per_flight=8.,Tail_Number=None))
    obj.schedule=pd.DataFrame(rows)
    obj.demand=pd.DataFrame(dict(Origin=['A','B','A'],Dest=['B','C','C'],Passengers=[20,10,15]))
    obj.clock_diagnostics={'fixture':True}
    obj._daily_cache={}
    return obj


def prepare_fixture(tmp_path,monkeypatch):
    import transnet.disk_airline_data as module
    monkeypatch.setattr(module,'BTSOperationalData',lambda root:fixture_data())
    return ensure_daily_cache(tmp_path,{'input':'fixture'},{'loader':'fixture'})


def test_disk_episodes_match_original_order_ids_and_damage(tmp_path,monkeypatch):
    cache=prepare_fixture(tmp_path,monkeypatch)
    disk=DiskBTSOperationalData(cache,tmp_path,max_cached_days=2)
    original=fixture_data()
    for date in ['2025-04-03','2025-04-01','2025-04-02','2025-04-03']:
        for scope in ['vertex','edge','compound']:
            scenario=AirlineScenario(date,42,'random',.3,10,scope)
            assert disk.build_episode(scenario,3,3,30)==original.build_episode(scenario,3,3,30)
            assert disk.schedule is None
            assert len(disk._daily_cache)<=2
    assert list(disk._daily_cache)==[('2025-04-02',3,3),('2025-04-03',3,3)]


def test_verified_cache_reused_without_reloading_quarter(tmp_path,monkeypatch):
    cache=prepare_fixture(tmp_path,monkeypatch)
    import transnet.disk_airline_data as module
    def forbidden(*args):raise AssertionError('Full quarter loaded on warm start')
    monkeypatch.setattr(module,'BTSOperationalData',forbidden)
    assert ensure_daily_cache(tmp_path,{'input':'fixture'},{'loader':'fixture'})==cache


def test_cache_corruption_is_rejected(tmp_path,monkeypatch):
    cache=prepare_fixture(tmp_path,monkeypatch)
    (cache/'2025-04-01.pkl.gz').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='corrupted'):
        ensure_daily_cache(tmp_path,{'input':'fixture'},{'loader':'fixture'})


def test_new_data_or_loader_cannot_reuse_old_cache(tmp_path,monkeypatch):
    cache=prepare_fixture(tmp_path,monkeypatch)
    other=ensure_daily_cache(tmp_path,{'input':'new-fixture'},{'loader':'fixture'})
    assert other!=cache


def test_resource_pause_occurs_only_after_resume_metadata_is_saved(tmp_path):
    import sys
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_conditional_low_memory import install_checkpoint_pause
    from transnet.disk_airline_data import atomic_json
    runner=SimpleNamespace(atomic_json=atomic_json)
    pause=tmp_path/'pause';pause.touch()
    install_checkpoint_pause(runner,pause)
    runner.atomic_json(tmp_path/'history.json',{'episode':10})
    with pytest.raises(SystemExit) as stopped:
        runner.atomic_json(tmp_path/'resume.json',{'episode':10,'checkpoint':'weights.npz'})
    assert stopped.value.code==75
    assert json.loads((tmp_path/'resume.json').read_text())['episode']==10


def test_no_resource_request_does_not_interrupt_checkpoints(tmp_path):
    import sys
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_conditional_low_memory import install_checkpoint_pause
    from transnet.disk_airline_data import atomic_json
    runner=SimpleNamespace(atomic_json=atomic_json)
    install_checkpoint_pause(runner,tmp_path/'not_requested')
    runner.atomic_json(tmp_path/'resume.json',{'episode':20})
    assert json.loads((tmp_path/'resume.json').read_text())['episode']==20


def test_automatic_retry_is_limited_to_resource_stops():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_recovery_pipeline import retryable_resource_stop
    assert retryable_resource_stop({'returncode':75})
    assert retryable_resource_stop({'stop_reason':'System available memory below reserve'})
    assert not retryable_resource_stop({'returncode':1,'stop_reason':None})
    assert not retryable_resource_stop({'stop_reason':'Experiment memory limit exceeded'})


def test_guard_requests_checkpoint_pause_and_records_it(tmp_path):
    import subprocess
    import sys
    worker=tmp_path/'worker.py'
    worker.write_text("import json,os,time\nfrom pathlib import Path\np=Path(os.environ['TRANSNET_PAUSE_REQUEST'])\nwhile not p.exists():time.sleep(.05)\np.with_suffix('.saved').write_text(json.dumps({'episode':10}))\nraise SystemExit(75)\n")
    pause=tmp_path/'request.json';log=tmp_path/'guard.log'
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,str(root/'scripts/run_memory_guarded.py'),
        '--strict-ram-reserve','--min-free-mb','1000000','--pause-request',str(pause),'--log',str(log),str(worker)],
        cwd=root,capture_output=True,text=True,timeout=30)
    assert result.returncode==75,result.stdout+result.stderr
    assert json.loads(pause.with_suffix('.saved').read_text())['episode']==10
    state=json.loads(log.with_suffix('.log.status.json').read_text())
    assert state['status']=='paused' and state['stop_reason']=='Checkpoint pause completed'
