"""Read-only status for the three-domain pipeline; never starts or stops jobs."""
from pathlib import Path
import json
import time
import psutil
ROOT=Path(__file__).resolve().parents[1]


def read_json(path):
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError,json.JSONDecodeError,PermissionError):return None


def inspect_process(pid,expected_script):
    if not pid:return {"state":"not recorded"}
    try:
        process=psutil.Process(pid)
        expected_scripts = ([expected_script, "run_unified_capacity_runtime.py"]
                            if expected_script == "run_unified_capacity.py" else [expected_script])
        if not any(name in part.replace("\\", "/") for part in process.cmdline() for name in expected_scripts):
            return {"state":"PID belongs to another command"}
        return dict(state="live" if process.is_running() else "not live",pid=pid,
            elapsed_seconds=time.time()-process.create_time(),
            private_mib=round(getattr(process.memory_info(),"private",process.memory_info().rss)/1024**2))
    except psutil.NoSuchProcess:return {"state":"not live", "pid":pid}
    except (psutil.AccessDenied,psutil.Error):return {"state":"observation unavailable", "pid":pid}


def progress(root=ROOT):
    folder=root/"outputs/freight_transfer_v1"
    capacity=root/"outputs/unified_capacity_v1"
    saved=len(list((folder/"evaluation").glob("policy*.json")))
    sealed=read_json(folder/"FROZEN_COMPLETE.json") is not None
    freight_training=list((folder/"models").glob("*/TRAINING_COMPLETE.json"))
    capacity_training=list((capacity/"models").glob("*/TRAINING_COMPLETE.json"))
    capacity_units=len(list((capacity/"evaluation").glob("*.json")))
    report=dict(freight_saved_policy_units=saved,freight_frozen_complete=sealed,
        freight_trained_models=len(freight_training),freight_total_models=18,
        freight_reverse_complete=read_json(folder/"REVERSE_COMPLETE.json") is not None,
        capacity_trained_models=len(capacity_training),capacity_total_models=36,
        capacity_saved_policy_units=capacity_units,capacity_total_policy_units=18720,
        capacity_test_complete=read_json(capacity/"TEST_COMPLETE.json") is not None)
    guards={}
    for name,log,script in [("freight_frozen","freight_transfer_v1.log","run_freight_transfer.py"),
        ("freight_training","freight_freight-train.log","run_freight_source.py"),
        ("freight_reverse","freight_reverse.log","run_freight_transfer.py"),
        ("unified_capacity","unified_capacity_v1.log","run_unified_capacity.py"),
        ("airline_test","conditional_recovery_memoryfix_v2/full_study_low_memory.log","run_conditional_low_memory.py")]:
        status=read_json(root/"outputs"/(log+".status.json"))
        if status:
            live=inspect_process(status.get("pid"),script)
            guards[name]={"last_guard_status":status.get("status"),**live}
    report["workers"]=guards
    for key,filename in [("freight_queue","freight_pipeline_state.json"),("capacity_queue","capacity_pipeline_state.json"),("presentation_queue","three_domain_presentation_state.json")]:
        state=read_json(root/"outputs"/filename)
        if state:
            script={"freight_queue":"run_freight_pipeline.py","capacity_queue":"run_capacity_pipeline.py","presentation_queue":"watch_three_domain_presentation.py"}[key]
            report[key]={"last_recorded_phase":state.get("phase"),**inspect_process(state.get("controller_pid"),script)}
    worker=guards.get("freight_frozen",{})
    if not sealed and worker.get("state")=="live" and saved>=20:
        report["frozen_remaining_linear_hours"]=round(max(0,2132-saved)*worker["elapsed_seconds"]/saved/3600,2)
        report["eta_scope"]="Current frozen stage only, approximate; later cases may have different cost. No full-pipeline ETA inferred."
    return report


if __name__=="__main__":
    print(json.dumps(progress(),indent=2))
