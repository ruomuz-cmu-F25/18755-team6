"""Run the verified capacity study after the queued freight topology pipeline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
ROOT=Path(__file__).resolve().parents[1]


def save(path,value):
    """Atomically write ``value`` as JSON (temporary file, then rename)."""
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8");temporary.replace(path)


def main():
    """Wait for all freight markers, run the capacity study, then summarize.

    Checks the freight matrix has 5,460 policy units and the capacity test 18,720
    units from 36 models before calling summarize_three_domain.py.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freight-controller-pid",type=int,required=True)
    args=parser.parse_args();folder=ROOT/"outputs/freight_transfer_v1"
    state=ROOT/"outputs/capacity_pipeline_state.json"
    try:
        controller=psutil.Process(args.freight_controller_pid)
        if not any("run_freight_pipeline.py" in part for part in controller.cmdline()):raise RuntimeError("Unexpected controller PID")
    except psutil.NoSuchProcess:controller=None
    seals=["FROZEN_COMPLETE.json","FREIGHT_TRAIN_COMPLETE.json","REVERSE_COMPLETE.json"]
    while not all((folder/name).exists() for name in seals):
        if controller is None or not controller.is_running():
            save(state,dict(phase="upstream_failed",reason="Freight pipeline exited without complete seals",updated=time.time()))
            raise SystemExit(1)
        save(state,dict(phase="waiting_for_live_freight_pipeline",upstream_pid=controller.pid,controller_pid=os.getpid(),updated=time.time()))
        time.sleep(15)
    reverse=json.loads((folder/"REVERSE_COMPLETE.json").read_text())
    if reverse["total_saved_policy_units"]!=5460:raise RuntimeError("Freight matrix count mismatch")
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/"src"),PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    output=ROOT/"outputs/unified_capacity_v1"
    for attempt in range(1,4):
        command=[sys.executable,"-u","scripts/run_memory_guarded.py","--max-gb","2","--min-free-mb","400",
            "--pause-request","outputs/unified_capacity_pause.json","--log","outputs/unified_capacity_v1.log",
            "--","scripts/run_unified_capacity_runtime.py","--stage","all"]
        child=subprocess.Popen(command,cwd=ROOT,env=env)
        save(state,dict(phase="unified_capacity",attempt=attempt,guardian_pid=child.pid,controller_pid=os.getpid(),updated=time.time()))
        result=child.wait()
        if result==0 and (output/"TEST_COMPLETE.json").exists():break
        status=json.loads((ROOT/"outputs/unified_capacity_v1.log.status.json").read_text())
        if attempt==3 or not (result==75 or status.get("stop_reason") in ("Experiment memory limit exceeded","Critical system commit reserve","Critical system memory reserve")):
            save(state,dict(phase="failed",returncode=result,guard=status,updated=time.time()));raise SystemExit(result or 1)
        time.sleep(30)
    seal=json.loads((output/"TEST_COMPLETE.json").read_text())
    if seal["policy_units"]!=18720 or seal["models"]!=36:raise RuntimeError("Capacity matrix incomplete")
    subprocess.run([sys.executable,"scripts/summarize_three_domain.py"],cwd=ROOT,env=env,check=True)
    save(state,dict(phase="capacity_tests_complete",updated=time.time(),
        next_required="Inspect all final results, synthesize ablations and cascade evidence, and update presentation; goal remains active."))

if __name__=="__main__":main()
