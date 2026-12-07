"""Continue after the live freight frozen worker, then train and reverse-transfer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
ROOT=Path(__file__).resolve().parents[1]


def save(path, value):
    """Atomically write ``value`` as JSON (temporary file, then rename)."""
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def main():
    """Wait for the frozen freight stage, then run freight-train and reverse.

    Each stage runs under run_memory_guarded.py (2 GB) and is retried up to three
    times after a memory stop. A stage whose completion marker exists is skipped.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-worker-pid",required=True,type=int)
    args=parser.parse_args()
    output=ROOT/"outputs/freight_transfer_v1"
    state=ROOT/"outputs/freight_pipeline_state.json"
    env=os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/"src"),PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    try:
        worker=psutil.Process(args.frozen_worker_pid)
        if not any("run_freight_transfer.py" in part for part in worker.cmdline()):
            raise RuntimeError("PID does not identify the expected frozen worker")
    except psutil.NoSuchProcess:
        worker=None
    while not (output/"FROZEN_COMPLETE.json").exists():
        if worker is None or not worker.is_running():
            save(state,dict(phase="frozen_failed",reason="Verified worker exited without completion",updated=time.time()))
            raise SystemExit(1)
        save(state,dict(phase="waiting_for_live_frozen",worker_pid=worker.pid,controller_pid=os.getpid(),updated=time.time()))
        time.sleep(15)
    complete=json.loads((output/"FROZEN_COMPLETE.json").read_text())
    if complete["expected_policy_units"]!=2132 or complete["total_saved_policy_units"]<2132:
        raise RuntimeError("Incoming frozen matrix is incomplete")
    for stage,script,seal in [("freight-train","scripts/run_freight_source.py","FREIGHT_TRAIN_COMPLETE.json"),
                              ("reverse","scripts/run_freight_transfer.py","REVERSE_COMPLETE.json")]:
        if (output/seal).exists():continue
        log=f"outputs/freight_{stage}.log"
        for attempt in range(1,4):
            command=[sys.executable,"-u","scripts/run_memory_guarded.py","--max-gb","2",
                "--min-free-mb","400","--log",log]
            if stage=="freight-train":
                command.extend(["--pause-request","outputs/freight_training_pause.json"])
            command.extend(["--",script,"--stage",stage])
            child=subprocess.Popen(command,cwd=ROOT,env=env)
            save(state,dict(phase=stage,attempt=attempt,guardian_pid=child.pid,controller_pid=os.getpid(),updated=time.time()))
            code=child.wait()
            if code==0 and (output/seal).exists():break
            status=json.loads((ROOT/(log+".status.json")).read_text())
            retry=(code==75 or status.get("stop_reason") in ("Experiment memory limit exceeded","Critical system commit reserve","Critical system memory reserve"))
            if not retry or attempt==3:
                save(state,dict(phase="failed",stage=stage,returncode=code,guard=status,updated=time.time()))
                raise SystemExit(code or 1)
            time.sleep(30)
    save(state,dict(phase="topology_freight_complete",controller_pid=os.getpid(),updated=time.time(),
        next_required="Unified capacity cross-domain training/testing and final ablation/cascade synthesis remain."))

if __name__=="__main__":main()
