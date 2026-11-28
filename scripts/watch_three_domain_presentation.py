"""Wait on live study controllers, then render the complete three-domain talk."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
ROOT=Path(__file__).resolve().parents[1]


def process(pid,script):
    try:
        result=psutil.Process(pid)
        if not any(script in arg for arg in result.cmdline()):raise RuntimeError("Unexpected upstream PID")
        return result
    except psutil.NoSuchProcess:return None


def save(path,value):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8");temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capacity-controller-pid',type=int,required=True)
    parser.add_argument('--airline-controller-pid',type=int,required=True)
    args=parser.parse_args()
    capacity=process(args.capacity_controller_pid,'run_capacity_pipeline.py')
    airline=(None if (ROOT/'outputs/conditional_recovery_memoryfix_v2/study/TEST_COMPLETE.json').exists()
        else process(args.airline_controller_pid,'run_recovery_pipeline.py'))
    state=ROOT/'outputs/three_domain_presentation_state.json'
    result_seal=ROOT/'deliverables/three_domain_results/SYNTHESIS_COMPLETE.json'
    test_seal=ROOT/'outputs/conditional_recovery_memoryfix_v2/study/TEST_COMPLETE.json'
    while not (result_seal.exists() and test_seal.exists()):
        if (not result_seal.exists() and (capacity is None or not capacity.is_running())) or (not test_seal.exists() and (airline is None or not airline.is_running())):
            save(state,dict(phase='upstream_incomplete',controller_pid=os.getpid(),updated=time.time()))
            raise SystemExit('Upstream controller exited without completed evidence')
        save(state,dict(phase='waiting_for_live_studies',controller_pid=os.getpid(),
            capacity_controller_pid=args.capacity_controller_pid,airline_controller_pid=args.airline_controller_pid,updated=time.time()))
        time.sleep(15)
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    save(state,dict(phase='rendering',controller_pid=os.getpid(),updated=time.time()))
    run=subprocess.run([sys.executable,'scripts/refresh_three_domain_presentation.py'],cwd=ROOT,env=env)
    save(state,dict(phase='rendered_requires_final_visual_review' if run.returncode==0 else 'failed',
        returncode=run.returncode,controller_pid=os.getpid(),updated=time.time()))
    raise SystemExit(run.returncode)

if __name__=='__main__':main()
