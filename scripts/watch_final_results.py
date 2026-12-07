"""Lightweight one-shot result builder after full testing; no training changes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/conditional_recovery_memoryfix_v2/study'
OUT=ROOT/'deliverables/final_results'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'watcher.lock'
    if lock.exists():
        try:
            old=psutil.Process(int(lock.read_text()))
            if any('watch_final_results.py' in arg for arg in old.cmdline()):return
        except (ValueError,psutil.NoSuchProcess):pass
        lock.unlink()
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as stream:stream.write(str(os.getpid()))
    def record(phase,**more):
        temp=OUT/'watcher_status.tmp'
        temp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),**more),indent=2))
        temp.replace(OUT/'watcher_status.json')
    try:
        while not (RUN/'TEST_COMPLETE.json').exists():
            record('waiting_for_complete_test');time.sleep(60)
        record('building_results')
        env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src');env['OPENBLAS_NUM_THREADS']='1'
        with (OUT/'build.log').open('a',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,str(ROOT/'scripts/prepare_conditional_results.py'),
                '--run',str(RUN),'--output',str(OUT)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record('completed' if code==0 else 'failed',returncode=code)
    except Exception as error:record('failed',error=repr(error));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
