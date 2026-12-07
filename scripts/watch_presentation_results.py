"""Refresh the editable deck after the complete frozen recovery test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'deliverables/presentation_draft'
RUN=ROOT/'outputs/conditional_recovery_memoryfix_v2/study'


def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'refresh_watcher.lock'
    if lock.exists():
        try:
            previous=psutil.Process(int(lock.read_text()))
            if any('watch_presentation_results.py' in arg for arg in previous.cmdline()):return
        except (ValueError,psutil.NoSuchProcess):pass
        lock.unlink()
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as stream:stream.write(str(os.getpid()))
    def record(phase,**more):
        temp=OUT/'refresh_status.tmp'
        temp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),**more),indent=2))
        temp.replace(OUT/'refresh_status.json')
    try:
        while not (RUN/'TEST_COMPLETE.json').exists():
            record('waiting_for_complete_independent_test');time.sleep(60)
        record('refreshing_from_frozen_test')
        with (OUT/'refresh.log').open('a',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,str(ROOT/'scripts/refresh_final_presentation.py'),'--final-only'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        record('completed' if code==0 else 'failed',returncode=code)
    except Exception as error:record('failed',error=repr(error));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
