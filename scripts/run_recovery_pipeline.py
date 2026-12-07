"""Verified low-memory recovery with checkpoint-aware automatic resumption."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/conditional_recovery_memoryfix_v2'
STUDY=OUT/'study'
RESOURCE_REASONS={'Checkpoint pause completed','Critical system memory reserve','Critical system commit reserve',
                  'System available memory below reserve','Checkpoint pause grace period exceeded'}


def retryable_resource_stop(status):
    """True if the guard stopped for memory reasons (safe to resume) or paused (code 75)."""
    return status.get('returncode')==75 or status.get('stop_reason') in RESOURCE_REASONS


def progress_signature(study):
    """Episode counters of all resumable models; used to detect a stalled retry loop."""
    result=[]
    for path in sorted((Path(study)/'models').glob('*/resume.json')):
        value=json.loads(path.read_text())
        result.append((path.parent.name,value['episode']))
    return tuple(result)


def main():
    """Resume the timetable study in phases under the memory guard.

    Phases: test suite, daily-cache preparation and a warm-cache probe (skipped if
    the code hash matches memory_verification.json), then the full study. A
    resource stop waits for free RAM and resumes from the last checkpoint; budgets
    are never reset. A lock file prevents two controllers.
    """
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'pipeline.lock'
    if lock.exists():
        try:
            owner=psutil.Process(int(lock.read_text()))
            if any('run_recovery_pipeline.py' in arg for arg in owner.cmdline()):
                print('Existing recovery controller; no duplicate launched.',flush=True);return 1
        except (psutil.NoSuchProcess,ValueError):pass
        lock.unlink()
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(descriptor,'w') as stream:stream.write(str(os.getpid()))
    def record(phase,**more):
        value=dict(phase=phase,pipeline_pid=os.getpid(),updated_unix=time.time(),**more)
        temp=OUT/'pipeline_state.tmp';temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
        temp.replace(OUT/'pipeline_state.json');print(json.dumps(value),flush=True)
    def wait_ram(required,stage):
        stable=None
        while True:
            if (OUT/'STOP_PIPELINE').exists():
                record('stopped_by_request');return False
            free=psutil.virtual_memory().available/1024**3
            if free>=required:
                if stable is None:stable=time.monotonic()
                if time.monotonic()-stable>=15:return True
            else:stable=None
            record('waiting_for_memory',next_phase=stage,available_ram_gib=round(free,2),
                   required_ram_gib=round(required,2),resume_progress=progress_signature(STUDY))
            time.sleep(10)
    def competitors():
        for process in psutil.process_iter(['pid','name','cmdline']):
            if process.pid==os.getpid() or 'python' not in (process.info['name'] or '').lower():continue
            if any(Path(arg).name in ['run_conditional_low_memory.py','run_conditional_recovery.py',
                    'run_complete_capacity.py','run_final_study.py'] for arg in process.info['cmdline'] or []):
                return process.pid
        return None
    def phase(name,command,required):
        no_progress=0
        while True:
            if not wait_ram(required+.25*min(no_progress,3),name):return False
            other=competitors()
            if other:
                record('blocked',reason='Another experiment is running',other_pid=other);return False
            before=progress_signature(STUDY)
            record(name,resume_progress=before)
            log=OUT/(name+'.log');request=OUT/(name+'_pause.json')
            code=subprocess.call([sys.executable,'scripts/run_memory_guarded.py','--max-gb','3',
                '--pause-request',str(request),'--log',str(log),'--',*command])
            status=json.loads(log.with_suffix(log.suffix+'.status.json').read_text())
            if code==0:return True
            if not retryable_resource_stop(status):
                record('failed',failed_phase=name,returncode=code,detail=status);return False
            after=progress_signature(STUDY)
            no_progress=no_progress+1 if before==after else 0
            record('paused_for_memory',next_phase=name,resume_progress=after,
                   retry_after_resource_recovery=True,no_progress_attempts=no_progress,detail=status)
            # No test reruns or budget resets after a resource pause.
            time.sleep(30 if no_progress<3 else 120)
    try:
        protocol=STUDY/'protocol.json'
        tracked=list((ROOT/'src/transnet').glob('*.py'))+[ROOT/'scripts'/name for name in
            ['run_conditional_low_memory.py','run_conditional_recovery.py','probe_low_memory_recovery.py','run_memory_guarded.py','run_recovery_pipeline.py']]
        tracked+=list((ROOT/'tests').glob('test_*.py'))+[protocol]
        verification_hash=hashlib.sha256(''.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tracked)).encode()).hexdigest()
        gate=OUT/'memory_verification.json'
        verified=gate.exists() and json.loads(gate.read_text()).get('source_sha256')==verification_hash
        if not verified:
            tests=['-m','pytest','-q','-p','no:cacheprovider','--basetemp','tmp/low_memory_full_suite','-W','error::RuntimeWarning']
            if not phase('memory_tests',tests,1.):return 1
            prepare=['scripts/run_conditional_low_memory.py','--study',str(STUDY),'--prepare-only']
            if not phase('cache_preparation',prepare,2.):return 1
            if not phase('warm_cache_probe',['scripts/probe_low_memory_recovery.py'],1.5):return 1
            probe_status=json.loads((OUT/'warm_cache_probe.log.status.json').read_text())
            gate.write_text(json.dumps(dict(source_sha256=verification_hash,
                warm_peak_private_bytes=probe_status['peak_private_bytes']),indent=2))
        measured=json.loads(gate.read_text())['warm_peak_private_bytes']/1024**3
        required=max(1.25,measured+.9)
        if not phase('full_study_low_memory',['scripts/run_conditional_low_memory.py','--study',str(STUDY)],required):return 1
        record('completed',test_manifest=str(STUDY/'TEST_COMPLETE.json'))
        return 0
    except Exception as error:
        record('failed',error=repr(error));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':sys.exit(main())
