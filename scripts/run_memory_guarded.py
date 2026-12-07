"""Memory-monitored child process with optional checkpoint-boundary pausing.
The monitor samples each second; it is not a hard OS allocation cap.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from transnet.memory_pressure import commit_headroom_bytes,pressure_action


def main():
    """Run a child Python command and stop or pause it under memory pressure.

    Every second it sums private memory of the child tree. It stops the child if
    that exceeds --max-gb, or if free RAM (Windows: commit headroom) drops below a
    256 MiB critical reserve. When free RAM stays below --min-free-mb for 5 s, it
    writes the --pause-request file so the child saves a checkpoint and exits with
    code 75 (without --pause-request the run is stopped instead).
    Status goes to <log>.status.json. Exit code: the child's code, 75 for a
    completed pause, or 1 when the guard stopped the run.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-gb',type=float,default=3.)
    parser.add_argument('--min-free-mb',type=float,default=600.)
    parser.add_argument('--pause-request',type=Path)
    parser.add_argument('--strict-ram-reserve',action='store_true')
    parser.add_argument('--grace-seconds',type=float,default=120.)
    parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.command[:1]==['--']:args.command=args.command[1:]
    if not args.command or args.max_gb<=0 or args.min_free_mb<0:parser.error('Invalid command/limits')
    env=os.environ.copy()
    env.update(PYTHONPATH=str(Path.cwd()/'src'),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if args.pause_request:
        args.pause_request=args.pause_request.resolve()
        args.pause_request.unlink(missing_ok=True)
        env['TRANSNET_PAUSE_REQUEST']=str(args.pause_request)
    args.log.parent.mkdir(parents=True,exist_ok=True)
    state=args.log.with_suffix(args.log.suffix+'.status.json')
    peak=0;reason=None;started=time.time();last_record=0.;low_since=None;requested_at=None
    def stop():
        try:
            parent=psutil.Process(process.pid);members=parent.children(recursive=True)+[parent]
            for member in members:
                try:member.terminate()
                except psutil.NoSuchProcess:pass
            _,alive=psutil.wait_procs(members,timeout=5)
            for member in alive:
                try:member.kill()
                except psutil.NoSuchProcess:pass
        except psutil.NoSuchProcess:pass
    def record(status,**more):
        payload=dict(status=status,pid=process.pid,elapsed_seconds=round(time.time()-started,1),
                     peak_private_bytes=peak,command=args.command,log=str(args.log),**more)
        temp=state.with_suffix(state.suffix+'.tmp')
        temp.write_text(json.dumps(payload,indent=2),encoding='utf-8');temp.replace(state)
    with args.log.open('a',encoding='utf-8') as log:
        log.write('\nGUARDED_RUN '+json.dumps(args.command)+'\n');log.flush()
        process=subprocess.Popen([sys.executable,'-u',*args.command],env=env,stdout=log,stderr=subprocess.STDOUT)
        print('Experiment PID',process.pid,flush=True)
        try:
            while process.poll() is None:
                try:
                    parent=psutil.Process(process.pid);used=0
                    for member in [parent]+parent.children(recursive=True):
                        info=member.memory_info();used+=getattr(info,'private',info.rss)
                    peak=max(peak,used);free=psutil.virtual_memory().available;now=time.time()
                    headroom=commit_headroom_bytes()
                    action=pressure_action(used,free,headroom,args.max_gb*1024**3,args.min_free_mb*1024**2,args.strict_ram_reserve)
                    if action and action!='request_pause':reason=action
                    elif action=='request_pause':
                        if low_since is None:low_since=now
                        if not args.pause_request:reason='System available memory below reserve'
                        elif now-low_since>=5 and requested_at is None:
                            args.pause_request.parent.mkdir(parents=True,exist_ok=True)
                            args.pause_request.write_text(json.dumps(dict(requested_unix=now)),encoding='utf-8')
                            requested_at=now
                            print('Low RAM: requesting pause at next complete checkpoint.',flush=True)
                    else:low_since=None
                    if requested_at is not None and now-requested_at>args.grace_seconds:
                        reason='Checkpoint pause grace period exceeded'
                    if now-last_record>=10 or reason:
                        record('pause_requested' if requested_at else 'running',private_bytes=used,
                               available_bytes=free,commit_headroom_bytes=headroom,stop_reason=reason);last_record=now
                    if reason:stop();break
                except psutil.NoSuchProcess:pass
                time.sleep(1)
        except KeyboardInterrupt:reason='Interrupted by user';stop()
        code=process.wait()
    if code==75 and reason is None:reason='Checkpoint pause completed'
    record('paused' if code==75 else 'stopped' if reason else 'completed' if code==0 else 'failed',
           returncode=code,stop_reason=reason)
    print('Exit:',code,'reason:',reason,'peak private bytes:',peak,flush=True)
    return 75 if code==75 else 1 if reason else code


if __name__=='__main__':sys.exit(main())
