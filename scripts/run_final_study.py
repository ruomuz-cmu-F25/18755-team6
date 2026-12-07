"""One entry point for the transfer, capacity recovery and cascading failure studies."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STUDIES = (("transfer", "run_complete_transfer.py", "configs/final_transfer_v2.json"),
           ("cascade", "run_cascade_study.py", "configs/final_cascade.json"),
           ("capacity", "run_complete_capacity.py", "configs/final_capacity_v2.json"))


def main():
    """Run the selected stages as subprocesses with logs and status files.

    Every selected stage passes its --check-only preflight before any training
    starts. Each stage writes <output>/<stage>.log and <stage>_process.json and must
    leave a COMPLETED.json. With --stage all, the cascade audit and paired evidence
    build run last and STUDY_COMPLETE.json is written only after both succeed.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/final_study_v2"))
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--stage",choices=["all","transfer","capacity","cascade"],default="all")
    args=parser.parse_args()
    env=os.environ.copy()
    env["PYTHONPATH"]=str(ROOT/"src")
    env["PYTHONIOENCODING"]="utf-8"
    env["PYTHONDONTWRITEBYTECODE"]="1"
    output=(ROOT/args.output).resolve()
    selected=[row for row in STUDIES if args.stage in ("all",row[0])]
    # Validate every selected study before spending time on either training run.
    for name,script,config in selected:
        subprocess.run([sys.executable,str(ROOT/"scripts"/script),"--config",config,"--check-only"],
                       cwd=ROOT,env=env,check=True)
    if args.check_only:
        print("All selected preflight checks passed. No experiments were run.")
        return
    output.mkdir(parents=True,exist_ok=True)
    for name,script,config in selected:
        command=[sys.executable,str(ROOT/"scripts"/script),"--config",config,"--output",str(output/name)]
        with (output/f"{name}.log").open("a",encoding="utf-8") as log:
            log.write("\nRUN: "+str(command)+"\n");log.flush()
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            started=time.time()
            state_path=output/f"{name}_process.json"
            def record_state(status,code=None):
                temporary=state_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(dict(status=status,pid=process.pid,started_unix=started,
                    elapsed_seconds=round(time.time()-started,2),returncode=code,command=command),indent=2),encoding="utf-8")
                temporary.replace(state_path)
            record_state("running")
            try:
                for line in process.stdout:
                    print(line,end="",flush=True);log.write(line);log.flush()
                returncode=process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                record_state("interrupted",process.returncode)
                raise
            record_state("completed" if returncode==0 else "failed",returncode)
            with (output/f"{name}.log").open("a",encoding="utf-8") as status_log:
                status_log.write(f"\nPROCESS_EXIT: {returncode}; elapsed seconds: {time.time()-started:.2f}\n")
            if returncode:
                raise SystemExit(f"{name} failed with code {returncode}; see {output/name}.log. No completion claimed.")
        if not (output/name/"COMPLETED.json").is_file():
            raise RuntimeError(f"{name} exited without a completion manifest")
    if args.stage=="all":
        sys.path.insert(0,str(ROOT/"src"))
        from transnet.study_evidence import build_evidence
        sys.path.insert(0,str(ROOT/"scripts"))
        from run_cascade_study import audit_cascade
        audit_cascade(output/"cascade")
        build_evidence(output)
        record={name:json.loads((output/name/"COMPLETED.json").read_text()) for name,_,_ in STUDIES}
        record["evidence_audit_sha256"]=hashlib.sha256((output/"evidence/AUDIT_PASSED.json").read_bytes()).hexdigest()
        temporary=output/"STUDY_COMPLETE.tmp"
        temporary.write_text(json.dumps(record,indent=2),encoding="utf-8")
        temporary.replace(output/"STUDY_COMPLETE.json")
        print("ALL STUDIES COMPLETE:",output)


if __name__=="__main__":
    main()
