"""Refresh draft evidence, editable slides, PDF and method preview; never trains."""
import argparse
import json
from pathlib import Path
import subprocess
import shutil
import sys
from build_presentation_evidence import extract,ROOT,RUN,OUT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-only',action='store_true')
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--build-dir',type=Path)
    args=parser.parse_args()
    data=extract(run=args.run)
    if args.final_only and not data['recovery_final']:
        raise SystemExit('Complete independent test is required; draft remains unchanged.')
    target=args.output.resolve() if args.output else ROOT/'deliverables/final_results/presentation' if args.final_only else OUT
    target.mkdir(parents=True,exist_ok=True)
    if target!=OUT:shutil.copy2(OUT/'speaker_notes.txt',target/'speaker_notes.txt')
    (target/'evidence.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    runtime_path=ROOT/'.codex-build/final_presentation/runtime.json'
    runtime=json.loads(runtime_path.read_text(encoding='utf-8'))
    if not Path(runtime['node']).exists():raise FileNotFoundError('Bundled presentation runtime unavailable; see reproduction notes.')
    command=[runtime['node'],str(ROOT/'scripts/build_final_presentation.mjs'),'--evidence',str(target/'evidence.json'),'--output',str(target)]
    if args.build_dir:command+=['--build-dir',str(args.build_dir.resolve())]
    elif args.final_only:command+=['--build-dir',str(ROOT/'.codex-build/final_presentation/complete_test_build')]
    subprocess.run(command,cwd=ROOT,check=True)
    print('Refreshed presentation; final test included:',data['recovery_final'])


if __name__=='__main__':main()
