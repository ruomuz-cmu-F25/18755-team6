"""Operational adapter: original experiment, lossless daily cache, safe pauses.

Original protocol/source hashes remain enforced by run_conditional_recovery.
Additional runtime hashes are recorded separately, never substituted for them.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import psutil
from threadpoolctl import threadpool_limits
import run_conditional_recovery as experiment
from transnet.disk_airline_data import ensure_daily_cache,DiskBTSOperationalData,atomic_json

ROOT=Path(__file__).resolve().parents[1]


def install_checkpoint_pause(runner,pause):
    original_atomic=runner.atomic_json
    def checkpoint_json(path,value):
        original_atomic(path,value)
        if pause and Path(pause).exists() and Path(path).name=='resume.json':
            print('RESOURCE_PAUSE: complete weights/RNG/history checkpoint saved',path,flush=True)
            raise SystemExit(75)
    runner.atomic_json=checkpoint_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    study=args.study.resolve()
    original=json.loads((study/'protocol.json').read_text())
    # The runtime adapter must not authorize any changed experimental source.
    for name,digest in original['code_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Original experimental source changed: '+name)
    inputs=experiment.data_fingerprints()
    if inputs!=original['data_sha256']:raise ValueError('Original data changed')
    source_hashes={name.replace(chr(92),'/'):digest for name,digest in original['code_sha256'].items()}
    loader={name:source_hashes[name] for name in ['src/transnet/airline_experiments.py','src/transnet/schedule_clock.py']}
    cache=ensure_daily_cache(ROOT/'data',inputs,loader)
    names=['scripts/run_conditional_low_memory.py','src/transnet/disk_airline_data.py']
    runtime=dict(schema='lossless-memory-adapter-v1',original_protocol_sha256=hashlib.sha256((study/'protocol.json').read_bytes()).hexdigest(),
        adapter_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names},
        cache=str(cache),cache_manifest_sha256=hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest(),
        max_cached_days=2,changes='Daily-frame storage and checkpoint-boundary pauses only; unchanged scenarios/features/objective/RNG/budget.')
    manifest=study/'runtime_adapter.json'
    if manifest.exists() and json.loads(manifest.read_text())!=runtime:raise ValueError('Runtime adapter changed; audit before continuing')
    atomic_json(manifest,runtime)
    print('LOSSLESS DAILY CACHE READY',cache,flush=True)
    if args.prepare_only:return
    experiment.BTSOperationalData=lambda:DiskBTSOperationalData(cache,ROOT/'data',max_cached_days=2)
    install_checkpoint_pause(experiment,os.environ.get('TRANSNET_PAUSE_REQUEST'))
    sys.argv=['run_conditional_recovery.py','--output',str(study),'--evaluate-test']
    with threadpool_limits(limits=1):experiment.main()


if __name__=='__main__':main()
