"""Check warm-cache real training outputs against the original three-case probe."""
import json
from pathlib import Path
import time
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from transnet.disk_airline_data import DiskBTSOperationalData
from transnet.conditional_recovery import ConditionalQPolicy,rollout
from transnet.formal_training import load_operational_split
from run_conditional_recovery import episode,training_cases

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'outputs/conditional_recovery_memoryfix_v2/study'


def main():
    runtime=json.loads((STUDY/'runtime_adapter.json').read_text())
    data=DiskBTSOperationalData(runtime['cache'],ROOT/'data',max_cached_days=2)
    c=json.loads((ROOT/'configs/conditional_recovery_v1.json').read_text())
    rng=np.random.default_rng(500042)
    plan=[{**case,'spare_fraction':float(rng.choice(c['spare_fractions']))} for case in training_cases(load_operational_split(),c,42)]
    model=ConditionalQPolicy(42)
    original=json.loads((ROOT/'outputs/crash_diagnosis_20261126/real_case_probe_results.json').read_text())
    results=[]
    for index,case in enumerate(plan[:3]):
        start=time.monotonic()
        result=rollout(*episode(data,case['scenario'],c,case['capacity_loss'],case['spare_fraction']),
            'pooled_batch',model,True,max(.03,.3*(1-(index+1)/c['episodes'])))
        for key in ['utility','service_rate','requested_passengers','served_passengers','teacher_queries']:
            if result[key]!=original[index][key]:raise ValueError('Warm-cache episode changed: '+key)
        info=psutil.Process().memory_info()
        results.append(dict(episode=index+1,seconds=time.monotonic()-start,
            private_bytes=getattr(info,'private',info.rss),cached_days=len(data._daily_cache),**result))
        print(json.dumps(results[-1]),flush=True)
    path=ROOT/'outputs/memory_optimization_20261127/warm_probe_results.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(exact_original_outputs=True,episodes=results),indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
