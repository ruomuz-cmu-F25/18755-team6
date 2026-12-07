"""Lossless on-disk daily frames for the original BTS episode loader.

The original loader/experiment files are intentionally unchanged. Per-day frames
retain row order, index, dtypes and values; airport ranking and flight IDs use
the same original _base_day method. Only a bounded set of base episodes is held.
"""
from collections import OrderedDict
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import pandas as pd
from .airline_experiments import BTSOperationalData

SCHEMA='lossless-daily-frames-v1'


def atomic_json(path,value):
    """Write JSON to a temporary file, then atomically replace the target."""
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temporary.replace(path)


def ensure_daily_cache(root, fingerprints, loader_hashes):
    """Build or verify a lossless per-day pickle cache of the BTS schedule.

    The cache directory is named by a hash of the data and loader fingerprints, so
    changed inputs never reuse a stale cache. Every daily frame is round-tripped
    and compared with exact pandas equality before the manifest is written.
    Returns the verified cache directory.
    """
    root=Path(root)
    identity=dict(schema=SCHEMA,data_sha256=fingerprints,loader_sha256=loader_hashes)
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    parent=root/'processed/2025_q2/daily_frame_cache'
    directory=parent/digest
    manifest=directory/'manifest.json'
    if manifest.exists():
        result=json.loads(manifest.read_text())
        if result['identity']!=identity:raise ValueError('Daily cache identity mismatch')
        for name,expected in result['files'].items():
            path=directory/name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError('Daily cache file missing or corrupted: '+name)
        return directory
    parent.mkdir(parents=True,exist_ok=True)
    # Incomplete builds live separately and never count as a valid cache.
    temporary=Path(tempfile.mkdtemp(prefix='building_',dir=parent))
    data=BTSOperationalData(root)
    data.demand.to_pickle(temporary/'demand.pkl.gz',compression='gzip')
    diagnostics=data.clock_diagnostics
    dates=[]
    for date,frame in data.schedule.groupby('FlightDate',sort=False):
        date=str(date)
        name=date+'.pkl.gz'
        frame.to_pickle(temporary/name,compression='gzip')
        restored=pd.read_pickle(temporary/name,compression='gzip')
        pd.testing.assert_frame_equal(frame,restored,check_exact=True)
        dates.append(date)
    rows=len(data.schedule)
    schedule_bytes=int(data.schedule.memory_usage(index=True,deep=True).sum())
    del data,frame,restored
    gc.collect()
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in temporary.iterdir() if p.is_file()}
    atomic_json(temporary/'manifest.json',dict(identity=identity,dates=dates,files=files,
        rows=rows,original_schedule_bytes=schedule_bytes,clock_diagnostics=diagnostics,
        verification='Every daily frame round-tripped with exact pandas frame equality. Original order/index/dtypes retained.'))
    if directory.exists():raise RuntimeError('Unexpected incomplete final cache directory')
    temporary.replace(directory)
    return directory


class DiskBTSOperationalData(BTSOperationalData):
    """BTSOperationalData that loads one day at a time from the verified cache.

    Keeps at most ``max_cached_days`` base episodes in memory (LRU). Results are
    identical to the in-memory loader; only peak memory use differs.
    """
    def __init__(self,cache_dir,root='data',max_cached_days=2):
        if max_cached_days<1:raise ValueError('Need at least one cached base day')
        self.root=Path(root)
        self.cache_dir=Path(cache_dir)
        self.manifest=json.loads((self.cache_dir/'manifest.json').read_text())
        self.clock_diagnostics=self.manifest['clock_diagnostics']
        self.demand=pd.read_pickle(self.cache_dir/'demand.pkl.gz',compression='gzip')
        self.schedule=None
        self._daily_cache=OrderedDict()
        self.max_cached_days=max_cached_days

    def _base_day(self,date,requests_per_episode,airport_limit):
        if date not in self.manifest['dates']:raise ValueError('Date outside verified daily cache: '+date)
        self.schedule=pd.read_pickle(self.cache_dir/(date+'.pkl.gz'),compression='gzip')
        try:return super()._base_day(date,requests_per_episode,airport_limit)
        finally:self.schedule=None

    def build_episode(self,scenario,requests_per_episode=150,airport_limit=20,departure_slots_per_hour=None):
        key=(scenario.date,requests_per_episode,airport_limit)
        if key in self._daily_cache:self._daily_cache.move_to_end(key)
        result=super().build_episode(scenario,requests_per_episode,airport_limit,departure_slots_per_hour)
        while len(self._daily_cache)>self.max_cached_days:self._daily_cache.popitem(last=False)
        return result
