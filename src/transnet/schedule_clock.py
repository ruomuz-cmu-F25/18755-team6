"""Put domestic BTS local scheduled times on a common relative clock.

CRS elapsed duration supplies airport offset differences. A maximum-support
spanning forest avoids importing airport-ID features into the learning model.
Only offsets modulo a day are identified; each component has an arbitrary anchor.
This reconstructs a daily domestic timetable, not dated absolute UTC events.
"""
from __future__ import annotations
import networkx as nx
import numpy as np
import pandas as pd


def clock_minutes(series):
    values=pd.to_numeric(series,errors="coerce")
    hours=np.floor(values/100)
    minutes=values%100
    valid=((hours<24)&(hours>=0)&(minutes<60)) | (values==2400)
    return (hours*60+minutes).where(valid)


def align_schedule_clock(schedule):
    frame=schedule.copy()
    departure=clock_minutes(frame.CRSDepTime)
    arrival=clock_minutes(frame.CRSArrTime)
    elapsed=pd.to_numeric(frame.CRSElapsedTime,errors="coerce")
    valid=departure.notna() & arrival.notna() & elapsed.gt(0) & elapsed.lt(1440)
    excluded_invalid=int((~valid).sum())
    frame=frame.loc[valid].copy()
    departure,arrival,elapsed=departure.loc[valid],arrival.loc[valid],elapsed.loc[valid]
    delta=((arrival-departure-elapsed+720)%1440-720).round().astype(int)
    evidence=frame[["Origin","Dest"]].assign(delta=delta)
    counts=evidence.groupby(["Origin","Dest","delta"]).size().reset_index(name="count")
    counts=counts.sort_values("count",ascending=False).drop_duplicates(["Origin","Dest"])
    forest=nx.Graph()
    forest.add_nodes_from(sorted(set(frame.Origin)|set(frame.Dest)))
    groups=nx.utils.UnionFind(forest.nodes)
    # Kruskal's maximum-support forest. Airport offsets are estimated only from
    # observed schedule identities, never from a hand-entered timezone guess.
    for row in counts.itertuples():
        if groups[row.Origin] != groups[row.Dest]:
            groups.union(row.Origin,row.Dest)
            forest.add_edge(row.Origin,row.Dest,origin=row.Origin,delta=int(row.delta))
    offsets={}
    for anchor in sorted(forest):
        if anchor in offsets:
            continue
        offsets[anchor]=0
        pending=[anchor]
        while pending:
            current=pending.pop()
            for nxt,attributes in forest[current].items():
                if nxt in offsets:
                    continue
                sign=1 if current==attributes["origin"] else -1
                offsets[nxt]=offsets[current]+sign*attributes["delta"]
                pending.append(nxt)
    expected=frame.Dest.map(offsets)-frame.Origin.map(offsets)
    error=((delta-expected+720)%1440-720).abs()
    consistent=error<=1
    if not len(frame) or consistent.mean()<.995:
        raise ValueError("Schedule offset constraints are inconsistent; do not run invalid timetable experiments")
    removed=int((~consistent).sum())
    frame["departure"]=departure-frame.Origin.map(offsets)
    frame["arrival"]=frame.departure+elapsed
    frame=frame.loc[consistent].copy()
    diagnostics={"rows":len(frame),"invalid_time_rows_excluded":excluded_invalid,
        "inconsistent_offset_rows_excluded":removed,"airport_relative_offsets_minutes":offsets,
        "clock":"common relative domestic schedule clock; component anchor arbitrary; duration from CRSElapsedTime"}
    return frame,diagnostics
