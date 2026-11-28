# Progress and next steps

Last updated: 2026-11-26.

## Done

### Data
- Downloaded BTS on-time data (April–June 2025), DB1B (2025 Q2) and T-100 segment data (April–June 2025, seats and passengers).
- Downloaded the TfL Unified API stations, lines, route sequences and 36 timetables, plus the TfL NUMBAT 2025 Tue–Thu passenger-count workbook.
- All sources and download notes are in `data/SOURCES.md`.

### Network edge tables (shared schema)
- Every network uses the same columns: `origin, destination, capacity, load, cost, delay, available`. `src/transnet/edge_tables.py` adds normalized columns, scaling cost and delay so a typical trip costs about 1.
- Airline: `scripts/build_airline_edges.py` writes `data/processed/airline/airline_edges.csv` (345 airports, 6,453 routes). T-100 seats give capacity and passengers give load; on-time data gives block time and delay.
- TfL: `scripts/build_tfl_domain.py` writes `data/processed/tfl/tube_edges.csv` (270 stations, 727 links). NUMBAT gives AM-peak load and train frequency; timetables give run time (88% matched, median used otherwise).
- Freight: `scripts/build_freight_edges.py` is ready, but there is no input data yet (see Next steps).

### Environment, teacher and student
- `src/transnet/static_flow_domain.py` runs 10 requests per episode on one network. It models capacity filling, congestion delay (BPR), edges failing and recovering during the episode, delayed (stale) information, a 2-hop view and feature masking.
- The teacher plans on the full network state (Dijkstra). It provides a best action and a soft distribution over actions.
- The student (`src/transnet/local_policy.py`) sees only its local edges. Guidance modes: none, margin imitation, soft distillation.

### Experiments
- `src/transnet/generalization.py` holds the shared training and evaluation code: OD train/validation/test split, disruption conditions, metrics, and recovery ratio.
- The objective is `service − 0.25 × (cost + delay + congestion)`. The 0.25 weights are a placeholder for the team to agree on.
- `scripts/run_generalization.py` trains on each network alone and on all combined, then tests on every network.
- `scripts/run_ablation.py` runs 3 guidance modes × 4 information levels × 3 seeds.
- The results are in `outputs/tables/generalization_summary.csv` and `outputs/tables/ablation_summary.csv`. The matching figures are `outputs/figures/generalization.png` and `outputs/figures/ablation.png`.
- `tests/test_generalization.py` adds 7 tests; all 34 tests pass.

## Current results (2,000 training episodes, 3 seeds)

| Trained on | Tested on | Student (service / objective) | Greedy | Teacher |
| --- | --- | --- | --- | --- |
| airline | TfL (unseen network) | 0.49 / 0.15 | 0.54 / 0.19 | 0.71 / 0.34 |
| TfL | TfL (held-out trips) | 0.52 / 0.17 | 0.51 / 0.16 | 0.68 / 0.31 |
| TfL | airline (unseen network) | 0.74 / 0.11 | 0.77 / 0.17 | 0.77 / 0.21 |

- The student roughly ties the greedy local rule and stays well below the teacher on TfL.
- On the airline network, all policies serve about the same demand because most airport pairs have direct flights.
- In the ablation, guidance mode changes the TfL objective by at most 0.01. Hiding capacity, load and delay lowers it slightly, from 0.097 to 0.083.

## Next steps

1. **Strengthen the student.** The encoder layer is fixed, so only the last layers learn. Make the encoder trainable, run more episodes (for example 10,000), then rerun both experiment scripts.
2. **Freight data.** The UNCTAD file in `data/raw/unctad/` is a regional summary with no origin column, so it cannot form a network. Export a bilateral table (origin country × destination country, freight rate, traded quantity) and run `scripts/build_freight_edges.py` with its column names. The experiments then include freight automatically.
3. **Agree on objective weights.** The weights are in `OBJECTIVE_WEIGHTS` in `src/transnet/generalization.py`.
4. **Clean up older scripts.** The new runners supersede `scripts/train_unified_local_policy.py` and `scripts/train_formal_static_domain.py`. Delete them if the team agrees.
5. **Regenerated outputs.** Rerunning `transnet.experiments` changed 8 committed files in `outputs/` (6,024 vs 6,088 edges; capacity columns renamed to frequency). Keep them, or restore them with `git checkout outputs/`.
6. **Commit.** None of this work is committed yet.

## How to reproduce

```
python scripts/build_t100_capacity.py
python scripts/build_airline_edges.py
python scripts/build_tfl_domain.py
python scripts/run_generalization.py
python scripts/run_ablation.py
pytest
```
