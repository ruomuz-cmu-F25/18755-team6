# TransNet

Reproducible resilience analysis for a directed, weighted U.S. airline network. The study compares random and betweenness-targeted airport failures, then compares random versus centrality-priority airport repair.

## Quick start

1. Install the project and dependencies: `python -m pip install -e .`.
2. Put a BTS on-time-performance CSV in `data/raw/` (or reference it with an absolute path).
3. Run:

```powershell
python -m transnet.experiments --input data/raw/your_bts_file.csv
```

The input must include `ORIGIN` and `DEST`. Delay and distance columns are optional; the pipeline recognizes common BTS names such as `ARR_DELAY`, `DEP_DELAY`, `DISTANCE`, and `CANCELLED`.

## Outputs

- `data/processed/routes.csv` and `data/processed/airline_graph.gpickle`
- `outputs/tables/baseline_statistics.csv` and `outputs/tables/top_airports.csv`
- `outputs/experiment_summary.csv` plus the repeated-run summary `outputs/tables/experiment_summary_aggregated.csv`
- `outputs/figures/network.png`, a readable high-traffic backbone view (top 45 airports and 120 busiest routes), plus `bottleneck_airports.png`, `disruption_comparison.png`, and `recovery_comparison.png`
- `outputs/tables/key_findings.md`, an automatically generated interpretation of bottlenecks, targeted vulnerability, and repair results

## Metrics and assumptions

Each directed route is weighted by observed flight count, which is used as a capacity proxy. Mean arrival delay and distance are retained as route attributes. Efficiency is calculated on the undirected projection with inverse-hop shortest paths, so it captures structural reachability rather than travel time. Reachability is the fraction of a fixed, seedable sample of baseline origin-destination airport pairs that remains connected by a directed path after an intervention.

Synthetic failures are comparative scenarios, not reconstructions of historical incidents.

## Teacher-student routing prototype

After creating the baseline graph, run `python -m transnet.teacher_student`. The global teacher uses complete post-disruption topology to produce minimum composite-cost routes. The student receives teacher demonstrations, then trains a tabular Q-learning policy that selects only from its currently available outgoing routes using its current airport and requested destination.

This produces `outputs/teacher_student_summary.csv`, `outputs/tables/teacher_student_aggregated.csv`, `outputs/tables/teacher_student_findings.md`, and `outputs/figures/teacher_student_comparison.png`, covering random and targeted disruptions at 1%, 5%, 10%, and 15% airport removal. It is a transparent local-policy prototype, not a GNN and not evidence of cross-network generalization.

## Aligned capacity and demand tables

For the historical 2025-Q2 extension, build separate direct-route supply and OD-demand tables with:

```powershell
python -m transnet.capacity_demand --on-time data/raw/bts_2025_q2/ontime/*.zip --db1b-market data/raw/bts_2025_q2/db1b/Origin_and_Destination_Survey_DB1BMarket_2025_2.zip
```

This writes `data/processed/2025_q2/route_supply.csv` and `data/processed/2025_q2/od_demand.csv`. DB1B is a quarterly 10% ticket-sample demand proxy and may include itineraries with connections, so it remains an OD table rather than being forced onto direct edges. `route_supply.csv` currently labels operated flight counts as a capacity proxy. It must be supplemented with T-100 seat data before claiming true seat capacity.

Run `python -m transnet.capacity_demand_analysis` after creating those files. It writes `outputs/tables/capacity_demand_alignment_summary.csv`, `outputs/tables/top_direct_route_relative_load.csv`, and `outputs/figures/capacity_demand_alignment.png`. The chart is an alignment diagnostic, not a load-factor estimate: its demand axis uses the DB1B sample and its supply axis is flight count until T-100 seats are available.

## Operational-resilience extension

`src/transnet/operational_resilience.py` provides the validated core for the next phase: airport failures cancel time-stamped flights, tail-number rotations propagate delays, and `solve_global_teacher` exactly solves a finite-horizon, seat-constrained passenger-itinerary assignment with a mixed-integer optimizer. The exact teacher guarantee applies only to the documented timetable, itinerary set, capacities, and utility function. The full method and its data limits are in `docs/operational_resilience_approach.md`.

Run `python scripts/train_operational_prototype.py` to execute the controlled multi-request training check. Its JSON output is explicitly synthetic and is not an airline result.

## Cross-network generalization (airline, TfL, freight)

All networks share one edge-table schema (`src/transnet/edge_tables.py`) and one environment (`src/transnet/static_flow_domain.py`), so a single local student can be trained on some networks and tested on others. The student never sees node IDs or a domain label, only six per-edge features: remaining capacity, load, delay, cost, availability, and progress toward the destination.

Build the edge tables (after the 2025 Q2 BTS steps above):

```powershell
python scripts/build_t100_capacity.py      # T-100 seats and passengers per route
python scripts/build_airline_edges.py      # data/processed/airline/airline_edges.csv
python scripts/build_tfl_domain.py         # data/processed/tfl/tube_edges.csv (NUMBAT + timetables)
python scripts/build_freight_edges.py <bilateral_lanes.csv> --origin-col ... --destination-col ... --cost-col ... --volume-col ...
```

| Network | Capacity | Load | Cost | Delay |
| --- | --- | --- | --- | --- |
| Airline (345 airports, 6,453 routes) | T-100 seats | T-100 passengers | scheduled block time | mean positive arrival delay |
| TfL Underground (270 stations, 727 links) | NUMBAT trains x max passengers per train | NUMBAT AM-peak link load | timetable run time | none (congestion only) |
| Freight (waiting for bilateral UNCTAD data) | given column or max lane volume | traded volume | freight rate | given column or none |

Cost and delay are divided by the median shortest-path trip cost of each network, so one typical trip costs about 1 everywhere.

**Environment.** Each episode routes 10 requests through one disrupted network. Each traversal adds load. An edge at full capacity cannot be used. Congestion adds BPR-style delay (`cost x 0.15 x load^4`). During an episode, edges fail and recover at random (`dynamic_rate`), and loads receive small shocks. With `info_delay = k`, the student observes the network as it was k steps earlier; choosing an edge that has since failed wastes the step.

**Teacher and guidance.** The teacher plans on the full current state: its cost-to-go for each action comes from Dijkstra over all usable edges. Guidance options are `none` (pure Q-learning), `margin` (hinge imitation of the teacher's best action), and `soft` (cross-entropy distillation toward the softmax of the teacher's cost-to-go). The student acts alone at test time.

**Metrics.** Service rate, mean cost and delay of served requests, mean load of traversed edges (congestion), and recovery ratio (service under disruption divided by service without disruption). They combine into `objective = service - 0.25 x (cost + delay + congestion)`; see `OBJECTIVE_WEIGHTS` in `src/transnet/generalization.py`.

Run:

```powershell
python scripts/run_generalization.py   # every single-network train set plus all networks combined; tests on all available networks
python scripts/run_ablation.py         # guidance {none, margin, soft} x information {local, two_hop, no_congestion_info, stale}
```

Results are written to `outputs/generalization/` and `outputs/ablation/` (`results.csv`, `summary.csv`, a figure, and one `.npz` student per run). Freight is included automatically once `data/processed/freight/freight_edges.csv` exists.

`scripts/train_unified_local_policy.py` and `scripts/train_formal_static_domain.py` are earlier single-network runners and still work, but the two scripts above replace them.
