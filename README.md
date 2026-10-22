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
