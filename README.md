# TransNet

Reproducible resilience analysis for a directed, weighted U.S. airline network. The study compares random and betweenness-targeted airport failures, then compares random versus centrality-priority airport repair.

## Current three-domain study (2026-11-28)

The current extension evaluates frozen policies on airline, TfL Tube and real
freight service-connectivity graphs. Topology transfer, normalized capacity
transfer, overload cascades and airline timetable recovery are separate tasks.
The original prototypes below are retained as historical entry points.

An active sequential queue is already running. Read its status without starting
another worker:

```powershell
python scripts/check_three_domain_progress.py
```

This code branch excludes experiment outputs, model checkpoints and bulk data.
Install `requirements-transfer.txt`, then restore and verify the pinned freight
files with `python scripts/download_freight_data.py`. Its `--check-only` option
verifies existing files without network access or writes. The original air/rail
inputs and completed source checkpoints are also required for frozen transfer;
these are identified by the reproduction guide and the run protocols. Installing
the code alone does not recreate the completed studies.

Full settings, stage commands, parameters, resume behavior and evidence gates:
[Three-domain reproduction guide](docs/three_domain_reproduction.txt).
Task/data assumptions and budgets: [extension protocol](docs/freight_capacity_extension.txt).
Formal submission requirements: [Milestone 2](docs/milestone2_requirements.txt).

Successful execution alone does not establish generalization. Source-only
selection, frozen weights, all six cross-domain directions, matched local
baselines and complete held-out results support the claim. Target nominal-map
information is allowed; current remote failures remain hidden. All common-task
capacities, loads and delays are simulated. Any positive conclusion is limited
to these observed graphs and declared tasks. It is not evidence of operational
transfer between transport systems in general.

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


## Final study: frozen topology transfer and robustness

The new entry points are `scripts/run_transfer_robustness.py` and
`scripts/prepare_transfer_results.py`. They train the same seven-feature,
message-passing graph policy on the observed BTS airline and TfL Tube graphs,
then test frozen cross-network transfer, matched-budget fine tuning, and
random/targeted node and edge removal. This is a hop-routing benchmark, separate
from the airline timetable and seat-proxy experiments above.

Install the extra dependencies with `python -m pip install -r requirements-transfer.txt`.
From the project directory in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python scripts/run_transfer_robustness.py --episodes 1000 --adapt-episodes 200 --seeds 42 43 44 --output outputs/transfer_reproduction
python scripts/prepare_transfer_results.py --run outputs/transfer_reproduction
```

Use a fresh output directory; the runner refuses to overwrite an existing run.
The executed 2026-11-25 study is saved under `outputs/final_transfer_20261125/`.
Look first at `RESULTS_FOR_PRESENTATION.txt`, `summary_10pct.csv`, and
`figures_presentation/`. Raw results, data/code hashes, model checkpoints and
source snapshots are retained beside them.

`docs/final_transfer_protocol.txt` defines the task and information assumptions.
In particular, nominal intact-topology distances are an explicit routing prior;
the student does not see the remote current failure map. The Tube input has no
observed passenger capacity or load. Do not present this experiment as validated
railway operational-capacity recovery or as generalization to every network.

The fixed-route baseline actually checks a pre-failure shortest path after each
attack; it is not assigned a service rate of zero. Structural component metrics
use original-node denominators. Figures distinguish physical connectivity from
successful rerouting, and short target-only training receives the same target
expert examples as fine tuning.


## Complete final study v2

Use `python scripts/run_final_study.py --check-only`, then
`python scripts/run_final_study.py`. The wrapper runs both the end-to-end
MLP/GNN transfer comparison and the larger airline capacity-shock experiment.
Formal settings are in `configs/final_transfer_v2.json` and
`configs/final_capacity_v2.json`; no short smoke run is substituted for them.
See `docs/final_study_v2.txt` for the exact PowerShell commands, all presentation
commitments, scope, resume behavior, and interpretation rules. Both studies
must finish before `outputs/final_study_v2/STUDY_COMPLETE.json` exists.
Existing v1 results are retained; v2 improvement requires new formal results.

The complete command also builds `outputs/final_study_v2/evidence/`: strict
method/seed/budget audits, paired OD comparisons, failure decomposition,
capacity-binding diagnostics, and validation learning curves. It publishes
`STUDY_COMPLETE.json` only after this final audit passes. The capacity study
includes an equal-radius two-hop greedy baseline and fully crossed validation
severity/capacity conditions. Use `scripts/analyze_final_study.py --run <path>`
to regenerate evidence from completed studies without retraining.


The final launcher additionally runs `cascade`, configured by
`configs/final_cascade.json`: redistribution-triggered overload failures,
tolerance-based link capacity, and static/shortest/capacity-only/multi-factor
rerouting. It records every cascade round and audits stable flow accounting.
This adds 504 policy simulations, with no additional neural training runs.
See the cascade section in `docs/final_study_v2.txt` for units, assumptions and
the distinction from local-RL and seat-capacity experiments. The top-level
completion marker now requires transfer, capacity and cascade stages.


2026-11-26 capacity runtime fix: local observations cache invariant feature
summaries; the full-batch teacher has a certified independent-optimum shortcut
when there is no joint seat conflict; static plans use bounded DP rather than
repeated path enumeration. Formal episode/request counts are unchanged.
Capacity training now checkpoints weights and exploration state every 10 episodes
and records progress/exit status. Stage order is transfer -> cascade -> capacity.
Completed transfer results are reused; the interrupted pre-fix capacity folder
was preserved separately because it contained no completed model.


## Completed results and presentation

The final three-domain results are available in
[deliverables/three_domain_results/START_HERE.txt](deliverables/three_domain_results/START_HERE.txt).
Open the latest [presentation (v3)](deliverables/three_domain_results/presentation/transnet_proposal_applications_v3.pptx)
or its [PDF](deliverables/three_domain_results/presentation/transnet_proposal_applications_v3.pdf).
The release includes full result tables, figures, independent airline test results,
source evaluation records, speaker notes and an exact-byte release manifest.
The main finding is frozen topology routing transfer across airline, Tube and
freight graphs. A new-airline A1/A2 test and connected sea-rail-sea planning
are application extensions, not completed experiments.
