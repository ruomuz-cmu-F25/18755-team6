# TransNet code guide

This guide explains the algorithms, data structures and dependencies in
`src/transnet/` and `scripts/`. It complements the docstrings and comments in
the source files. Start with [README.md](../README.md) for installation, commands
and parameters.

## Why some files have only a module docstring

The completed experiments recorded the SHA-256 hash of the exact code bytes that
produced them (`code_sha256` in each `outputs/*/protocol.json`). The report
builder, the corridor summarizer and every resume path re-check those hashes and
refuse to continue if a file changed. Adding even a comment to one of these files
would make the published results fail verification. Those files are marked
**pinned** below; their documentation lives here instead. Unpinned files carry
inline docstrings and comments.

To list the pinned files yourself:

```bash
grep -h -o '"[a-z_/\\]*\.py"' outputs/*/*.json outputs/*/*/*.json \
  deliverables/three_domain_results/source_sha256.json | sort -u
```

## Package layout

```
src/transnet/
  Core topology-transfer study (main report result)
    topology_transfer.py     graphs, attacks, OD splits, observations, baselines   [pinned]
    robust_learning.py       MLP/GNN students, teacher labels, Double DQN loop     [pinned]
    freight_transfer.py      GLSN freight graph adapter, reciprocal-link attacks   [pinned]
    freight_training.py      exact-resume version of robust_learning.train         [pinned]
  Common simulated-capacity study
    unified_capacity_domain.py  reservation/commit/rollback environment            [pinned]
    unified_capacity_study.py   capacity profiles, scenarios, evaluation           [pinned]
    capacity_student.py         30-input Q MLP with teacher imitation              [pinned]
    domains.py, decision_contract.py  shared action/feature contract               [pinned]
  Airline overload cascades
    cascading.py             flow redistribution and synchronous overload trips   [pinned]
  Airline timetable recovery
    operational_resilience.py   flights, itineraries, exact teacher, environments [pinned]
    capacity_teacher_bounded.py branch-and-bound for seat conflicts               [pinned]
    conditional_recovery.py     linked vs pooled candidate features, Q policy     [pinned]
    airline_experiments.py      BTS daily episode builder                         [pinned]
    airline_domain.py, capacity_study.py, schedule_clock.py                        [pinned]
    disk_airline_data.py, memory_pressure.py   low-memory runtime helpers
    formal_training.py          date split and checkpointed trainer
  Evidence and delivery checks
    extension_delivery.py    condition-grid and paired-comparison checks          [pinned]
    study_evidence.py        final_study_v2 paired evidence and audits
    atomic_storage.py        atomic file replacement with retry                   [pinned]
  Shared domain-adapter layer (early interface; used by capacity_study and tests)
    local_policy.py          ID-free local Q students over candidate edges
    static_flow_domain.py    one-unit routing environment for static networks
    tfl_domain.py, freight_domain.py, evaluation.py  adapters and policy evaluation
  Milestone 1 airline analysis (kept for reference; see section 7)
    data_pipeline.py, graph_builder.py, metrics.py, disruptions.py, recovery.py,
    experiments.py, visualization.py, teacher_student.py,
    capacity_demand.py, capacity_demand_analysis.py
```

## Dependencies

| Package | Used for | Where |
| --- | --- | --- |
| numpy, pandas | arrays, result tables, CSV I/O | everywhere |
| networkx | directed graphs, BFS/Dijkstra, betweenness, components | graph and routing modules |
| torch | MLP and message-passing policies, Adam, Double DQN | `robust_learning.py`, `topology_transfer.py` |
| scipy | statistics in paired comparisons and evidence checks | `extension_delivery.py`, `run_complete_transfer.py`, `run_complete_capacity.py` |
| matplotlib | figures (Agg backend, no display needed) | report and plot scripts |
| openpyxl | reading the GLSN freight Excel workbooks | `freight_transfer.py` |
| psutil, threadpoolctl | memory guard and thread limits in long runs | runtime helpers |
| pytest | test suite in `tests/` | tests |

Internal dependency direction: `topology_transfer` is the base. `robust_learning`,
`freight_transfer` and `cascading` import it. `unified_capacity_*` imports
`topology_transfer` and `freight_transfer` for the graphs. The timetable modules
are independent of the topology code.

## 1. Topology transfer (main result)

### Data structures (`topology_transfer.py`)

`TransportNetwork` (dataclass) holds one observed network:

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | str | `airline`, `rail` (Tube) or `freight` |
| `graph` | `nx.DiGraph` | intact directed graph |
| `distances` | dict[target][node] -> int | nominal hop distance on the intact graph (the allowed "nominal map") |
| `node_ranking`, `edge_ranking` | lists | betweenness order on the intact graph, used by targeted attacks |
| `splits` | dict[str, list[(o, d)]] | disjoint 70/15/15 train/validation/test OD pairs (nominal distance >= 2) |
| `degree_features` | dict[node] -> (out, in) | normalized intact degrees |
| `source_path`, `source_sha256` | str | input file and its hash |

`FEATURES` lists the seven identity-free node features: `is_current`,
`is_destination`, `nominal_hop_progress`, `nominal_out_degree`,
`nominal_in_degree`, `visible_outgoing_fraction` and `outgoing_observed`. Airport,
station and port IDs never enter a model.

`observation(...)` returns the tuple `(features, arcs, candidates, visible_fraction, ...)`
for the ego graph within `radius` hops of the current node: a node-feature matrix,
a 2 x E arc index, the indices of candidate next nodes, and bookkeeping values.
Only live edges inside the ego graph are visible. Remote failures are hidden.

### Algorithms

- **Attacks (`attack`)**: node or edge removal, `random` (seeded uniform sample)
  or `targeted` (top of the fixed intact-graph betweenness ranking). Count is
  `int(fraction * number_of_elements)`. Freight edge attacks remove both
  directions of a link (`freight_transfer.attack`).
- **Routing (`route`)**: walk from origin to destination for up to 64 steps,
  never revisiting a node. Policies:
  - `static_route`: the intact shortest path; fails if any edge is removed.
  - `teacher`: shortest path on the full disrupted graph (upper bound).
  - `nominal_greedy`: the neighbour with the smallest nominal distance.
  - `two_hop_greedy`: the neighbour whose best live successor has the smallest
    nominal distance (the strong local baseline); ties break by node order.
  - `student`: argmax of the learned scores over the candidates.
- **Metrics (`topology_metrics`)**: largest weak component over *original* nodes,
  and directed OD reachability over a fixed pair set (removed endpoints count as
  unreachable).

### Learning (`robust_learning.py`)

- `METHODS` maps a name to `Method(architecture, training, radius, mask_prior)`:
  `mlp_guided` (main), `gnn_bc`, `gnn_rl`, `gnn_guided`, `gnn_1hop` and
  `gnn_no_prior` (nominal-map features zeroed).
- `RoutingNetwork`: the MLP variant scores each candidate from 28 inputs
  (current node, candidate, mean and max of the candidate's visible successors).
  Its width is chosen to match the GNN's parameter budget (6,733 vs 6,753).
- `teacher_distribution`: reverse BFS from the destination on the disrupted graph,
  excluding nodes the student already visited. All next hops on a shortest
  continuation get equal probability. Returns `None` if no path exists.
- `transition_reward`: +1 success, -1 failure, -0.01 per move, plus potential
  shaping from nominal distance with zero terminal potential.
- `optimize`: Double DQN. The online network picks the next action and a frozen
  target network scores it, with gamma 0.95. Loss is smooth-L1 TD error plus
  cross-entropy to the teacher labels (`bc`: imitation only; `rl`: TD only).
  Gradient norm is clipped at 5.
- `train`: Adam (lr 5e-4), replay buffer of 2,048, mini-batch 8, target update
  every 100 optimizer steps, epsilon decaying from 0.35 to 0.05. Training attack
  fractions are drawn from {0, 0.05, 0.1, 0.2}. The checkpoint with the best
  source-validation service is kept.
- `freight_training.train` is the same algorithm. It also saves optimizer, replay
  and RNG state every 200 episodes so a stopped run resumes exactly.

## 2. Common simulated-capacity task

`unified_capacity_domain.CapacityReservationDomain` is a sequential environment.

- **State**: `remaining[resource]` units per resource (a freight link's two
  directions share one resource), the current node, visited nodes, and the
  resources held by the current request.
- **Actions**: a live outgoing edge with remaining capacity, or `REJECT`.
- **Step**: reserve one unit on the chosen edge. On reaching the destination the
  reservations are committed and reward is `1 - 0.02 * (cost + delay)`. On
  rejection, a dead end or the 64-hop limit, only this request's reservations are
  rolled back (`_rollback`) and reward is -1.
- **Observation** (`CapacityObservation`): six values per candidate edge
  (remaining-capacity ratio, load ratio, delay, cost, availability, nominal
  progress) at one or two hops.
- **Teacher** (`teacher_next_action`): Dijkstra on the feasible residual graph
  with weight cost + delay, for the current request only. It is a sequential
  reference, not a batch optimum.
- `assert_capacity_invariant` checks that no resource is ever negative.

`unified_capacity_study.profile` maps each network's native attribute (airline
frequency, freight weight, Tube endpoint degree) by rank to capacities 2 to 8.
`scenario` builds a batch of 64 requests from 16 held-out corridors, with
background occupancy set by `pressure`. `capacity_student.CapacityMLP` is a
30-input, 24-hidden-unit ReLU network (769 parameters) trained by online
semi-gradient Q-learning with teacher cross-entropy weight 0.2.

## 3. Overload cascades (`cascading.py`)

`simulate(network, graph, tolerance, policy, weights, max_hops)`:

1. Demand: every original route carries its observed flow. Edge capacity is
   `(1 + tolerance) * original flow`.
2. Each round, flows whose path broke become pending. Pending flows are re-routed
   in descending-flow order. The order is the same for every policy.
   - `static`: never re-route.
   - `shortest`: shortest-distance path within `max_hops`, ignoring capacity.
   - `capacity_only`: shortest-distance path using only edges whose residual
     capacity can take the whole flow; otherwise the flow is not admitted.
   - `multi_factor`: same admission rule, but edge cost is
     `w_distance*distance + w_delay*delay + w_utilization*utilization^2 + w_connections`.
   `choose_path` is a hop-bounded Dijkstra; positive costs make the optimum loop-free.
3. All overloaded edges fail at once (synchronous trips). Repeat until no
   overload remains.
4. Accounting keeps the original denominator: served + inaccessible endpoints +
   unadmitted = 1. Assertions check capacity feasibility and flow conservation.

## 4. Airline timetable recovery

- `operational_resilience.py` dataclasses: `Flight` (`flight_id`, `origin`,
  `destination`, `scheduled_departure`/`scheduled_arrival` in minutes, `seats`,
  `tail_number`, `cancelled`, `delay_minutes`), `PassengerRequest`, `Itinerary`
  and `TeacherSolution`.
- `best_individual_itinerary`: dynamic programming over time-feasible connections
  (minimum connection 40 min, at most 3 legs). Each airport/leg state retains its
  earliest arrival; the returned itinerary maximizes service value minus journey
  time and a 30-unit penalty for each connection.
- `solve_global_teacher`: if every request's individual optimum fits the seat
  capacities, that assignment is exactly optimal, because the sum of individual
  optima bounds any joint assignment. Otherwise it calls
  `capacity_teacher_bounded.solve_capacity_conflicts`.
- `solve_capacity_conflicts`: best-first branch-and-bound. For an overloaded
  flight, each branch forbids that flight to one of the conflicting requests;
  the bound is the sum of individual optima. The first feasible node popped is
  globally optimal. Node, frontier and time limits raise an error rather than
  return an approximate label.
- `conditional_recovery.py`: `summarize_actions` builds the 45-input candidate
  rows. *Linked* keeps each candidate's own successor summary; *pooled* averages
  all successors together. Both see the same flights. `ConditionalQPolicy` is a
  45 -> 41 ReLU network trained with TD updates and margin imitation.
- `schedule_clock.py` puts BTS local times on a common clock using scheduled
  elapsed times. `airline_experiments.BTSOperationalData` builds daily episodes
  from on-time, T-100 seat and DB1B demand data.

## 5. Scripts by role

| Role | Scripts |
| --- | --- |
| Data preparation | `build_airline_routes.py`, `download_freight_data.py`, `build_tfl_domain.py`, `build_t100_capacity.py`, `build_operational_split.py` |
| Formal experiment runners (pinned) | `run_complete_transfer.py`, `run_cascade_study.py`, `run_complete_capacity.py`, `run_freight_transfer.py`, `run_freight_source.py`, `run_unified_capacity.py`, `run_conditional_recovery.py`, `run_freight_corridor.py` |
| Orchestration and runtime adapters | `run_final_study.py`, `run_freight_pipeline.py` and `run_capacity_pipeline.py` (the drivers that produced `outputs/freight_transfer_v1` and `outputs/unified_capacity_v1`), `run_unified_capacity_runtime.py`, `run_conditional_low_memory.py`, `run_memory_guarded.py`, `run_recovery_pipeline.py`, `probe_low_memory_recovery.py` |
| Evidence and report | `summarize_three_domain.py`, `build_three_domain_evidence.py`, `build_presentation_evidence.py`, `summarize_freight_corridor.py`, `build_final_report_assets.py`, `package_final_submission.py` |
| Audits of completed runs (no training) | `analyze_final_study.py`, `prepare_conditional_results.py`, `check_recovery_delivery.py` |
| Presentation | `build_three_domain_presentation.mjs`, `refresh_three_domain_presentation.py` |
| Progress watchers used while the final runs were live (read-only) | `check_three_domain_progress.py`, `watch_three_domain_presentation.py`, `watch_final_results.py`, `watch_presentation_results.py` |
| Pre-study diagnostics (training or validation data only) | `diagnose_capacity_headroom.py`, `diagnose_capacity_validation.py`, `prepare_freight_frozen_results.py` |
| Milestone 1 | `analyze_graph.py`, `visualize_graph.py`, `plot_structural_resilience.py` (plus `python -m transnet.experiments`) |
| Milestone 2 and the superseded v1 transfer study | `run_formal_airline_training.py`, `run_formal_operational_training.py`, `train_*.py`, `build_operational_scenarios.py`, `evaluate_airline_checkpoints.py`, `run_compound_structural_resilience.py`, `run_*_training.ps1`, `plot_*.py`, `run_transfer_robustness.py`, `prepare_transfer_results.py`, `build_final_presentation.mjs`, `refresh_final_presentation.py` |

## 6. Integrity conventions

- Every formal runner writes `protocol.json` (config, code hashes, data hashes)
  before training. A resume with different code, data or config is refused.
- Completion markers (`COMPLETED.json`, `TEST_COMPLETE.json`, ...) are written
  last, so an interrupted run is never mistaken for a finished one.
- Files are written to a temporary name and then renamed (`atomic_storage.py`).
- `.gitattributes` marks code and results `-text`, so Git never rewrites line
  endings and the recorded hashes match on Windows, macOS and Linux.

## 7. Milestone code (kept for reference)

These modules produced the Milestone 1 airline analysis. The final study does
not import them. All are unpinned and carry their own docstrings.

- `data_pipeline.load_and_aggregate_routes`: reads a BTS On-Time CSV (or a ZIP
  holding one CSV), renames `Origin`/`Dest`-style columns, drops self-loops,
  cancelled and diverted flights, masks delays over 300 minutes, and groups by
  (origin, destination) into flight counts, mean delays, mean distance and
  cancellation/diversion rates. Routes with fewer than `minimum_route_flights`
  are dropped. The final graph was built by `scripts/build_airline_routes.py`
  instead, which reproduces `data/processed/routes.csv` exactly.
- `graph_builder.build_graph`: one `nx.DiGraph` edge per route; `frequency` is the
  flight count and the other route columns become edge attributes.
- `disruptions`: remove `ceil(intensity x nodes)` airports, uniformly at random
  (seeded) or by descending betweenness on the intact graph.
- `metrics`: LWCC divided by the *surviving* node count, global efficiency on
  the undirected projection, share of baseline flight frequency kept, and
  directed reachability over a fixed sample of 500 OD pairs.
- `recovery.restore_nodes`: restore half of the removed airports, randomly or by
  betweenness, with all their original routes to surviving airports.
- `teacher_student`: a tabular Q student keyed by (current airport, destination,
  next airport). It is first seeded with counts of the teacher's next hops
  (minimum composite cost = distance/1000 + delay/60 + 1/frequency), then trained
  with Q-learning (reward -edge cost, +10 on arrival, at most 12 hops). Because
  the table is keyed by airport IDs it cannot transfer to another network; this
  is why the final study switched to identity-free features.
- `capacity_demand` builds 2025-Q2 route supply (operated flights) and DB1B OD
  demand tables; `capacity_demand_analysis` compares them. Neither is used in
  the final report.

