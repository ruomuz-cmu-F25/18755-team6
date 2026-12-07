TRANSNET -- TEAM 6 FINAL CODE AND DOCUMENTATION
Ruomu Zhao and Sujie Yan | 18-755 Networks in the Real World

The full current guide is README.md. Detailed algorithms, data structures and
dependencies are documented in docs/CODE_GUIDE.md. This file is the compact
submission entry point and is also included as README.txt in the code ZIP.

1. WHAT THIS SUBMISSION CONTAINS
Teacher-guided local topology routing and frozen transfer across U.S. airline,
London Tube and freight shipping graphs; a separate common simulated-capacity
reservation task; airline overload cascades; independent airline timetable tests.
Frozen topology transfer is the main finding. Whole-network A1/A2 airline tests
and large calibrated sea-rail-sea planning remain future extensions. A small
controlled sea-rail-sea case is now complete with explicit scenario assumptions.

The ZIP contains all project source modules, scripts, tests, configs, dependency
lists, result tables, graph/capacity metadata and numerical report dependencies.
It includes nine small airline verification weights and six original frozen
airline/freight common-capacity weights used in the controlled corridor case.
It excludes large original BTS archives, other model checkpoints, machine-local
runtime caches, old presentation versions and intermediate training logs.
The separately delivered LaTeX source ZIP contains the final report and figures.

2. INSTALLATION (from the extracted project root)
Python >=3.10; the observed run environment is recorded in environment_tested.json.
  python -m venv .venv
Windows activation:
  .venv\Scripts\activate
macOS/Linux activation:
  source .venv/bin/activate
Install:
  python -m pip install -e .
  python -m pip install -r requirements-transfer.txt
The editable install exposes src/transnet. Core dependencies: numpy, pandas,
networkx, matplotlib and scipy. Learning adds torch. Freight Excel loading uses
openpyxl; memory/runtime adapters use psutil and threadpoolctl. Pytest is for tests.
The report itself compiles with a separate TeX installation and IEEEtran.

3. QUICK RESULT REPRODUCTION -- NO TRAINING
  python scripts/build_final_report_assets.py
This checks completed condition grids and sealed input hashes, then regenerates
report/final/tables/*.tex, report/final/figures/*.pdf and result_audit.json.
Raw simulation evaluation records are included under their original outputs/
paths; these records plus the bundled airline verification weights support numerical
tables/figures, but do not provide every topology/capacity model for new inference.
To rebuild the wider synthesis from the included completed records:
  python scripts/summarize_three_domain.py
The synthesis may rewrite derived files; it does not train policies.

4. DATA AND FULL TRAINING
Small final airline/Tube graph snapshots and required derived seat/date metadata
are included when available. Freight workbooks are restored from a pinned manifest:
  python scripts/download_freight_data.py
  python scripts/download_freight_data.py --check-only
Raw freight provenance/license stays under data/raw/freight_glsn_2018. Freight is
GLSN 2018 shared-service connectivity, not UNCTAD transport-cost data or direct
voyage legs. Workbooks originate from the authors' public data repository.
Full timetable retraining additionally needs BTS 2025-Q2 on-time monthly archives,
DB1B market data, and T-100 capacity inputs. See data/SOURCES.md and the protocol
files' data_sha256 lists for exact required filenames and original fingerprints.
Result-only reproduction does not download these large inputs.

Use a fresh isolated project/output for a new full experiment. Saved CSV records
are not resume checkpoints. Do not change data/code/config in a sealed run.
Air/Tube source topology:
  python scripts/run_final_study.py --stage transfer --output outputs/new_source
Freight, sequentially after the source models exist:
  python scripts/run_freight_transfer.py --stage frozen --source-study outputs/new_source/transfer --output outputs/new_freight
  python scripts/run_freight_source.py --stage freight-train --source-study outputs/new_source/transfer --output outputs/new_freight
  python scripts/run_freight_transfer.py --stage reverse --source-study outputs/new_source/transfer --output outputs/new_freight
New common-capacity experiment:
  python scripts/run_unified_capacity.py --stage all --output outputs/new_capacity
Separate flow cascades:
  python scripts/run_final_study.py --stage cascade --output outputs/new_cascade
Separate timetable learner, source validation first:
  python scripts/run_conditional_recovery.py --config configs/conditional_recovery_v1.json --output outputs/new_timetable
After validation freezes selection, evaluate the independent test:
  python scripts/run_conditional_recovery.py --config configs/conditional_recovery_v1.json --output outputs/new_timetable --evaluate-test
These are full-budget commands; training can take hours. They are not smoke tests.
Final table builders use canonical released paths, so custom-output experiments
need their analysis inputs deliberately redirected before producing new figures.
The memory adapter run_conditional_low_memory.py --study PATH needs an existing
sealed protocol and compatible daily disk cache. The capacity runtime adapter
run_unified_capacity_runtime.py --stage all --output PATH likewise requires an
existing protocol; it changes checkpoint replacement retries, not learning.

5. PARAMETERS: MEANING AND ALLOWABLE VALUES
Common CLI:
--output PATH: destination directory; new protocols need a new/compatible path.
--check-only: Boolean flag that validates prerequisites without a formal fit;
  not every runner accepts it. Run a script with --help for its exact interface.
--config PATH: JSON settings file for the runners that expose it.
Topology orchestrator --stage: all, transfer, capacity, cascade (default all).
Freight --stage: frozen, freight-train, reverse, all (default frozen).
Freight --source-study PATH: complete source transfer study including model files;
  default outputs/final_study_v2/transfer. Keep the same output across freight stages.
Common capacity --stage: train, test, all (default all). Test needs all models.
Timetable --evaluate-test: explicit opt-in to testing after validation selection.

Formal numerical settings (preserve them to reproduce report claims):
seeds: distinct integer random seeds; formal [42,43,44].
episodes: positive integer; topology 2000, separate timetable 1000.
fractions: node/edge failure proportions in [0,1]; topology/common-capacity formal
  [0,.05,.1,.2,.3], cascades/timetable [0,.1,.2,.3].
scope: node or edge for topology/common capacity; cascade also compound. The
  airline timetable uses vertex, edge and compound terminology in scenario rows.
attack/type: random or targeted. Targeted node/edge ranking uses betweenness.
random_repeats: positive integer; topology/capacity 5, cascades 3.
test_pairs: positive integer, topology formal 200 target OD pairs.
train_batches/train_requests/test_requests: positive integers; common-capacity
  formal 40/64/64, giving 2560 training requests per source/method/seed.
demand_pool: positive integer, formal 16 held-out corridors per capacity batch.
pressures: values in (0,1], formal [.25,.5,1]; expected remaining simulated capacity
  share, not removed share and not an observed airline load factor.
tolerances (alpha): nonnegative capacity headroom, formal [.2,.5,1]; cascade link
  capacity = (1+alpha) times original link flow.
capacity_losses: proportions in [0,1], formal [0,.5].
affected_route_fraction: proportion in [0,1], formal .5; routes receiving seat loss.
spare_fractions: distinct values in (0,1], formal [1,.5,.2,.1]; synthetic allocatable
  seat share in the timetable test, not measured booking headroom.
observation radius: 1 or 2 hops; max_hops positive integer, topology/capacity 64.
methods (topology): mlp_guided, gnn_bc, gnn_rl, gnn_guided, gnn_1hop, gnn_no_prior.
methods (common capacity): guided_two_hop, rl_two_hop, guided_one_hop,
  guided_local_progress. Formal alpha/learning-rate .001, discount 1, hidden 24,
  teacher_weight .2; learning rates must be positive, discount in [0,1], teacher
  weight nonnegative and hidden size a positive integer.
methods (timetable): pooled_batch, linked_batch, linked_local; all three required
  with at least three distinct seeds by the formal runner. requests=50 and
  airport_limit=30 are positive integer formal settings.
capacity profiles are simulated normalized units from 2 to 8; cost normalization
  and background draws are domain-specific and recorded in protocol.json.

6. SOURCE MAP AND DATA STRUCTURES
src/transnet/topology_transfer.py: graph construction, attacks, local observations,
  baseline routing and per-OD evaluation. TransportNetwork stores the intact graph,
  distances, fixed centrality rankings and disjoint OD split lists.
src/transnet/robust_learning.py: source-only Double-DQN and teacher-guided loss;
  RoutingNetwork selects pooled MLP or message passing under one input contract.
src/transnet/freight_transfer.py: reciprocal freight resource/attack semantics and
  bounded observation caches; freight_training.py supports exact continuation.
src/transnet/unified_capacity_domain.py: CapacityScenario dictionaries and available
  edge set; reservation/commit/rollback state; candidate-specific local summaries.
src/transnet/capacity_student.py: 30-input Q MLP, TD update and teacher cross-entropy.
src/transnet/cascading.py: fixed-demand flow allocation, overload rounds and audits.
src/transnet/operational_resilience.py: timetable feasibility, sequential passenger
  environment, exact itinerary DP and full-information reference.
src/transnet/capacity_teacher_bounded.py: capacity-conflict branch-and-bound.
src/transnet/conditional_recovery.py: linked/pooled candidate action matrices and
  isolated timetable policies; disk_airline_data.py limits resident daily data.
src/transnet/atomic_storage.py: atomic writes with bounded file-lock retries.
scripts/build_final_report_assets.py: no-training numerical report regeneration.
Docstrings and local comments describe each algorithm's invariants and boundaries.

7. VERIFICATION AND INTERPRETATION
  python -m unittest discover -s tests -p test_three_domain_presentation_evidence.py
  python -m unittest discover -s tests -p test_atomic_storage.py
There is a wider test suite under tests/. File identities and exact expected
condition grids are checked before completed results become report evidence.
Random repeats are balanced within attack condition before averaging conditions
and seeds. Service denominators retain failed endpoints. Seed SD is not a CI.
Topology, normalized capacity, heuristic cascades and airline timetable recovery
are complementary experiments with different units, not a single learned system.
A transfer score close to target-trained learning does not prove superiority over
strong local heuristics or operational capacity transfer.

8. REPORT COMPILATION
The separate report source archive has main.tex, IEEEtran.cls, references.bib,
tables/, figures/ and README.txt. Compile with pdflatex, bibtex, pdflatex, pdflatex,
or upload all files to Overleaf and choose pdfLaTeX. The delivered PDF was also
rendered page-by-page for layout inspection.

9. COMPLETED CONTROLLED FREIGHT CORRIDOR SUPPLEMENT
Run (no training, about half a minute in the tested environment):
  python scripts/run_freight_corridor.py
  python scripts/summarize_freight_corridor.py
--config PATH defaults to configs/freight_corridor_v1.json.
--output PATH defaults to outputs/freight_corridor_v1; a new protocol needs a new
output. Source weights are pinned by original study protocol and fingerprints.
The full grid has four disruptions, three sea prices, three capacity fractions,
two delivery deadlines and five repeats: 360 contexts, 12 policies, 64 requests.
All numerical prices, transit times and capacities are assumptions, not measured
market values. Rail availability is conditional. Existing local policies keep
original inputs and weights; deadline compliance is separately audited, while
the complete-route deadline reference has global journey information.
Config: requests_per_case positive integer (64), scenario_seeds distinct integers
(101..105), disruptions normal/suez_closed/rail_closed/suez_and_rail_closed,
sea_price_multipliers positive (1,2,3), remaining_capacity_fractions in (0,1]
(.25,.5,1), delivery_deadlines_days positive (50,70), scenario_variation in [0,1)
(.1), cost_scale_usd positive (8000), delay_value_usd_per_day nonnegative (50).
The ten leg records give origin, destination, mode sea/rail/transfer, assumed USD
quote, assumed days and positive integer resource capacity. Original models
remain untouched; changing numbers does not reproduce the reported case.
Tests: python -m unittest discover -s tests -p test_freight_corridor.py
Results under deliverables/freight_corridor include all scenarios and matched
shipment-cost comparisons, not only the main-report example.
