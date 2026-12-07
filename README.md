# TransNet: learning robust local decisions across transportation networks

18-755 Networks in the Real World, Team 6 (Ruomu Zhao, Sujie Yan).

TransNet studies whether a local routing policy, trained with help from a
globally informed teacher, can be reused on a different transport network
without retraining. It uses three observed networks:

| Network | Nodes | Directed edges | Source |
| --- | --- | --- | --- |
| U.S. airline routes | 352 airports | 6,088 routes | BTS On-Time Performance |
| London Tube | 272 stations | 624 sections | TfL Unified API |
| Global liner shipping | 887 ports | 28,104 arcs (14,052 links) | GLSN 2018 (Xu et al.) |

Four complementary experiments are included:

1. **Topology transfer (main result).** Teacher-guided local policies are frozen
   and tested on all nine source-to-target pairs under node/edge, random/targeted
   attacks.
2. **Common simulated-capacity task.** Requests compete for normalized capacity
   on the same three graphs.
3. **Airline overload cascades.** Four rerouting rules are compared when
   redistributed flow overloads links.
4. **Airline timetable recovery.** Passengers are rebooked on 2025-Q2 BTS
   timetables with seat proxies.

There is also a controlled Shanghai-Hamburg sea-rail-sea corridor case. The final
report is in `report/final/`.

## How the code implements the proposal

The research idea is unchanged from the proposal: represent several transport
networks as one kind of graph, disrupt them, and train a student that sees only
its neighbourhood with help from a teacher that sees the whole disrupted network.
Some datasets and details changed during the project.

| Proposal item | Implementation | Where |
| --- | --- | --- |
| Unified graph: hubs as nodes, routes or flows as edges | Every network becomes a directed `networkx` graph with seven identity-free node features; no airport, station or port ID reaches a model | `topology_transfer.TransportNetwork`, `FEATURES` |
| BTS airline data | Kept: July 2026 On-Time routes for topology; 2025-Q2 On-Time, T-100 seats and DB1B demand for the timetable study | `build_airline_routes.py`, `airline_experiments.py` |
| TfL data | Kept: Tube route sequences from the TfL Unified API | `build_tfl_domain.py` |
| UNCTAD trade-and-transport data | **Changed**: the UNCTAD extraction could not be downloaded, so freight uses the published 2018 Global Liner Shipping Network (Xu et al.). An edge means two ports share a liner service; it is not a trade flow | `download_freight_data.py`, `freight_transfer.py` |
| Disruptions, congestion, capacity constraints | Random and betweenness-targeted node/edge removals (plus compound and seat loss in the airline studies); congestion as capacity pressure and overload cascades | `topology_transfer.attack`, `unified_capacity_study.py`, `cascading.py` |
| Teacher with the complete network state | Reverse BFS on the disrupted graph (topology), Dijkstra on residual capacity (capacity task), exact branch-and-bound over seats (timetable) | `robust_learning.teacher_distribution`, `unified_capacity_domain.teacher_next_action`, `capacity_teacher_bounded.py` |
| Student that sees only neighbours, edges and local traffic | Two-hop ego graph with the intact nominal map; remote failures stay hidden. Capacity students also see remaining capacity, load, delay and cost of candidate edges | `topology_transfer.observation`, `unified_capacity_domain.CapacityObservation` |
| Objective: served demand, delay, routing cost, congestion, recovery | Service rate everywhere; capacity reward `1 - 0.02 x (cost + delay)`; timetable utility with connection penalties; overload trips in cascades; service retained as attack severity grows | `topology_transfer.route`, `unified_capacity_domain.step`, `operational_resilience.py`, `cascading.simulate` |
| Teacher-guided or distillation loss | TD loss plus cross-entropy to teacher labels (topology, capacity); margin imitation (timetable) | `robust_learning.optimize`, `capacity_student.py`, `conditional_recovery.py` |
| Test: student acts alone, teacher is a reference | Students run with frozen weights; teachers are task-specific full-information references; topology BFS gives a reachability bound, while the capacity teacher handles one request at a time | `topology_transfer.route` (`teacher`) |
| Generalization to unseen networks and disruptions | Frozen 3 x 3 source-target transfer, held-out OD pairs, held-out dates, unseen attack severities | `run_freight_transfer.py`, `run_unified_capacity.py` |
| Ablation: teacher guidance | `gnn_bc` (imitation only) vs `gnn_rl` (RL only) vs `gnn_guided`; `rl_two_hop` vs `guided_two_hop` | `configs/final_transfer_v2.json`, `run_unified_capacity.py` |
| Ablation: amount of information | `gnn_1hop`, `gnn_no_prior`, `guided_one_hop`, `guided_local_progress`; linked vs pooled timetable inputs | same, plus `conditional_recovery.py` |

Data cleaning and transformation use Python and pandas; the SQL mentioned in the
proposal was not needed.

## Contents

1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Quick use: verify and regenerate results (no training)](#3-quick-use-verify-and-regenerate-results-no-training)
4. [Compiling the report](#4-compiling-the-report)
5. [Running the full experiments](#5-running-the-full-experiments)
6. [Parameters and allowed values](#6-parameters-and-allowed-values)
7. [Outputs](#7-outputs)
8. [Reproducibility rules](#8-reproducibility-rules)
9. [Troubleshooting](#9-troubleshooting)
10. [Earlier milestone code](#10-earlier-milestone-code)

## 1. Repository layout

```
src/transnet/        Python package: graphs, attacks, environments, learners, teachers
scripts/             Command-line entry points (data prep, experiments, report builders)
configs/             JSON settings for each formal experiment
tests/               pytest/unittest suite
data/processed/      Small derived inputs: airline routes, Tube edges, T-100 seats, date split
data/raw/            Raw downloads (not committed, except the freight manifest/licence)
outputs/             Completed run records: protocols, per-condition results, small weights
deliverables/        Summary tables, figures and the presentation built from outputs/
report/final/        Final IEEE report: main.tex, tables/, figures/, references.bib
docs/CODE_GUIDE.md   Algorithms, data structures and dependencies for every module
docs/*.txt, docs/*.md  Design notes and run logs written during the study (historical;
                     some commands use Windows paths)
```

See [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) for how the code works.

## 2. Installation

Requirements: Python 3.10 or newer. Final submission verification uses Python 3.13.2; package versions are recorded in `environment_tested.json` in the code ZIP. No GPU is needed.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e .           # installs the transnet package and core dependencies
python -m pip install -r requirements-transfer.txt   # adds torch, openpyxl, psutil, threadpoolctl, pytest
```

| Requirement file | Packages |
| --- | --- |
| `pyproject.toml` / `requirements.txt` | numpy, pandas, networkx, matplotlib, scipy (pytest in `requirements.txt`) |
| `requirements-transfer.txt` | the above plus torch, openpyxl, psutil, threadpoolctl |

The package is pure Python, so there is nothing to compile apart from the LaTeX
report (Section 4).

The optional presentation authoring helpers (`scripts/*.mjs`) require Node.js,
Codex's bundled `@oai/artifact-tool` and presentation-skill utilities, located through
`.codex-build/final_presentation/runtime.json`. That machine-local runtime is
excluded from the submission. Python experiments and report plots use the
dependencies listed above. PowerShell `.ps1` helpers require PowerShell.


Check the installation:

```bash
python -m pytest -q
```

One test, `test_real_source_is_verified_and_symmetric`, needs the raw freight
workbooks. Download them first (Section 3, step 1), or expect that single
failure.

## 3. Quick use: verify and regenerate results (no training)

Run these from the repository root. None of them trains a model.

1. **Restore the freight source files** (needed only for freight tests or new
   freight runs):
   ```bash
   python scripts/download_freight_data.py              # download and verify hashes
   python scripts/download_freight_data.py --check-only # verify only, no network access
   ```
2. **Regenerate every report table and figure** from the completed records:
   ```bash
   python scripts/build_final_report_assets.py
   ```
   This checks the hashes of the sealed result records and the condition grids,
   then rewrites `report/final/tables/*.tex`, `report/final/figures/*.pdf` and
   `report/final/result_audit.json`. It stops with an error if any record
   changed.
3. **Rebuild the freight corridor summary only:**
   ```bash
   python scripts/summarize_freight_corridor.py
   ```
4. **Rebuild the wider three-domain synthesis** (rewrites derived files under
   `deliverables/three_domain_results/`):
   ```bash
   python scripts/summarize_three_domain.py
   ```

## 4. Compiling the report

The report uses the IEEE conference template and compiles with pdfLaTeX:

```bash
cd report/final
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

`latexmk -pdf main.tex` does the same. On Overleaf, upload the whole
`report/final/` folder, set `main.tex` as the main document and choose pdfLaTeX.
The required files are `main.tex`, `IEEEtran.cls`, `references.bib`, `tables/`
and `figures/`.

To build the submission archives locally, compile to the packager's build folder:

```bash
# From report/final (requires latexmk and a TeX installation):
latexmk -pdf -outdir=../../.codex-build/final_report main.tex
cd ../..
python scripts/package_final_submission.py
```

The final PDF, editable report source ZIP and `team_6_project_code.zip` are written
to `deliverables/final_submission_main/`. The packager includes the latest README,
CODE_GUIDE, Python/JavaScript/PowerShell sources and verifies archive hashes.


## 5. Running the full experiments

These are full-budget runs. Training takes hours on a CPU. Always use a new
`--output` folder. A runner refuses to resume a folder whose recorded config,
code or data differ.

Data needed for full runs:

| Experiment | Input |
| --- | --- |
| Topology transfer, cascades | `data/processed/routes.csv`, `data/processed/tfl/tube_edges.csv` (committed) |
| Freight transfer and capacity | GLSN workbooks from `download_freight_data.py` |
| Timetable recovery | BTS 2025-Q2 On-Time zips, DB1B Market, T-100 Segment under `data/raw/bts_2025_q2/` (see `data/SOURCES.md`) |

To rebuild the derived inputs from raw downloads:

```bash
python scripts/build_airline_routes.py --input data/raw/bts/On_Time_Reporting_Carrier_On_Time_Performance_2026_7.zip
                                           # BTS July 2026 -> routes.csv (byte-identical to the committed file)
python scripts/build_tfl_domain.py         # data/raw/tfl/tube_route_sequences/*.json -> tube_edges.csv
python scripts/build_t100_capacity.py      # T-100 zips -> t100_route_capacity.csv
python scripts/build_operational_split.py  # On-Time zips -> operational_date_split.json
```

Experiment commands:

```bash
# 1. Airline/Tube topology sources, frozen transfer and ablations
python scripts/run_final_study.py --check-only
python scripts/run_final_study.py --stage transfer --output outputs/new_study

# 2. Freight: incoming frozen transfer, freight-source training, reverse transfer
python scripts/run_freight_transfer.py --stage frozen        --source-study outputs/new_study/transfer --output outputs/new_freight
python scripts/run_freight_source.py   --stage freight-train --source-study outputs/new_study/transfer --output outputs/new_freight
python scripts/run_freight_transfer.py --stage reverse       --source-study outputs/new_study/transfer --output outputs/new_freight

# 3. Common simulated-capacity task (train sources, then the frozen 3x3 test)
python scripts/run_unified_capacity.py --stage all --output outputs/new_capacity

# 4. Airline overload cascades (no training)
python scripts/run_final_study.py --stage cascade --output outputs/new_study

# 5. Airline timetable recovery: train and validate first, then test once
python scripts/run_conditional_recovery.py --config configs/conditional_recovery_v1.json --output outputs/new_timetable
python scripts/run_conditional_recovery.py --config configs/conditional_recovery_v1.json --output outputs/new_timetable --evaluate-test

# 6. Controlled freight corridor (no training; uses the six frozen capacity weights)
python scripts/run_freight_corridor.py --output outputs/new_corridor
```

How the reported freight and capacity results were actually produced: two
drivers chained the stages above under a memory guard (`run_memory_guarded.py`,
2 GB limit, up to three retries after a memory stop). They are hard-wired to the
canonical folders `outputs/freight_transfer_v1` and `outputs/unified_capacity_v1`,
and skip any stage whose completion marker already exists.

```bash
# waits for the frozen stage, then runs freight-train and reverse
python scripts/run_freight_pipeline.py --frozen-worker-pid <PID of run_freight_transfer.py --stage frozen>
# waits for all three freight markers, runs the capacity study, then summarize_three_domain.py
python scripts/run_capacity_pipeline.py --freight-controller-pid <PID of run_freight_pipeline.py>
```

The report builders read the canonical folders (`outputs/final_study_v2`,
`outputs/freight_transfer_v1`, `outputs/unified_capacity_v1`,
`outputs/conditional_recovery_memoryfix_v2`, `outputs/freight_corridor_v1`).
To analyze a new run, update the builder inputs and create a new evidence manifest for that run. Changing only a folder path will fail the original sealed-evidence check.

## 6. Parameters and allowed values

### 6.1 Command-line options

| Script | Option | Meaning | Allowed values (default) |
| --- | --- | --- | --- |
| `run_final_study.py` | `--stage` | which study to run | `all`, `transfer`, `capacity`, `cascade` (`all`) |
| | `--output` | parent output folder; each stage writes a subfolder | path (`outputs/final_study_v2`) |
| | `--check-only` | validate configs and inputs, run nothing | flag |
| `run_freight_transfer.py` | `--stage` | `frozen`: airline/Tube sources tested on freight; `freight-train`: train freight sources; `reverse`: freight sources tested on airline/Tube | `frozen`, `freight-train`, `reverse`, `all` (`frozen`) |
| | `--source-study` | completed topology transfer folder holding the source models | path (`outputs/final_study_v2/transfer`) |
| | `--output` | freight output folder; keep the same one for all stages | path (`outputs/freight_transfer_v1`) |
| | `--check-only` | validate only | flag |
| `run_freight_source.py` | same options as `run_freight_transfer.py` | runs `freight-train` with exact-resume checkpoints; needs the `frozen` stage finished | |
| `run_unified_capacity.py` | `--stage` | `train` sources, `test` the frozen matrix, or both | `train`, `test`, `all` (`all`) |
| | `--output` | output folder | path (`outputs/unified_capacity_v1`) |
| | `--check-only` | validate only | flag |
| `run_conditional_recovery.py` | `--config` | settings file (Section 6.5) | path (`configs/conditional_recovery_v1.json`) |
| | `--output` | output folder | path (`outputs/conditional_recovery_v1`) |
| | `--evaluate-test` | run the held-out test after validation has frozen the model choice | flag (off) |
| | `--check-only` | validate only | flag |
| `run_freight_corridor.py` | `--config` | corridor settings (Section 6.6) | path (`configs/freight_corridor_v1.json`) |
| | `--output` | output folder | path (`outputs/freight_corridor_v1`) |
| `run_complete_transfer.py`, `run_cascade_study.py`, `run_complete_capacity.py` | `--config`, `--output`, `--check-only` | individual stages called by `run_final_study.py` | config path, folder, flag |
| `run_conditional_low_memory.py` | `--study` | existing timetable study folder to resume with a disk-backed daily cache | path (required) |
| | `--prepare-only` | build and verify the cache, then stop | flag |
| `run_unified_capacity_runtime.py` | same options as `run_unified_capacity.py` | resumes an existing capacity run (its `--output` must hold `protocol.json`) with file-lock retries for Windows | |
| `run_freight_pipeline.py` | `--frozen-worker-pid` | process ID of the running frozen-stage worker to wait for; if the frozen stage is already complete, a PID that is not running is accepted | integer (required) |
| `run_capacity_pipeline.py` | `--freight-controller-pid` | process ID of the running `run_freight_pipeline.py` to wait for; if all freight markers exist, a PID that is not running is accepted | integer (required) |
| `download_freight_data.py` | `--check-only` | verify existing files without downloading | flag |
| `build_airline_routes.py` | `--input` | BTS On-Time Performance CSV, or the BTS ZIP holding one CSV | path (required) |
| | `--output` | route table to write | path (`data/processed/routes.csv`) |

The other data-preparation and report scripts in Sections 3 and 5 take no options.
The audit, runtime-helper and milestone scripts listed in docs/CODE_GUIDE.md print
their options with `--help`. Milestone entry points are described in Section 10.

### 6.2 Topology transfer: `configs/final_transfer_v2.json`

The runner requires exactly these keys.

| Key | Meaning | Allowed values | Formal value |
| --- | --- | --- | --- |
| `episodes` | training episodes per source policy | integer >= 1 | 2000 |
| `adapt_episodes` | fine-tuning budget for the target-adaptation comparison | integer >= 1 | 300 |
| `seeds` | training seeds | >= 3 distinct integers | [42, 43, 44] |
| `test_pairs` | held-out OD pairs per target network | 1 to the size of the test split | 200 |
| `validation_pairs` | source-validation OD pairs used for checkpoint selection | 1 to the size of the validation split | 48 |
| `random_repeats` | random-attack realizations per condition | integer >= 1 | 5 |
| `methods` | learners; all must be present | exactly `mlp_guided`, `gnn_bc`, `gnn_rl`, `gnn_guided`, `gnn_1hop`, `gnn_no_prior` | all six |
| `fractions` | share of nodes or edges removed | values in [0, 1]; must include 0, 0.05, 0.1, 0.2, 0.3 | [0, 0.05, 0.1, 0.2, 0.3] |

Method meanings: `mlp_guided` is the main pooled MLP with teacher guidance.
`gnn_bc` is imitation only, `gnn_rl` is RL only, `gnn_guided` is RL plus imitation
with message passing, `gnn_1hop` sees one hop instead of two, and `gnn_no_prior`
hides the nominal-map features.

Fixed in code (`src/transnet/robust_learning.py`, `topology_transfer.py`): two-hop
observation, 64-step route limit, discount 0.95, Adam learning rate 5e-4, replay
buffer 2,048, mini-batch 8, target-network update every 100 steps, gradient clip
5, exploration 0.35 decaying to 0.05, training attack fractions {0, 0.05, 0.1, 0.2},
OD split 70/15/15 over pairs at least two hops apart.

### 6.3 Overload cascades: `configs/final_cascade.json`

| Key | Meaning | Allowed values | Formal value |
| --- | --- | --- | --- |
| `policies` | rerouting rules; all required | exactly `static`, `shortest`, `capacity_only`, `multi_factor` | all four |
| `scopes` | what fails | exactly `node`, `edge`, `compound` | all three |
| `attacks` | how failures are chosen | exactly `random`, `targeted` | both |
| `fractions` | share of elements removed | values in [0, 1]; must include 0, 0.1, 0.2, 0.3 | [0, 0.1, 0.2, 0.3] |
| `tolerances` | headroom alpha; link capacity = (1 + alpha) x original flow | non-empty, each >= 0 | [0.2, 0.5, 1.0] |
| `random_repeats` | realizations per random condition | integer >= 1 | 3 |
| `max_hops` | longest reroute considered | integer >= 1 | 3 |
| `weights` | `multi_factor` edge-cost weights | keys `distance`, `delay`, `utilization`, `connections`; each >= 0, `distance` > 0, sum = 1 | 0.55, 0.15, 0.25, 0.05 |

### 6.4 Common simulated-capacity task (constants in `scripts/run_unified_capacity.py`)

This study has no config file. Its settings are the `CONFIG` dictionary at the
top of the script and are recorded in the output `protocol.json`.

| Name | Meaning | Allowed values | Formal value |
| --- | --- | --- | --- |
| `seeds` | training seeds | distinct integers | [42, 43, 44] |
| `train_batches` | training batches per source/method/seed | integer >= 1 | 40 |
| `train_requests`, `test_requests` | unit requests per batch | integer >= 1 | 64, 64 |
| `demand_pool` | held-out OD corridors sampled per batch | integer >= 1 | 16 |
| `validation_every` | batches between source-validation checks | integer >= 1 | 4 |
| `methods` | variants | `guided_two_hop` (main), `rl_two_hop`, `guided_one_hop`, `guided_local_progress` | all four |
| `fractions` | attack fractions | values in [0, 1] | [0, 0.05, 0.1, 0.2, 0.3] |
| `pressures` | expected share of capacity initially *available* (not removed) | values in (0, 1] | [0.25, 0.5, 1.0] |
| `random_repeats` | random-attack realizations | integer >= 1 | 5 |
| `alpha` | learning rate | > 0 | 0.001 |
| `discount` | Q-learning discount | [0, 1] | 1.0 |
| `hidden_size` | hidden units in the Q MLP | integer >= 1 | 24 |
| `teacher_weight` | weight of the teacher cross-entropy term | >= 0 | 0.2 |

Capacities are rank-mapped to 2 to 8 normalized units. Reward is
1 - 0.02 x (cost + delay) for a delivered request and -1 for a rejection.

### 6.5 Airline timetable recovery: `configs/conditional_recovery_v1.json`

| Key | Meaning | Allowed values | Formal value |
| --- | --- | --- | --- |
| `episodes` | training episodes per model | integer >= 1 | 1000 |
| `requests` | passenger requests per scenario | integer >= 1 | 50 |
| `airport_limit` | busiest airports kept in each daily network | integer | 30 |
| `seeds` | training seeds | >= 3 distinct integers | [42, 43, 44] |
| `methods` | variants; all required | exactly `pooled_batch`, `linked_batch`, `linked_local` | all three |
| `test_dates` | held-out evaluation dates | subset of `test_dates` in `data/processed/2025_q2/operational_date_split.json` | 6 dates |
| `fractions` | airport/route failure fractions | values in [0, 1] | [0, 0.1, 0.2, 0.3] |
| `capacity_losses` | seat loss applied to affected routes | values in [0, 1] | [0, 0.5] |
| `affected_route_fraction` | share of routes receiving the seat loss | [0, 1] | 0.5 |
| `repeats` | random realizations per condition | integer >= 1 | 3 |
| `spare_fractions` | share of seats that can be allocated (simulated booking headroom) | distinct values in (0, 1] | [1, 0.5, 0.2, 0.1] |

Variant meanings: `pooled_batch` pools all successor flights and is guided by the
joint-batch teacher. `linked_batch` keeps each candidate's own successors, with
the same teacher. `linked_local` keeps linked inputs but is guided by the
single-request teacher (selected by validation). The test uses a 40-minute
minimum connection, at most 3 legs and a 30-unit connection penalty.

`configs/final_capacity_v2.json` configures the older airline capacity-shock
study run by `run_final_study.py --stage capacity`. It uses the same keys except
`variants` (all five of `mlp_guided_2hop`, `gnn_guided_2hop`, `gnn_rl_2hop`,
`gnn_guided_1hop`, `gnn_capacity_masked`), and requires `airport_limit` >= 20,
fractions including 0/0.1/0.2/0.3, and capacity losses including 0 and 0.5.
`configs/operational_training.json` holds the default settings read by
`formal_training.load_training_config`; the final studies do not use it.

### 6.6 Freight corridor: `configs/freight_corridor_v1.json`

| Key | Meaning | Allowed values | Formal value |
| --- | --- | --- | --- |
| `requests_per_case` | shipments per scenario | integer >= 1 | 64 |
| `scenario_seeds` | seeds for price and delay perturbations | distinct integers | 101 to 105 |
| `disruptions` | availability states | `normal`, `suez_closed`, `rail_closed`, `suez_and_rail_closed` | all four |
| `sea_price_multipliers` | multiplier on sea-leg prices only | > 0 | [1, 2, 3] |
| `remaining_capacity_fractions` | share of leg capacity available | (0, 1] | [0.25, 0.5, 1] |
| `delivery_deadlines_days` | deadline used for on-time auditing | > 0 | [50, 70] |
| `scenario_variation` (v) | per leg, price is scaled by a factor drawn from [1-v, 1+v] and extra delay up to v x leg days is added | [0, 1) | 0.1 |
| `cost_scale_usd` | divisor turning USD into normalized cost | > 0 | 8000 |
| `delay_value_usd_per_day` | USD value of one day of extra delay | >= 0 | 50 |
| `model_sources`, `training_seeds`, `method` | which frozen capacity policies to load | must exist in `outputs/unified_capacity_v1/models` | airline/freight, 42 to 44, `guided_two_hop` |
| `legs` | `[origin, destination, mode, assumed USD, assumed days, capacity]` | mode `sea`, `rail` or `transfer`; positive numbers | 10 legs |
| `routes` | prespecified paths | node lists over `legs` | `suez`, `cape`, `hybrid` |

All corridor prices, durations and capacities are assumptions, not quotes or
measurements.

## 7. Outputs

| Location | Contents |
| --- | --- |
| `outputs/<study>/protocol.json` | config, code hashes and data hashes, written before training |
| `outputs/<study>/policy_results.csv` | one row per policy, condition and seed |
| `outputs/<study>/*COMPLETE*.json` | completion markers with output hashes |
| `outputs/<study>/models/` | small frozen weights kept for verification |
| `deliverables/three_domain_results/` | condition-balanced summary CSVs and figures (`START_HERE.txt` explains them) |
| `deliverables/freight_corridor/` | corridor summaries, `READ_RESULTS.txt` |
| `report/final/` | report source, generated tables and figures, `result_audit.json` |

Service rates always keep the original denominator: requests whose endpoint
failed count as unserved. Random repeats are averaged within each condition
before conditions and seeds are averaged. Seed SD describes variation across
three training seeds; it is not a confidence interval.

## 8. Reproducibility rules

- Do not edit files listed in a `protocol.json` `code_sha256` entry (most of
  `src/transnet/` and the formal runners). The report builder and every resume
  path re-check these hashes and will refuse to run. Docs/CODE_GUIDE.md explains
  each of these files.
- `.gitattributes` disables line-ending conversion for code and results, so
  hashes match on every platform. Do not re-save these files with a different
  line ending.
- Use a fresh `--output` folder for any new run.

## 9. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Final evidence source changed: ...` or `Source changed: ...` | a pinned code or result file was modified; restore it with `git checkout -- <file>` |
| `FileNotFoundError ... freight_glsn_2018/*.xlsx` | run `python scripts/download_freight_data.py` |
| `Resume refused` / `Protocol changed; use fresh output` | the output folder belongs to a run with different settings; choose a new `--output` |
| `scripts/package_final_submission.py` fails on `.codex-build/final_report/main.pdf` | compile the report into that folder first; the packager copies the PDF from there |
| `ModuleNotFoundError: torch` | install `requirements-transfer.txt` |

## 10. Earlier milestone code

The Milestone 1 airline analysis and the Milestone 2 prototypes are kept for
reference. They are not needed for the final results and their outputs are not
in the repository. Milestone metrics differ from the final ones: for example,
the milestone LWCC divides by the *surviving* node count, while the final study
divides by the original node count.

**Warning:** `transnet.experiments` writes `routes.csv` into `--processed-dir`
(default `data/processed`), and its route filter differs from the one used for
the final graph. Pass another folder so the committed `data/processed/routes.csv`
is not overwritten.

```bash
# Milestone 1: random vs targeted airport failures and repair strategies
python -m transnet.experiments --input data/raw/bts/<On-Time file>.zip --processed-dir outputs/milestone1/data --output-dir outputs/milestone1
# Milestone teacher-student prototype (needs the graph pickle written above)
python -m transnet.teacher_student --graph outputs/milestone1/data/airline_graph.gpickle --output-dir outputs/milestone1
# 2025-Q2 supply/demand tables and their alignment diagnostic
python -m transnet.capacity_demand --on-time data/raw/bts_2025_q2/ontime/*.zip --db1b-market <DB1B Market zip>
python -m transnet.capacity_demand_analysis
# Structural statistics and drawings of a graph pickle
python scripts/analyze_graph.py --input outputs/milestone1/data/airline_graph.gpickle
python scripts/visualize_graph.py --input outputs/milestone1/data/airline_graph.gpickle --mode top
```

| Entry point | Option | Meaning | Allowed values (default) |
| --- | --- | --- | --- |
| `transnet.experiments` | `--input` | BTS On-Time CSV, or a ZIP holding one CSV; needs `ORIGIN`/`DEST` (or `Origin`/`Dest`) | path (required) |
| | `--output-dir` | tables and figures | path (`outputs`) |
| | `--processed-dir` | where `routes.csv` and `airline_graph.gpickle` are written | path (`data/processed`) |
| | `--seed` | seed for OD sampling and random failures | integer (42) |
| | `--replicates` | random-failure and random-repair repetitions per intensity | integer >= 1 (10) |
| | `--minimum-route-flights` | drop routes with fewer operated flights | integer >= 1 (4) |
| `transnet.teacher_student` | `--graph` | pickled airline graph | path (`data/processed/airline_graph.gpickle`) |
| | `--output-dir`, `--seed` | output folder, random seed | path (`outputs`), integer (42) |
| `transnet.capacity_demand` | `--on-time` | one or more monthly On-Time CSV/ZIP files | paths (required) |
| | `--db1b-market` | quarterly DB1B Market CSV/ZIP | path (required) |
| | `--output-dir` | output folder | path (`data/processed/2025_q2`) |
| `transnet.capacity_demand_analysis` | `--supply`, `--demand`, `--output-dir` | tables written by `capacity_demand`, output folder | paths (`data/processed/2025_q2/route_supply.csv`, `.../od_demand.csv`, `outputs`) |
| `analyze_graph.py` | `--input`, `--output-dir`, `--prefix`, `--title`, `--top` | graph pickle, output folder, file-name prefix, plot title, number of top nodes listed | path, path, text, text, integer >= 1 (10) |
| `visualize_graph.py` | `--mode` | `top`: busiest subgraph; `ego`: neighbourhood of `--center`; `full`: whole graph | `top`, `ego`, `full` (`top`) |
| | `--center`, `--radius` | node ID and hop radius for `ego` mode | node ID, integer >= 1 (1) |
| | `--max-nodes`, `--max-edges`, `--labels` | drawing limits | integers >= 1 (50, 150, 30) |
| | `--edge ORIGIN DEST` | highlight and describe one link | two node IDs |

The Milestone 2 runners `run_formal_airline_training.py`, `run_transfer_robustness.py`,
`train_formal_static_domain.py`, `train_real_operational_day.py` and
`train_unified_local_policy.py` print their options with `--help`;
`train_operational_prototype.py` and `run_formal_operational_training.py` take none.

Further documentation: [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) (code),
[data/SOURCES.md](data/SOURCES.md) (data provenance),
[report/final/README.txt](report/final/README.txt) (report build),
[deliverables/three_domain_results/START_HERE.txt](deliverables/three_domain_results/START_HERE.txt) (results).
