"""Full matched airline capacity-shock and retrained-observation study."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import sys
import scipy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from transnet.airline_experiments import AirlineScenario, BTSOperationalData
from transnet.capacity_study import (VARIANTS, capacity_shock, new_student, run_episode,
    save_student_atomic, load_student, save_training_state, restore_training_state)
from transnet.formal_training import load_operational_split
from transnet.operational_resilience import solve_global_teacher
from run_complete_transfer import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def scenario(date, seed, scope, kind, fraction):
    return dict(date=date, seed=int(seed), failure_scope=scope, failure_type=kind,
                failure_fraction=float(fraction), initial_delay_minutes=30)


def episode(data, payload, config, loss):
    flights, demand, _ = data.build_episode(AirlineScenario(**payload), requests_per_episode=config["requests"],
        airport_limit=config["airport_limit"], departure_slots_per_hour=30)
    flights = capacity_shock(flights, loss, config["affected_route_fraction"], payload["seed"] + 11000000)
    return flights, demand


def validation_cases(split):
    # Fully cross severity and capacity loss, on one validation date per month.
    dates = {}
    for date in sorted(split.validation_dates):
        dates.setdefault(date[:7], date)
    cases = []
    for date, scope, kind, fraction, loss in itertools.product(
            dates.values(), ["vertex", "edge"], ["random", "targeted"], [.1, .2], [0., .5]):
        cases.append({"scenario": scenario(date, 1000100, scope, kind, fraction), "capacity_loss": loss})
    return cases


def training_cases(split, config, seed):
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(config["episodes"]):
        payload = scenario(str(rng.choice(split.train_dates)), int(rng.integers(0,1000000)),
            str(rng.choice(["vertex", "edge"])), str(rng.choice(["random", "targeted"])), float(rng.choice([0., .1, .2])))
        cases.append({"scenario": payload, "capacity_loss": float(rng.choice([0., .5]))})
    return cases


def evaluate_models(data, payload, loss, config, models):
    flights, demand = episode(data, payload, config, loss)
    # Same complete demand and same three-leg feasible set as every local actor.
    start = time.perf_counter()
    teacher = solve_global_teacher(flights, demand, max_legs=3)
    seconds = time.perf_counter() - start
    if not teacher.is_optimal:
        raise RuntimeError("Teacher did not certify an optimum")
    requested = sum(request.passengers for request in demand)
    served = sum(request.passengers for request in demand if teacher.assignments[request.request_id] is not None)
    result = [{"variant": "teacher", "training_seed": -1, "utility": teacher.objective_value,
               "service_rate": served / requested, "served_passengers": served, "requested_passengers": requested,
               "seconds": seconds, "teacher_certificate": teacher.solver_message,
               "seat_capacity": sum(f.seats for f in flights if not f.cancelled)}]
    nominal_payload = {**payload, "failure_fraction": 0., "initial_delay_minutes": 0}
    nominal, _ = episode(data, nominal_payload, config, 0.)
    for baseline in ["greedy", "static_route", "two_hop_greedy"]:
        values = run_episode(flights, demand, baseline, static_flights=nominal)
        result.append({"variant": baseline, "training_seed": -1, **values})
    for (variant, seed), model in models.items():
        before = model_bytes(model)
        values = run_episode(flights, demand, variant, model)
        if before != model_bytes(model):
            raise RuntimeError("Evaluation changed policy weights")
        result.append({"variant": variant, "training_seed": seed, **values})
    for row in result:
        if row["requested_passengers"] != requested:
            raise RuntimeError("Teacher/policy request denominator differs")
        if row["utility"] > teacher.objective_value + 1e-6:
            raise RuntimeError("Policy exceeds matched exact teacher utility")
        row["teacher_utility"] = teacher.objective_value
    return result


def model_bytes(model):
    names = [name for name in ["encoder", "message", "hidden", "output"] if hasattr(model, name)]
    return b"".join(getattr(model, name).tobytes() for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final_capacity_v2.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/final_capacity_v2"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text(encoding="utf-8"))
    split = load_operational_split()
    if set(c["variants"]) != set(VARIANTS) or len(set(c["seeds"])) < 3:
        raise ValueError("Complete study requires all observation/method variants and at least three seeds")
    if not set(c["test_dates"]).issubset(split.test_dates):
        raise ValueError("Test dates must belong to the held-out date split")
    if min(c["episodes"], c["requests"], c["repeats"]) < 1 or c["airport_limit"] < 20:
        raise ValueError("Formal study requires positive run sizes and at least 20 airports")
    if not {0., .1, .2, .3}.issubset(c["fractions"]) or not {0., .5}.issubset(c["capacity_losses"]):
        raise ValueError("Missing baseline/10/20/30% failures or capacity-shock comparison")
    files = [ROOT / "data/processed/2025_q2/t100_route_capacity.csv",
             ROOT / "data/processed/2025_q2/operational_date_split.json"]
    for subfolder in ["ontime", "db1b"]:
        found = sorted((ROOT / "data/raw/bts_2025_q2" / subfolder).glob("*.zip"))
        if not found:
            raise FileNotFoundError(f"Missing BTS {subfolder} archives")
        files.extend(found)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    print("Capacity study preflight:", c, flush=True)
    if args.check_only:
        print("CHECK PASSED: inputs and date splits exist; no training/results produced.")
        return
    # Archive hashes guard resume against changed raw schedule or demand data.
    def file_hash(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                h.update(block)
        return h.hexdigest()
    sources = [ROOT / name for name in ["src/transnet/capacity_study.py", "src/transnet/local_policy.py",
        "src/transnet/airline_domain.py", "src/transnet/airline_experiments.py", "src/transnet/operational_resilience.py",
        "src/transnet/domains.py", "src/transnet/decision_contract.py", "src/transnet/schedule_clock.py",
        "scripts/run_complete_capacity.py", "scripts/run_complete_transfer.py"]]
    protocol = {"config": c, "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}, "sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in files + sources},
                "scope": "Airline timetable with T100 mean-seat and DB1B-derived request proxies; synthetic shocks, not observed incidents.",
                "teacher": "Exact joint capacity-constrained utility optimizer; all requests; maximum three legs.",
                "student_teacher": "Training guidance optimizes a residual single request, not the future batch.",
                "mask": "Capacity/load masked at both hops; feasible action sets still reveal whether a flight can carry a request.",
                "units": "Utility is per request as in existing teacher; service is passenger-weighted.",
                "time": "Decision timing excludes episode construction; do not equate local and global tasks."}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        if json.loads((out / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume refused: data/code/config changed; use a fresh output")
    else:
        if any(out.iterdir()):
            raise ValueError("Nonempty output without matching protocol")
        atomic_json(out / "protocol.json", protocol)
    if (out / "COMPLETED.json").exists():
        print("Already complete:", out)
        return
    print(json.dumps({"phase":"loading_schedule"}),flush=True)
    data = BTSOperationalData()
    print(json.dumps({"phase":"schedule_loaded", "rows":len(data.schedule)}),flush=True)
    atomic_json(out / "clock_alignment.json", getattr(data, "clock_diagnostics", {}))
    if not set(c["test_dates"]).issubset(set(data.schedule.FlightDate)):
        raise ValueError("Held-out dates missing from loaded schedules")
    validation = validation_cases(split)
    atomic_json(out / "validation_cases.json", validation)
    models = {}
    for variant in c["variants"]:
        for seed in c["seeds"]:
            folder = out / "models" / f"{variant}_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "TRAINING_COMPLETE.json").exists():
                plan = training_cases(split, c, seed)
                signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
                model, first_episode, best, history = restore_training_state(folder, variant, seed, signature)
                started = time.perf_counter()
                print(json.dumps({"phase":"training_start", "variant":variant, "seed":seed,
                    "resume_after_episode":first_episode, "total_episodes":c["episodes"]}), flush=True)
                for step in range(first_episode + 1, c["episodes"] + 1):
                    payload, loss = plan[step-1]["scenario"], plan[step-1]["capacity_loss"]
                    flights, demand = episode(data, payload, c, loss)
                    run_episode(flights, demand, variant, model, training=True, epsilon=max(.03,.3*(1-step/c["episodes"])))
                    if step % max(1, c["episodes"]//10) == 0 or step == c["episodes"]:
                        values = [run_episode(*episode(data, case["scenario"], c, case["capacity_loss"]), variant, model)
                                  for case in validation]
                        score = float(np.mean([v["utility"] for v in values]))
                        history.append({"episode": step, "validation_utility": score})
                        if score > best:
                            best = score
                            save_student_atomic(model, folder / "best.npz", variant, seed)
                        atomic_json(folder / "history.json", history)
                        print(json.dumps({"variant":variant,"seed":seed,**history[-1]}),flush=True)
                    if step % 10 == 0 or step == c["episodes"]:
                        save_training_state(folder, model, variant, seed, step, best, history, signature)
                        progress=dict(phase="training", variant=variant, seed=seed, episode=step,
                            total_episodes=c["episodes"], elapsed_seconds=round(time.perf_counter()-started,2))
                        atomic_json(folder / "progress.json", progress)
                        print(json.dumps(progress),flush=True)
                atomic_json(folder / "TRAINING_COMPLETE.json", {"episodes": c["episodes"], "scenario_sha256": signature,
                    "parameters": sum(getattr(model, name).size for name in ["encoder", "message", "hidden", "output"] if hasattr(model, name))})
            models[variant, seed] = load_student(folder / "best.npz", variant, seed)
    for seed in c["seeds"]:
        signatures = {json.loads((out/"models"/f"{v}_{seed}"/"TRAINING_COMPLETE.json").read_text())["scenario_sha256"] for v in c["variants"]}
        if len(signatures) != 1:
            raise RuntimeError("Policy training received different exogenous scenario streams")
    chunks = out / "evaluation"
    chunks.mkdir(exist_ok=True)
    rows, contexts = [], 0
    for date,scope,kind,fraction,repeat in itertools.product(c["test_dates"], ["vertex","edge","compound"],
            ["random","targeted"], c["fractions"], range(c["repeats"])):
        # Repeated zero/deterministic targeted scenarios are redundant, not independent evidence.
        if repeat and (kind == "targeted" or fraction == 0):
            continue
        payload = scenario(date, 2000100 + repeat, scope, kind, fraction)
        for loss in c["capacity_losses"]:
            path = chunks / f"{date}_{scope}_{kind}_{fraction:.3f}_{loss:.3f}_{repeat}.json"
            if path.exists():
                batch = json.loads(path.read_text())
            else:
                batch = [{**payload, "capacity_loss": loss, "repeat": repeat, **row}
                         for row in evaluate_models(data, payload, loss, c, models)]
                atomic_json(path,batch)
            if len(batch) != 4 + len(c["variants"]) * len(c["seeds"]):
                raise RuntimeError("Incomplete capacity evaluation chunk")
            rows.extend(batch)
            contexts += 1
            print("Evaluated",path.name,flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "episode_results.csv",index=False)
    keys = ["failure_scope","failure_type","failure_fraction","capacity_loss","variant","training_seed"]
    # Average dates/draws within each declared attack condition first.
    balanced = raw.groupby(keys,as_index=False).mean(numeric_only=True)
    balanced.to_csv(out / "balanced_conditions.csv",index=False)
    summary = balanced.groupby(keys[:-1],as_index=False).agg(service_rate=("service_rate","mean"),
        seed_std=("service_rate","std"),utility=("utility","mean"),teacher_utility=("teacher_utility","mean"))
    summary["utility_fraction"] = summary.utility / summary.teacher_utility.replace(0,np.nan)
    summary.to_csv(out / "summary.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,kind in zip(axes,["random","targeted"]):
        selected=summary[(summary.failure_scope=="compound") & (summary.failure_type==kind) & (summary.capacity_loss==.5)]
        for variant,group in selected.groupby("variant"):
            ax.errorbar(group.failure_fraction,group.service_rate,yerr=group.seed_std.fillna(0),marker="o",capsize=2,label=variant)
        ax.set(title=f"Compound {kind}; 50% seat loss on half of surviving routes",xlabel="Failure fraction",ylabel="Passenger service rate",ylim=(-.03,1.03))
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "capacity_robustness.png",dpi=180)
    plt.close(fig)
    atomic_json(out / "COMPLETED.json", {"evaluation_contexts":contexts,"policy_rows":len(raw),"training_runs":len(models)})
    print("COMPLETE:",out)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
