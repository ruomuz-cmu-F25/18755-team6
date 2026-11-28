"""Summarize only the completed incoming freight transfer, without training."""
from pathlib import Path
import hashlib
import json
import math
import os
from decimal import Decimal, ROUND_HALF_UP
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("static_route", "random", "nominal_greedy", "two_hop_greedy", "teacher")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent_label(value):
    # Round display values consistently after removing binary-float noise.
    number = Decimal(str(round(float(value), 12))) * 100
    return str(number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) + "%"


def main():
    folder = ROOT / "outputs/freight_transfer_v1"
    seal = json.loads((folder / "FROZEN_COMPLETE.json").read_text())
    assert seal["expected_policy_units"] == seal["total_saved_policy_units"] == 2132
    protocol = json.loads((folder / "protocol.json").read_text())
    cfg = protocol["config"]
    contexts = {(scope, kind, float(fraction), repeat)
        for scope in ("node", "edge") for kind in ("random", "targeted")
        for fraction in cfg["fractions"]
        for repeat in range(cfg["random_repeats"] if kind == "random" and fraction else 1)}
    identities = {(source, method, seed, "zero_shot")
        for source in ("airline", "rail") for method in cfg["methods"] for seed in cfg["seeds"]}
    identities |= {("baseline", method, -1, "baseline") for method in BASELINES}
    expected = {context + identity for context in contexts for identity in identities}
    rows, seen, hashes = [], set(), {}
    for path in sorted((folder / "evaluation").glob("policy*.json")):
        value = json.loads(path.read_text())
        row = value["row"]
        if row["network"] != "freight" or row["source"] not in ("airline", "rail", "baseline"):
            continue
        key = tuple(row[k] for k in ("scope", "attack", "fraction", "repeat",
                                     "source", "method", "training_seed", "mode"))
        assert key in expected and key not in seen
        seen.add(key)
        outcomes, steps = row["od_success"], row["od_steps"]
        assert len(outcomes) == len(steps) == cfg["test_pairs"] == 200
        assert set(outcomes) <= {0, 1}
        assert abs(sum(outcomes) / 200 - row["service_rate"]) < 1e-10
        assert 0 <= row["service_rate"] <= row["oracle_service_rate"] + 1e-10 <= 1 + 1e-10
        assert math.isfinite(row["service_rate"])
        hashes[path.name] = digest(path)
        rows.append({k: v for k, v in row.items() if k not in ("od_success", "od_steps")})
    assert seen == expected and len(rows) == 2132 and len(contexts) == 52
    for rel, sha in protocol["code_sha256"].items():
        assert digest(ROOT / rel) == sha, rel
    for value in protocol["source_checkpoints"].values():
        assert digest(Path(value["path"])) == value["sha256"]
    out = ROOT / "deliverables/freight_frozen_results"
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "INCOMING_COMPLETE.json"
    if complete.exists():
        complete.unlink()
    raw = pd.DataFrame(rows)
    metrics = ["service_rate", "oracle_service_rate"]
    keys = ["source", "method", "mode", "training_seed", "scope", "attack", "fraction"]
    balanced = raw.groupby(keys, as_index=False)[metrics].mean()
    seeds = balanced.groupby(["source", "method", "mode", "training_seed", "fraction"], as_index=False)[metrics].mean()
    summary = seeds.groupby(["source", "method", "mode", "fraction"], as_index=False).agg(
        service_rate=("service_rate", "mean"), seed_sd=("service_rate", "std"),
        oracle_service_rate=("oracle_service_rate", "mean"))
    balanced.to_csv(out / "condition_results.csv", index=False)
    seeds.to_csv(out / "by_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    at10 = summary[summary.fraction == .1]
    at10.to_csv(out / "transfer_10pct.csv", index=False)
    labels = [("baseline", "static_route", "Original route", "#8A8A8A", ":"),
              ("airline", "mlp_guided", "Airline-trained MLP", "#247BA0", "-"),
              ("rail", "mlp_guided", "Tube-trained MLP", "#177E89", "-"),
              ("baseline", "two_hop_greedy", "Two-hop greedy", "#C26829", "--"),
              ("baseline", "teacher", "Global teacher", "#10283F", "-.")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex=True, sharey=True)
    for i, scope in enumerate(("node", "edge")):
        for j, kind in enumerate(("random", "targeted")):
            ax = axes[i, j]
            for source, method, label, color, style in labels:
                part = balanced[(balanced.source == source) & (balanced.method == method)
                    & (balanced.scope == scope) & (balanced.attack == kind)]
                curve = part.groupby("fraction").service_rate.mean().sort_index()
                ax.plot(curve.index * 100, curve.values * 100, label=label, color=color,
                        linestyle=style, linewidth=1.8, marker="o", markersize=3)
            ax.set_title(f"{scope.capitalize()} removal: {kind}")
            ax.set_ylim(0, 103)
            ax.set_xticks([0, 5, 10, 20, 30])
            ax.grid(alpha=.25)
            if i == 1: ax.set_xlabel("Attack fraction (%)")
            if j == 0: ax.set_ylabel("Fixed OD pairs served (%)")
    fig.suptitle("Frozen transfer to freight: topology routing", fontsize=16)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, .035))
    fig.text(.5, .012, "200 held-out ODs; three training seeds. Freight edges represent shared liner services.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, .94))
    fig.savefig(out / "attack_curves.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for i, (source, method, label, color, style) in enumerate(labels):
        row = at10[(at10.source == source) & (at10.method == method)].iloc[0]
        error = 100 * row.seed_sd if source != "baseline" else None
        ax.bar(i, 100 * row.service_rate, color=color, yerr=error, capsize=4)
        ax.text(i, 100 * row.service_rate + 2.5, percent_label(row.service_rate), ha="center", fontsize=11)
    ax.set_xticks(range(len(labels)), [item[2].replace(" ", "\n", 1) for item in labels])
    ax.set_ylim(0, 103)
    ax.set_ylabel("Fixed OD pairs served (%)")
    ax.set_title("Incoming frozen freight transfer at 10% attacks")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.text(.5, .025, "Equal weight for node/edge and random/targeted conditions. Error bars: training-seed SD for learned policies only.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / "transfer_10pct.png", dpi=170)
    plt.close(fig)
    report = ["COMPLETED INCOMING FREIGHT TRANSFER", "", "52 full conditions, 2132 policy units, 200 fixed held-out OD pairs.",
        "Models frozen from source-only training/validation. No freight weight updates.",
        "Nominal target-map information is allowed. Remote current failures remain hidden.",
        "Random repeats are averaged within conditions before equal condition weighting.",
        "Main plots use the MLP comparison already used by the final presentation; all six methods remain in the tables.",
        "", "At 10% attack intensity (means across node/edge and random/targeted conditions):"]
    for source, method, label, color, style in labels:
        row = at10[(at10.source == source) & (at10.method == method)].iloc[0]
        report.append(f"{label}: {100 * row.service_rate:.4f}% served")
    report += ["", "Interpretation: source-trained policies retain useful routing performance on the unseen freight graph.",
        "At this setting the two-hop rule also reaches the full-information reachability reference.",
        "These results do not establish an advantage over greedy, or observed freight-capacity recovery.",
        "Higher targeted node-removal levels show larger gaps to global reachability; the 10% mean does not describe every severity.",
        "Ports sharing a liner service are linked; hops are not asserted to be consecutive sailing legs.",
        "Three seed means describe variability, not significance or formal equivalence.",
        "Freight-source training, reverse transfer and shared-capacity validation are separate pending stages.",
        "Rebuild: python scripts/prepare_freight_frozen_results.py"]
    (out / "READ_RESULTS.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    record = dict(stage="incoming_frozen_only", policies=2132, contexts=52,
        protocol_sha256=digest(folder / "protocol.json"),
        evaluation_manifest_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        source_script_sha256=digest(Path(__file__)),
        output_sha256={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != complete.name})
    temp = complete.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temp.replace(complete)
    print("Verified incoming freight results:", out)


if __name__ == "__main__":
    main()
