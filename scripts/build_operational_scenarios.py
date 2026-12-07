"""Generate seeded airline disruption scenarios over the operational date split.

Legacy helper from the milestone phase. Each scenario has a date, seed, failure
scope (vertex/edge), type (random/targeted), fraction (1/5/10%) and an initial
delay of 0, 30 or 60 minutes.
"""
import json
import argparse
from pathlib import Path

import numpy as np

from transnet.formal_training import load_operational_split


FAILURE_FRACTIONS = (0.01, 0.05, 0.10)
BASE_CONDITIONS = [(scope, failure_type) for scope in ("vertex", "edge") for failure_type in ("random", "targeted")]


def make_scenarios(dates, count, seed, conditions):
    """Return ``count`` scenarios, cycling evenly through every scope/type/fraction combination."""
    rng = np.random.default_rng(seed)
    assignments = [(scope, failure_type, fraction) for scope, failure_type in conditions for fraction in FAILURE_FRACTIONS]
    rng.shuffle(assignments)
    assignments = [assignments[index % len(assignments)] for index in range(count)]
    return [
        {
            "date": str(rng.choice(dates)),
            "seed": int(rng.integers(0, 2**31 - 1)),
            "failure_scope": scope,
            "failure_type": failure_type,
            "failure_fraction": fraction,
            "initial_delay_minutes": int(rng.choice([0, 30, 60])),
        }
        for scope, failure_type, fraction in assignments
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/processed/2025_q2/operational_scenarios_vertex_edge.json")
    parser.add_argument("--compound-test", action="store_true", help="Reserve random and centrality-targeted airport-and-route failures for test only.")
    args = parser.parse_args()
    split = load_operational_split()
    evaluation_conditions = BASE_CONDITIONS + ([('compound', failure_type) for failure_type in ("random", "targeted")] if args.compound_test else [])
    manifest = {
        "train": make_scenarios(split.train_dates, 100000, 42, BASE_CONDITIONS),
        "validation": make_scenarios(split.validation_dates, 40, 43, BASE_CONDITIONS),
        "test": make_scenarios(split.test_dates, 100, 44, evaluation_conditions),
    }
    output = Path(args.output); output.write_text(json.dumps(manifest), encoding='utf-8'); print(output)


if __name__ == '__main__': main()
