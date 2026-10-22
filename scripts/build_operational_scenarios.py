import json
from pathlib import Path

import numpy as np

from transnet.formal_training import load_operational_split


def make_scenarios(dates, count, seed):
    rng = np.random.default_rng(seed)
    return [{"date": str(rng.choice(dates)), "seed": int(rng.integers(0, 2**31 - 1)), "failure_type": str(rng.choice(["random", "targeted"])), "failure_fraction": float(rng.choice([0.01, 0.05, 0.10])), "initial_delay_minutes": int(rng.choice([0, 30, 60]))} for _ in range(count)]


def main():
    split = load_operational_split()
    manifest = {"train": make_scenarios(split.train_dates, 100000, 42), "validation": make_scenarios(split.validation_dates, 40, 43), "test": make_scenarios(split.test_dates, 100, 44)}
    output = Path('data/processed/2025_q2/operational_scenarios.json'); output.write_text(json.dumps(manifest), encoding='utf-8'); print(output)


if __name__ == '__main__': main()
