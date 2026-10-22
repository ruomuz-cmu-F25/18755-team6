import json

import numpy as np
import pytest

from transnet.formal_training import load_operational_split


def test_split_is_disjoint_and_samples_only_training_dates(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train_dates": ["a"], "validation_dates": ["b"], "test_dates": ["c"]}), encoding="utf-8")
    split = load_operational_split(path)
    assert split.sample_train_date(np.random.default_rng(1)) == "a"


def test_split_rejects_date_leakage(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train_dates": ["a"], "validation_dates": ["a"], "test_dates": ["c"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_operational_split(path)
