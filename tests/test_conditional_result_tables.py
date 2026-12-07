from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_conditional_results import summarize


def test_service_gain_is_percentage_points_and_seed_sd_is_preserved():
    frame=pd.DataFrame(dict(method=['learned']*3,training_seed=[42,43,44],
        utility=[110.,120.,130.],service_rate=[.80,.82,.84],
        utility_gain=[10.,20.,30.],service_gain=[-.02,0.,.02]))
    row=summarize(frame,['method']).iloc[0]
    assert row.n_seeds==3
    assert row.utility_mean==120 and row.utility_seed_sd==10
    assert row.service_gain_pp==pytest.approx(0)
    assert row.service_gain_pp_seed_sd==pytest.approx(2.)


def test_baseline_does_not_acquire_fake_training_seed_uncertainty():
    frame=pd.DataFrame(dict(method=['two_hop_greedy'],training_seed=[-1],
        utility=[100.],service_rate=[.8],utility_gain=[0.],service_gain=[0.]))
    row=summarize(frame,['method']).iloc[0]
    assert row.n_seeds==1 and pd.isna(row.utility_seed_sd)
