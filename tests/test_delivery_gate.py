from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from check_recovery_delivery import judge,check


def test_tradeoff_is_not_overall_method_advantage():
    data=pd.DataFrame(dict(training_seed=[42,43,44],utility_gain=[100,120,90],service_gain=[-.02,-.01,0]))
    assert not judge(data,[42,43,44])["method_advantage_supported"]


def test_all_seed_positive_gain_with_retained_service_is_supported():
    data=pd.DataFrame(dict(training_seed=[42,43,44],utility_gain=[100,120,90],service_gain=[0,.01,0]))
    assert judge(data,[42,43,44])["method_advantage_supported"]


def test_missing_run_does_not_become_a_ready_result(tmp_path):
    result=check(tmp_path/"absent")
    assert not result["empirical_comparison_complete"]
    assert not result["method_advantage_supported"]
