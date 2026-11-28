import csv
import hashlib
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_presentation_evidence import extract,ROOT


def write_fixture(run):
    run.mkdir(parents=True,exist_ok=True)
    methods=['pooled_batch','linked_batch','linked_local']
    config=dict(methods=methods,seeds=[42,43,44],spare_fractions=[1.,.5,.2,.1],
        fractions=[0.,.1,.2,.3],capacity_losses=[0.,.5],repeats=3,test_dates=list(range(6)))
    (run/'protocol.json').write_text(json.dumps({'config':config}))
    hashes={}
    for method in methods:
        for seed in config['seeds']:
            folder=run/'models'/f'{method}_{seed}';folder.mkdir(parents=True)
            weights=folder/'best.npz';weights.write_bytes(b'SYNTHETIC UNIT FIXTURE ONLY')
            hashes[folder.name]=hashlib.sha256(weights.read_bytes()).hexdigest()
            (folder/'TRAINING_COMPLETE.json').write_text(json.dumps({'episodes':1000}))
    (run/'FROZEN_SELECTION.json').write_text(json.dumps(dict(selected_method='linked_batch',checkpoints=hashes)))
    (run/'VALIDATION_COMPLETE.json').write_text('{}')
    (run/'TEST_COMPLETE.json').write_text(json.dumps(dict(cases=2016,models=9,policy_rows=26208)))
    rows=[]
    for method in methods+['two_hop_greedy','greedy','static_route','teacher']:
        for index,seed in enumerate(config['seeds'] if method in methods else [-1]):
            for spare in config['spare_fractions']:
                utility=210+10*index if method in methods else 300 if method=='teacher' else 100
                service=.8+.01*(index-1) if method in methods else .8
                rows.append(dict(method=method,training_seed=seed,spare_fraction=spare,
                    utility=utility,service_rate=service,utility_gain=utility-100,service_gain=service-.8))
    with (run/'test_by_seed.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def test_validation_scores_cannot_populate_final_template(tmp_path):
    (tmp_path/'validation_gain_by_seed.csv').write_text('utility\n999999\n')
    result=extract(ROOT,tmp_path)
    assert not result['recovery_final']
    assert all(value=='Pending' for row in result['recovery_table'] for value in row[1:])


def test_marker_without_complete_frozen_comparison_is_rejected(tmp_path):
    (tmp_path/'TEST_COMPLETE.json').write_text('{}')
    with pytest.raises(ValueError,match='Incomplete frozen final comparison'):
        extract(ROOT,tmp_path)


def test_complete_frozen_comparison_fills_all_methods_and_units(tmp_path):
    write_fixture(tmp_path)
    result=extract(ROOT,tmp_path)
    assert result['recovery_final'] and result['selected_method']=='linked_batch'
    assert len(result['recovery_table'])==7
    assert result['recovery_table'][1][1]=='220 +/- 10'
    assert result['recovery_table'][1][2]=='80.00%'
    assert result['recovery_table'][1][3]=='+120'
    assert result['recovery_table'][1][4]=='+0.00 pp'
    assert not result['recovery_assessment']['method_advantage_supported']
