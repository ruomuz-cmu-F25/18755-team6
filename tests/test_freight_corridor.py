"""Meaningful corridor checks: independent closures, shared capacity and deadlines."""
from pathlib import Path
import json
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
from run_freight_corridor import build,evaluate
from transnet.capacity_student import CapacityMLP
from transnet.unified_capacity_study import fingerprint

class CorridorTest(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((ROOT/'configs/freight_corridor_v1.json').read_text())
        self.k=dict(case_id=0,disruption='suez_closed',sea_price_multiplier=1.,remaining_fraction=1.,deadline_days=70,scenario_seed=101)
    def run_policy(self,policy,k=None,model=None):
        k=self.k if k is None else k
        return evaluate(self.c,k,*build(self.c,k),policy,model)[0]
    def test_red_sea_closure_preserves_the_other_corridors(self):
        graph,case,*_=build(self.c,self.k)
        self.assertNotIn(('Singapore_port','Suez_gateway'),case.available_edges)
        self.assertIn(('Singapore_port','Cape_of_Good_Hope'),case.available_edges)
        self.assertIn(('Karachi_rail','Istanbul_rail_via_Iran'),case.available_edges)
    def test_extra_route_adds_service_under_matched_capacity(self):
        cape=self.run_policy('cape_only');mixed=self.run_policy('global_cost_delay')
        self.assertEqual(cape['served'],32);self.assertEqual(mixed['served'],48)
        self.assertEqual(mixed['cape_shipments'],32);self.assertEqual(mixed['hybrid_shipments'],16)
    def test_rail_closure_removes_hybrid_service(self):
        k={**self.k,'disruption':'suez_and_rail_closed'}
        self.assertEqual(self.run_policy('hybrid_only',k)['served'],0)
        self.assertEqual(self.run_policy('global_cost_delay',k)['served'],32)
    def test_deadline_reference_does_not_count_late_journeys(self):
        k={**self.k,'deadline_days':35}
        self.assertEqual(self.run_policy('deadline_reference',k)['served'],0)
        self.assertGreater(self.run_policy('cape_only',k)['served'],0)
        self.assertEqual(self.run_policy('cape_only',k)['on_time_rate'],0)
    def test_evaluation_does_not_train_or_mutate_weights(self):
        model=CapacityMLP(seed=7);before=fingerprint(model)
        self.run_policy('student_test',model=model)
        self.assertEqual(fingerprint(model),before)

if __name__=='__main__':unittest.main()
