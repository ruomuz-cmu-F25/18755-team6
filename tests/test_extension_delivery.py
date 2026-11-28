"""Independent final-grid coverage and balanced comparison tests."""
from pathlib import Path
from itertools import product
import sys
import unittest
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from transnet.extension_delivery import (verify_grid,merge_topology,paired_capacity,
    capacity_binding,od_distance_metrics,structural_auc,TOPO_METHODS,TOPO_BASELINES,CAP_METHODS,CAP_BASELINES)


def fixture(capacity,domains=("airline","rail","freight"),seeds=(42,43,44),fractions=(0.,.05,.1,.2,.3),repeats=5):
    rows=[]
    for target,scope,kind,fraction in product(domains,("node","edge"),("random","targeted"),fractions):
        n=repeats if kind=="random" and fraction>0 else 1
        for repeat in range(n):
            for pressure in ([.25,.5,1.] if capacity else [None]):
                context=dict(network=target,scope=scope,attack=kind,fraction=fraction,repeat=repeat)
                if capacity:context["pressure"]=pressure
                baselines=CAP_BASELINES if capacity else TOPO_BASELINES
                methods=CAP_METHODS if capacity else TOPO_METHODS
                policies=[("baseline",m,-1,"baseline") for m in baselines]
                policies.extend((s,m,seed,"in_domain" if s==target else "zero_shot") for s,m,seed in product(domains,methods,seeds))
                for source,method,seed,mode in policies:
                    rows.append({**context,"source":source,"method":method,"training_seed":seed,"mode":mode,
                        "service_rate":.5,"oracle_service_rate":.8,"served_fraction":.5,"total_cost":6.4,"total_delay":0.,
                        "consumed_capacity_units":5,"capacity_saturated_resource_fraction":.5,"initial_capacity_saturated_resource_fraction":.2})
    return pd.DataFrame(rows)

class FinalGridTest(unittest.TestCase):
    def test_fixed_od_efficiency_keeps_unreachable_demand_in_denominator(self):
        import networkx as nx
        graph=nx.DiGraph([("a","b"),("b","c")]);graph.add_node("z")
        values=od_distance_metrics(graph,[("a","c"),("c","a"),("a","z")])
        self.assertAlmostEqual(values["reachable_od_fraction"],1/3)
        self.assertEqual(values["mean_shortest_hops_when_reachable"],2.)
        self.assertAlmostEqual(values["fixed_od_reciprocal_hop_efficiency"],1/6)
    def test_auc_records_actual_observed_interval(self):
        frame=pd.DataFrame([dict(network="freight",scope="node",attack="random",fraction=f,
            largest_weak_component_fraction=l,reachable_od_fraction=r,fixed_od_reciprocal_hop_efficiency=e)
            for f,l,r,e in [(0.,1.,1.,.5),(.3,.5,0.,0.)]])
        result=structural_auc(frame).set_index("metric")
        self.assertAlmostEqual(result.loc["reachable_od_fraction","normalized_auc"],.5)
        self.assertAlmostEqual(result.loc["largest_weak_component_fraction","normalized_auc"],.75)
        self.assertTrue((result.attack_interval_max==.3).all())
    def test_full_production_grid_sizes(self):
        self.assertEqual(verify_grid(fixture(False))["policy_units"],9204)
        self.assertEqual(verify_grid(fixture(True),capacity=True)["policy_units"],18720)
    def test_same_count_wrong_condition_is_rejected(self):
        rows=fixture(True);rows.loc[0,"source"]="unknown"
        with self.assertRaises(ValueError):verify_grid(rows,capacity=True)
    def test_duplicate_reused_controls_must_agree(self):
        row=fixture(False).query("source=='baseline'").iloc[[0]].copy()
        original=row.drop(columns="source")
        merged=merge_topology(original,row)
        self.assertEqual(len(merged),1)
        row.loc[row.index[0],"service_rate"]=.4
        with self.assertRaises(ValueError):merge_topology(original,row)
    def test_random_repeats_do_not_outweigh_targeted_conditions(self):
        rows=fixture(True,domains=("airline",),seeds=(42,),fractions=(.1,))
        student=rows.method=="guided_two_hop"
        rows.loc[student&(rows.attack=="random"),"served_fraction"]=.8
        rows.loc[student&(rows.attack=="targeted"),"served_fraction"]=.2
        seeds,summary=paired_capacity(rows)
        selected=summary[summary.method=="guided_two_hop"]
        self.assertTrue((selected.service_delta_pp.abs()<1e-10).all())
    def test_capacity_controls_match_exact_scenario(self):
        rows=fixture(True,domains=("airline",),seeds=(42,),fractions=(0.,))
        rows.loc[rows.method=="global_teacher_unbounded","served_fraction"]=.8
        controls=capacity_binding(rows)
        self.assertEqual(len(controls),12)
        self.assertTrue(((controls.service_difference_unbounded_minus_limited_pp-30).abs()<1e-10).all())

if __name__=="__main__":unittest.main()
