"""A two-hop policy must associate continuations with the correct action."""
from pathlib import Path
import sys
import unittest
import networkx as nx
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from transnet.unified_capacity_domain import CapacityScenario,CapacityReservationDomain
from transnet.capacity_student import CapacityMLP


def make_observation(names=None,radius=2):
    graph=nx.DiGraph([("a","b"),("a","c"),("b","d"),("c","d")])
    names=names or {node:node for node in graph}
    graph=nx.relabel_nodes(graph,names)
    edges=set(graph.edges());blocked=(names["c"],names["d"])
    scenario=CapacityScenario({e:2 for e in edges},{e:0 for e in edges},{e:.1 for e in edges},
        {e:.2 for e in edges},frozenset(edges-{blocked}),())
    env=CapacityReservationDomain(graph,scenario,radius=radius)
    return env,env.begin_request(names["a"],names["d"])

class CapacityStudentTest(unittest.TestCase):
    def test_two_hop_can_identify_usable_continuation_when_first_hops_match(self):
        env,obs=make_observation()
        first,second=obs.action_feature_matrix[:2]
        np.testing.assert_array_equal(first[:18],second[:18])
        self.assertNotEqual(first[22],second[22])
        model=CapacityMLP();model.hidden[:]=0.;model.output[:]=0.
        model.hidden[22,0]=1.;model.output[0]=1.
        choice=obs.local_edges[int(np.argmax(model.values(obs)))].edge_id
        self.assertEqual(choice,env.ids[("a","b")])
    def test_one_hop_has_no_continuation_features(self):
        _,obs=make_observation(radius=1)
        self.assertTrue((obs.action_feature_matrix[:,18:]==0).all())
    def test_mask_covers_all_candidate_and_context_copies(self):
        _,obs=make_observation()
        masked=obs.with_feature_mask((0,1,5))
        columns=[base+index for base in (0,6,12,18,24) for index in (0,1,5)]
        self.assertTrue((masked.action_feature_matrix[:,columns]==0).all())
        self.assertEqual([e.edge_id for e in obs.local_edges],[e.edge_id for e in masked.local_edges])
    def test_node_renaming_does_not_change_corresponding_scores(self):
        _,a=make_observation();mapping={"a":"origin","b":"z_route","c":"a_route","d":"goal"}
        _,b=make_observation(mapping)
        model=CapacityMLP(seed=42)
        scores_a={e.destination:v for e,v in zip(a.local_edges,model.values(a))}
        scores_b={e.destination:v for e,v in zip(b.local_edges,model.values(b))}
        for node,value in scores_a.items():self.assertAlmostEqual(value,scores_b[mapping[node]],places=12)
    def test_zero_observation_can_learn_negative_rejection_value(self):
        from types import SimpleNamespace
        obs=SimpleNamespace(local_edges=[SimpleNamespace(edge_id="reject")],action_feature_matrix=np.zeros((1,30)))
        model=CapacityMLP()
        self.assertEqual(model.values(obs)[0],0.)
        model.update(obs,"reject",-1.,None,True)
        self.assertLess(model.values(obs)[0],0.)
    def test_teacher_cross_entropy_gradient_matches_finite_difference(self):
        from types import SimpleNamespace
        import copy
        obs=SimpleNamespace(local_edges=[SimpleNamespace(edge_id=str(i)) for i in range(3)],
            action_feature_matrix=np.random.default_rng(1).uniform(0,1,(3,30)))
        original=CapacityMLP(hidden_size=3,alpha=1e-5);original.hidden_bias[:]=2.
        updated=copy.deepcopy(original);updated.imitate(obs,"1",weight=1.)
        def loss(model):
            values=model.values(obs);shift=values-values.max()
            return -shift[1]+np.log(np.exp(shift).sum())
        epsilon=1e-6
        for name,index in [("hidden",(0,0)),("hidden",(12,2)),("output",1),("hidden_bias",2)]:
            values=getattr(original,name);before=values[index]
            values[index]=before+epsilon;plus=loss(original)
            values[index]=before-epsilon;minus=loss(original);values[index]=before
            numerical=(plus-minus)/(2*epsilon)
            actual=(getattr(updated,name)[index]-before)/original.alpha
            self.assertAlmostEqual(actual,-numerical,places=6)
        self.assertEqual(updated.output_bias,original.output_bias)
    def test_fingerprint_covers_biases(self):
        from transnet.unified_capacity_study import fingerprint
        model=CapacityMLP();before=fingerprint(model)
        model.output_bias=.1;self.assertNotEqual(before,fingerprint(model))
        model.output_bias=0.;model.hidden_bias[0]=.1;self.assertNotEqual(before,fingerprint(model))
    def test_single_action_imitation_does_not_invent_ranking_loss(self):
        graph=nx.DiGraph([("a","b")]);edges=set(graph.edges())
        case=CapacityScenario({e:1 for e in edges},{e:1 for e in edges},{e:.1 for e in edges},{e:0. for e in edges},frozenset(edges),())
        env=CapacityReservationDomain(graph,case);obs=env.begin_request("a","b")
        model=CapacityMLP();before=model.hidden.copy();model.imitate(obs,obs.local_edges[0].edge_id)
        np.testing.assert_array_equal(before,model.hidden)

if __name__=="__main__":unittest.main()
