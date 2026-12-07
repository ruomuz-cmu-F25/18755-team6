"""Freight failure units, frozen inference, and cache-equivalence checks."""
import importlib.util
from pathlib import Path
import random
import sys
import unittest
import networkx as nx
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from transnet import topology_transfer as topo
from transnet.freight_transfer import attack, freight_graph, install_bounded_cache
from transnet.robust_learning import RoutingNetwork, METHODS, fingerprint
spec=importlib.util.spec_from_file_location("freight_runner",ROOT/"scripts/run_freight_transfer.py")
runner=importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)

class FreightTransferTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cache=topo._OBSERVATIONS
        self.n=topo.make_network("freight",nx.DiGraph(nx.cycle_graph(9)))
    def tearDown(self):
        topo._OBSERVATIONS=self.cache
    def test_physical_link_failure_removes_both_directions(self):
        for kind in ("random","targeted"):
            graph=attack(self.n,"edge",kind,.3,17)
            self.assertEqual(graph.number_of_edges(),self.n.graph.number_of_edges()-4)
            self.assertTrue(all(graph.has_edge(v,u) for u,v in graph.edges()))
        self.assertEqual(attack(self.n,"edge","random",1,17).number_of_edges(),0)
    def test_original_domains_keep_identical_failures(self):
        self.n.name="rail"
        for scope in ("edge","node"):
            for kind in ("random","targeted"):
                a=attack(self.n,scope,kind,.3,17)
                b=topo.attack(self.n,scope,kind,.3,17)
                self.assertEqual(set(a),set(b)); self.assertEqual(set(a.edges()),set(b.edges()))
    def test_cache_eviction_keeps_features_and_predictions_exact(self):
        model=RoutingNetwork(METHODS["gnn_guided"]).eval()
        pairs=topo.sample_pairs(self.n,"test",10,13)
        expected=topo.evaluate(model,self.n,self.n.graph,pairs,include_details=True)
        before=fingerprint(model)
        install_bounded_cache()
        actual=runner.bounded_evaluate(model,self.n,self.n.graph,pairs)
        self.assertEqual(expected,actual)
        self.assertEqual(before,fingerprint(model))
        self.assertNotIn(self.n.graph,topo._OBSERVATIONS)
        for origin,target in self.n.splits["train"][:50]:
            topo.observation(self.n,self.n.graph,origin,target,{origin})
        self.assertLessEqual(len(topo._OBSERVATIONS[self.n.graph]),24)
    def test_real_source_is_verified_and_symmetric(self):
        graph,path=freight_graph(ROOT)
        self.assertEqual(len(graph),887)
        self.assertEqual(graph.number_of_edges(),28104)
        self.assertTrue(all(graph.has_edge(v,u) for u,v in graph.edges()))
    def test_od_splits_are_disjoint(self):
        a,b,c=(set(self.n.splits[k]) for k in ("train","validation","test"))
        self.assertTrue(a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c))

if __name__=="__main__": unittest.main()
