"""Conservation, real competition, feature visibility, and shared actions."""
from pathlib import Path
import sys
import unittest
import networkx as nx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from transnet.unified_capacity_domain import CapacityScenario,CapacityReservationDomain,REJECT


def scenario(graph,shared=False):
    edges=set(graph.edges())
    return CapacityScenario({e:1 for e in edges},{e:0 for e in edges},
        {e:.1 for e in edges},{e:.2 for e in edges},frozenset(edges),(),shared)

class CapacityDomainTest(unittest.TestCase):
    def test_requests_compete_and_completed_flow_stays_consumed(self):
        graph=nx.DiGraph([("a","b"),("b","c")]); env=CapacityReservationDomain(graph,scenario(graph))
        env.begin_request("a","c")
        for _ in range(2):env.step(env.teacher_next_action())
        self.assertEqual(env.served,1);self.assertEqual(sum(env.remaining.values()),0)
        env.begin_request("a","c");self.assertEqual(env.available_actions(),(REJECT,))
        env.step(REJECT);self.assertEqual(env.metrics()["served_fraction"],.5)
        env.assert_capacity_invariant()
    def test_rejection_rolls_back_tentative_reservation_only(self):
        graph=nx.DiGraph([("a","b"),("b","c"),("a","d")]);env=CapacityReservationDomain(graph,scenario(graph))
        env.begin_request("a","d");env.step(env.ids[("a","d")])
        env.begin_request("a","c");env.step(env.ids[("a","b")]);env.step(REJECT)
        self.assertEqual(env.remaining[("a","b")],1)
        self.assertEqual(env.remaining[("a","d")],0)
        env.assert_capacity_invariant()
    def test_reverse_arcs_share_freight_capacity(self):
        graph=nx.DiGraph(nx.path_graph(["a","b","c"]))
        env=CapacityReservationDomain(graph,scenario(graph,True))
        env.begin_request("a","b");env.step(env.ids[("a","b")])
        env.begin_request("b","a")
        self.assertNotIn(env.ids[("b","a")],env.available_actions())
        self.assertEqual(env.teacher_next_action(),REJECT)
    def test_remote_failure_is_hidden_from_local_observation(self):
        graph=nx.DiGraph([("a","b"),("b","c"),("c","d"),("d","e")]);base=scenario(graph)
        disrupted=CapacityScenario(base.capacity,base.background,base.cost,base.delay,base.available_edges-{("d","e")},())
        a=CapacityReservationDomain(graph,base);b=CapacityReservationDomain(graph,disrupted)
        first=a.begin_request("a","e");second=b.begin_request("a","e")
        self.assertEqual(first,second)
        self.assertEqual(b.teacher_next_action(),REJECT)
    def test_mask_covers_both_hops_without_changing_feasibility(self):
        graph=nx.DiGraph([("a","b"),("b","c"),("c","d")])
        env=CapacityReservationDomain(graph,scenario(graph),mask=(0,1,5))
        obs=env.begin_request("a","d")
        for edge in obs.local_edges+obs.second_hop_edges:
            self.assertEqual(edge.remaining_capacity_ratio,0.)
            self.assertEqual(edge.load_ratio,0.)
            self.assertEqual(edge.destination_progress,0.)
        self.assertIn(env.ids[("a","b")],env.available_actions())
    def test_delay_and_cost_enter_teacher_choice(self):
        graph=nx.DiGraph([("a","b"),("b","d"),("a","c"),("c","d")]);base=scenario(graph)
        costs=dict(base.cost);costs[("a","b")]=4.
        env=CapacityReservationDomain(graph,CapacityScenario(base.capacity,base.background,costs,base.delay,base.available_edges,()))
        env.begin_request("a","d");self.assertEqual(env.teacher_next_action(),env.ids[("a","c")])
    def test_hop_limit_rolls_back_and_reset_preserves_batch(self):
        graph=nx.DiGraph([("a","b"),("b","c")]);env=CapacityReservationDomain(graph,scenario(graph),max_hops=1)
        env.begin_request("a","c");_,_,done,info=env.step(env.ids[("a","b")])
        self.assertTrue(done);self.assertEqual(info["served"],0.);self.assertEqual(sum(env.remaining.values()),2)
    def test_local_progress_retains_visible_goal_identity(self):
        graph=nx.DiGraph([("a","b"),("b","d"),("a","c"),("c","e"),("e","d")])
        env=CapacityReservationDomain(graph,scenario(graph),progress_prior="local")
        obs=env.begin_request("a","d")
        values={edge.destination:edge.destination_progress for edge in obs.local_edges}
        self.assertGreater(values["b"],0.)
        self.assertEqual(values["c"],0.)
        env.step(env.ids[("a","b")])
        obs=env.current_observation()
        destination=next(edge for edge in obs.local_edges if edge.destination=="d")
        self.assertEqual(destination.destination_progress,1.)
    def test_local_progress_does_not_use_remote_nominal_paths(self):
        graph=nx.DiGraph([("a","b"),("b","c"),("c","d"),("d","e")])
        env=CapacityReservationDomain(graph,scenario(graph),progress_prior="local")
        obs=env.begin_request("a","e")
        self.assertTrue(all(edge.destination_progress==0. for edge in obs.local_edges+obs.second_hop_edges))
        self.assertGreater(env._nominal_distances["e"]["a"],0)
    def test_transaction_rewards_match_reported_utility(self):
        graph=nx.DiGraph([("a","b"),("b","c"),("a","d")]);env=CapacityReservationDomain(graph,scenario(graph))
        rewards=[]
        env.begin_request("a","d");rewards.append(env.step(env.ids[("a","d")])[1])
        env.begin_request("a","c");rewards.append(env.step(env.ids[("a","b")])[1]);rewards.append(env.step(REJECT)[1])
        self.assertEqual(rewards[1],0.)
        values=env.metrics();utility=values["served_fraction"]-.01*(values["total_cost"]+values["total_delay"])/2
        self.assertAlmostEqual(utility,(sum(rewards)+2)/(2*2))
        self.assertAlmostEqual(values["total_cost"],.1)
        self.assertAlmostEqual(values["total_delay"],.2)
    def test_missing_and_invalid_capacity_rejected(self):
        graph=nx.DiGraph([("a","b")]);base=scenario(graph)
        for cap in ({}, {("a","b"):-1}, {("a","b"):1.5}):
            with self.assertRaises(ValueError):CapacityReservationDomain(graph,CapacityScenario(cap,base.background,base.cost,base.delay,base.available_edges,()))

if __name__=="__main__":unittest.main()
