"""End-to-end continuation and matched-control checks for shared capacity."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import networkx as nx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from transnet.topology_transfer import make_network
from transnet.unified_capacity_study import scenario,evaluate,fingerprint
spec=importlib.util.spec_from_file_location("capacity_runner",ROOT/"scripts/run_unified_capacity.py")
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

class SharedCapacityStudyTest(unittest.TestCase):
    def setUp(self):
        self.n=make_network("freight",nx.DiGraph(nx.cycle_graph(9)))
        self.profiles={"freight":({e:2 for e in self.n.graph.edges()},{e:.2 for e in self.n.graph.edges()})}
    def test_pressure_is_coupled_and_demands_identical(self):
        cases=[scenario(self.n,*self.profiles["freight"],"test",123,"edge","random",.1,p,requests=16,pool_size=4) for p in (.25,.5,1.)]
        self.assertTrue(all(case.requests==cases[0].requests and case.available_edges==cases[0].available_edges for case in cases))
        for edge in self.n.graph.edges():
            loads=[case.background[edge] for case in cases]
            self.assertGreaterEqual(loads[0],loads[1]);self.assertGreaterEqual(loads[1],loads[2])
            self.assertEqual(cases[0].background[edge],cases[0].background[edge[::-1]])
    def test_resource_pressure_has_measurable_effect(self):
        case=scenario(self.n,*self.profiles["freight"],"test",123,"edge","random",0.,.5,requests=64,pool_size=2)
        limited=evaluate(self.n,case,"global_teacher")
        unlimited=evaluate(self.n,case,"global_teacher_unbounded")
        self.assertGreater(unlimited["served_fraction"],limited["served_fraction"])
        self.assertGreater(limited["consumed_capacity_units"],0)
        self.assertEqual(sum(limited["od_success"]),limited["served"])
    def test_training_resume_matches_and_full_test_matrix_seals(self):
        old=dict(runner.CONFIG)
        runner.CONFIG.update(train_batches=4,train_requests=4,test_requests=4,demand_pool=2,
            validation_every=2,seeds=[42],methods=list(runner.METHODS),fractions=[0.],pressures=[.5],random_repeats=1)
        try:
            with tempfile.TemporaryDirectory(prefix="capacity_study_") as directory,contextlib.redirect_stdout(io.StringIO()):
                root=Path(directory);pause=root/"pause"
                runner.train(self.n,self.profiles,"guided_two_hop",42,root/"full","test-protocol")
                pause.write_text("pause");os.environ["TRANSNET_PAUSE_REQUEST"]=str(pause)
                try:
                    with self.assertRaises(SystemExit) as stopped:
                        runner.train(self.n,self.profiles,"guided_two_hop",42,root/"resumed","test-protocol")
                    self.assertEqual(stopped.exception.code,75)
                finally:os.environ.pop("TRANSNET_PAUSE_REQUEST",None)
                pause.unlink()
                runner.train(self.n,self.profiles,"guided_two_hop",42,root/"resumed","test-protocol")
                a=runner.load(root/"full/best.pkl");b=runner.load(root/"resumed/best.pkl")
                self.assertEqual(fingerprint(a["model"]),fingerprint(b["model"]))
                self.assertEqual(json.loads((root/"full/TRAINING_COMPLETE.json").read_text()),json.loads((root/"resumed/TRAINING_COMPLETE.json").read_text()))
                import shutil
                folder=root/"matrix/models/freight_guided_two_hop_42";folder.parent.mkdir(parents=True)
                shutil.copytree(root/"full",folder)
                for method in runner.CONFIG["methods"]:
                    if method=="guided_two_hop":continue
                    runner.train(self.n,self.profiles,method,42,root/method,"test-protocol")
                    shutil.copytree(root/method,folder.parent/f"freight_{method}_42")
                (root/"matrix/evaluation").mkdir()
                runner.test_all({"freight":self.n},self.profiles,root/"matrix","test-protocol")
                complete=json.loads((root/"matrix/TEST_COMPLETE.json").read_text())
                self.assertEqual(complete["contexts"],4);self.assertEqual(complete["policy_units"],32)
                self.assertTrue((root/"matrix/summary.csv").exists())
        finally:
            runner.CONFIG.clear();runner.CONFIG.update(old)

if __name__=="__main__":unittest.main()
