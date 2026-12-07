"""Exact resume must match the original v2 learner, not just finish."""
from pathlib import Path
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import networkx as nx
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from transnet import robust_learning as original
from transnet import freight_training as resumed
from transnet.freight_transfer import install_bounded_cache
from transnet.topology_transfer import make_network

class ExactResumeTest(unittest.TestCase):
    def test_resume_matches_original_weights_and_scenario_stream(self):
        torch.set_num_threads(1)
        install_bounded_cache()
        network=make_network("toy",nx.DiGraph(nx.cycle_graph(9)))
        for method in ("mlp_guided","gnn_guided"):
            with self.subTest(method=method), tempfile.TemporaryDirectory(prefix="freight_resume_") as directory:
                root=Path(directory); pause=root/"pause.txt"
                with contextlib.redirect_stdout(io.StringIO()):
                    expected=original.train(network,method,12,42,root/"original",3)
                    pause.write_text("pause")
                    os.environ["TRANSNET_PAUSE_REQUEST"]=str(pause)
                    try:
                        with self.assertRaises(SystemExit) as stopped:
                            resumed.train(network,method,12,42,root/"resumed",3)
                        self.assertEqual(stopped.exception.code,75)
                    finally:
                        os.environ.pop("TRANSNET_PAUSE_REQUEST",None)
                    pause.unlink()
                    actual=resumed.train(network,method,12,42,root/"resumed",3)
                self.assertEqual(original.fingerprint(expected),original.fingerprint(actual))
                a=json.loads((root/"original/TRAINING_COMPLETE.json").read_text())
                b=json.loads((root/"resumed/TRAINING_COMPLETE.json").read_text())
                self.assertEqual(a,b)
                self.assertEqual(json.loads((root/"original/history.json").read_text()),json.loads((root/"resumed/history.json").read_text()))

if __name__=="__main__":unittest.main()
