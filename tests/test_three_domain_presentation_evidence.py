"""Slide statistics and readiness gates must not promote partial evidence."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"scripts"))
from build_three_domain_evidence import aggregate,extract
from refresh_three_domain_presentation import fixture,notes

class PresentationEvidenceTest(unittest.TestCase):
    def test_random_repeats_have_equal_condition_weight(self):
        rows=[]
        for scope in ("node","edge"):
            for kind in ("random","targeted"):
                for repeat in range(5 if kind=="random" else 1):
                    rows.append(dict(source="airline",network="rail",scope=scope,attack=kind,fraction=.1,
                        repeat=repeat,method="mlp_guided",mode="zero_shot",training_seed=42,
                        service_rate=1. if kind=="random" else 0.))
        result=aggregate(pd.DataFrame(rows));self.assertEqual(len(result),1)
        self.assertAlmostEqual(result.iloc[0]["mean"],.5)
    def test_incomplete_inputs_do_not_become_final_slides(self):
        with tempfile.TemporaryDirectory(prefix="presentation_gate_") as directory:
            root=Path(directory)
            with self.assertRaises(FileNotFoundError):extract(root)
            self.assertFalse((root/"deliverables/three_domain_results/presentation").exists())
    def test_changed_sealed_artifact_is_rejected_before_reading_tables(self):
        with tempfile.TemporaryDirectory(prefix="presentation_seal_") as directory:
            root=Path(directory);folder=root/"deliverables/three_domain_results";folder.mkdir(parents=True)
            (folder/"table.csv").write_text("changed")
            (folder/"SYNTHESIS_COMPLETE.json").write_text(json.dumps({"output_sha256":{"table.csv":"incorrect"}}))
            with self.assertRaisesRegex(ValueError,"artifact changed"):extract(root)
    def test_script_keeps_eight_main_slides_and_one_backup(self):
        import re
        data=fixture();script=notes(data)
        self.assertEqual(len(script),9)
        words=sum(len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*",text)) for text in script[:8])
        self.assertGreater(words,500);self.assertLess(words,680)
        self.assertTrue(data["synthetic_fixture"])

if __name__=="__main__":unittest.main()
