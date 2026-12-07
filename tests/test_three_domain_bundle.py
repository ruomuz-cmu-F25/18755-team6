"""Exercise the complete report builder on isolated synthetic fixture tables."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tests"))
from test_extension_delivery import fixture

class ResultBundleTest(unittest.TestCase):
    def test_complete_builder_exports_tables_and_six_figures(self):
        spec=importlib.util.spec_from_file_location("bundle_fixture",ROOT/"scripts/summarize_three_domain.py")
        bundle=importlib.util.module_from_spec(spec);spec.loader.exec_module(bundle)
        full=fixture(False);cap=fixture(True)
        original=full[full.network.isin(["airline","rail"]) & full.source.isin(["airline","rail","baseline"])].copy()
        extension=full[(full.network=="freight") | (full.source=="freight") | ((full["mode"]=="baseline") & full.network.isin(["airline","rail"]))].copy()
        self.assertEqual(len(extension),5460)
        structures=full[["network","scope","attack","fraction","repeat"]].drop_duplicates().copy()
        structures["largest_weak_component_fraction"]=.8
        structures["reachable_od_fraction"]=.5
        structures["fixed_od_reciprocal_hop_efficiency"]=.25
        structures["mean_shortest_hops_when_reachable"]=2.
        def summary(frame,keys,metric):
            result=frame.groupby(keys,as_index=False)[metric].mean();result["seed_std"]=0.;return result
        with tempfile.TemporaryDirectory(prefix="three_domain_bundle_fixture_") as directory:
            root=Path(directory);bundle.ROOT=root
            bundle.enrich_structure=lambda root,frame,folder:frame
            old=root/"outputs/final_study_v2/transfer";new=root/"outputs/freight_transfer_v1";capacity=root/"outputs/unified_capacity_v1"
            for folder in [old,new,capacity]:folder.mkdir(parents=True);(folder/"protocol.json").write_text("{}")
            for name in ["FROZEN_COMPLETE.json","FREIGHT_TRAIN_COMPLETE.json","REVERSE_COMPLETE.json"]:(new/name).write_text("{}")
            (capacity/"TEST_COMPLETE.json").write_text("{}")
            cascade=root/"outputs/final_study_v2/cascade";cascade.mkdir(parents=True)
            config=dict(scopes=["node","edge","compound"],attacks=["random","targeted"],fractions=[0.,.1,.2,.3],tolerances=[.2,.5,1.],
                random_repeats=3,policies=["static","shortest","capacity_only","multi_factor"])
            (cascade/"protocol.json").write_text(json.dumps({"config":config}));(cascade/"COMPLETED.json").write_text("{}")
            cascade_rows=[]
            from itertools import product
            for scope,kind,fraction,tolerance in product(config["scopes"],config["attacks"],config["fractions"],config["tolerances"]):
                n=3 if kind=="random" and fraction>0 else 1
                for repeat,policy in product(range(n),config["policies"]):
                    cascade_rows.append(dict(scope=scope,attack=kind,fraction=fraction,tolerance=tolerance,repeat=repeat,policy=policy,
                        served_flow_fraction=.5,inaccessible_endpoint_fraction=.2,unadmitted_flow_fraction=.3))
            pd.DataFrame(cascade_rows).to_csv(cascade/"results.csv",index=False)
            pd.DataFrame(cascade_rows).to_csv(cascade/"summary.csv",index=False)
            bundle.plt.imsave(cascade/"cascade_robustness.png",[[0.,1.],[1.,0.]],cmap="gray")
            original.drop(columns="source").to_csv(old/"policy_results.csv",index=False)
            extension.to_csv(new/"policy_results.csv",index=False);cap.to_csv(capacity/"policy_results.csv",index=False)
            summary(original,["network","fraction","method","mode"],"service_rate").to_csv(old/"summary.csv",index=False)
            summary(extension,["source","network","fraction","method","mode"],"service_rate").to_csv(new/"summary.csv",index=False)
            summary(cap,["source","network","fraction","pressure","method","mode"],"served_fraction").to_csv(capacity/"summary.csv",index=False)
            structures[structures.network!="freight"].to_csv(old/"structural_results.csv",index=False)
            structures.to_csv(new/"structural_results.csv",index=False)
            (root/"scripts").mkdir();(root/"src/transnet").mkdir(parents=True)
            shutil.copyfile(ROOT/"scripts/summarize_three_domain.py",root/"scripts/summarize_three_domain.py")
            shutil.copyfile(ROOT/"src/transnet/extension_delivery.py",root/"src/transnet/extension_delivery.py")
            bundle.__file__=str(root/"scripts/summarize_three_domain.py")
            with contextlib.redirect_stdout(io.StringIO()):bundle.main()
            output=root/"deliverables/three_domain_results"
            acceptance=json.loads((output/"acceptance.json").read_text())
            self.assertEqual(acceptance["topology"]["policy_units"],9204)
            self.assertEqual(acceptance["capacity"]["policy_units"],18720)
            self.assertEqual(acceptance["cascade"]["policy_units"],504)
            figures=list(output.glob("*.png"));self.assertEqual(len(figures),6)
            for path in figures:self.assertEqual(path.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(pd.read_csv(output/"structural_resilience.csv")),156)
            self.assertTrue((output/"capacity_greedy_comparison.csv").exists())
            self.assertTrue((output/"capacity_binding_controls.csv").exists())

if __name__=="__main__":unittest.main()
