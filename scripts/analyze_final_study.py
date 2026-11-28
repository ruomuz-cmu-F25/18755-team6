"""Audit completed full studies and regenerate paired evidence without training."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from transnet.study_evidence import build_evidence

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("outputs/final_study_v2"))
    args=parser.parse_args()
    if (args.run/"cascade").is_dir():
        from run_cascade_study import audit_cascade
        audit_cascade(args.run/"cascade")
    print(build_evidence(args.run))
