"""Run freight source training with exact optimizer/replay/RNG continuation."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))
from transnet import robust_learning
from transnet.freight_training import train
import run_freight_transfer as runner

if __name__=="__main__":
    # The parent runner seals the topology protocol. This additional manifest
    # records the exact continuation implementation separately.
    output=ROOT/"outputs/freight_transfer_v1"
    if "--output" in sys.argv:
        output=Path(sys.argv[sys.argv.index("--output")+1]).resolve()
    if not (output/"FROZEN_COMPLETE.json").exists():
        raise SystemExit("Finish the declared incoming frozen stage first")
    files=[Path(__file__),ROOT/"src/transnet/freight_training.py"]
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    path=output/"training_runtime_protocol.json"
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise SystemExit("Training runtime code changed; use a new output")
    if not path.exists(): runner.atomic_json(path,manifest)
    robust_learning.train=train
    runner.main()
