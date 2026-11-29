"""Resume the sealed capacity study with storage-only Windows lock retries."""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transnet.atomic_storage import atomic_json, dump
import run_unified_capacity as runner


def install_storage_adapter():
    runner.atomic_json = atomic_json
    runner.dump = dump


def main():
    output = ROOT / "outputs/unified_capacity_v1"
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1]).resolve()
    if not (output / "protocol.json").exists():
        raise SystemExit("This storage adapter requires an existing sealed capacity run")
    files = [Path(__file__), ROOT / "src/transnet/atomic_storage.py"]
    record = dict(scope="Atomic checkpoint/JSON replacement retries only; algorithm and original protocol unchanged",
        code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    manifest = output / "storage_runtime_adapter.json"
    if manifest.exists() and json.loads(manifest.read_text()) != record:
        raise SystemExit("Storage runtime adapter changed; refuse an untracked resume")
    if not manifest.exists():
        atomic_json(manifest, record)
    install_storage_adapter()
    runner.main()


if __name__ == "__main__":
    main()
