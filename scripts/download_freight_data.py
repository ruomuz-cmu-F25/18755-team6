"""Restore the pinned GLSN source files and verify their published-run hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def matches(path, record):
    """True if path exists with exactly the manifest's byte size and SHA-256."""
    return (path.is_file() and path.stat().st_size == record["bytes"]
            and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"])


def main():
    """Download (or with --check-only, only verify) each pinned GLSN 2018 workbook.

    Files are written atomically (temporary name, then rename) and only after the
    downloaded bytes match the pinned size and hash.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="Verify existing files without downloading or changing them")
    args = parser.parse_args()
    folder = ROOT / "data/raw/freight_glsn_2018"
    manifest = json.loads((folder / "download_manifest.json").read_text(encoding="utf-8"))
    for record in manifest["files"]:
        name = record["local_name"]
        if Path(name).name != name:
            raise ValueError("Expected a source filename without directories")
        path = folder / name
        if matches(path, record):
            print("VERIFIED", name)
            continue
        if args.check_only:
            raise SystemExit("Missing or changed source file: " + name)
        request = urllib.request.Request(record["url"], headers={"User-Agent": "TransNet-data-reproduction"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(record["bytes"] + 1)
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise RuntimeError("Downloaded source does not match the pinned manifest: " + name)
        temporary = path.with_name(path.name + ".download")
        temporary.write_bytes(data)
        temporary.replace(path)
        print("DOWNLOADED AND VERIFIED", name)
    print("Pinned GLSN 2018 files verified. Run dependencies include openpyxl.")


if __name__ == "__main__":
    main()
