"""Storage retries preserve complete bytes and never delete a valid checkpoint."""
import json
from pathlib import Path
import pickle
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transnet.atomic_storage import replace_with_retry, dump, atomic_json


class AtomicStorageTest(unittest.TestCase):
    def test_transient_lock_retries_atomic_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            target, temporary = Path(folder)/"state", Path(folder)/"state.tmp"
            target.write_bytes(b"old")
            temporary.write_bytes(b"complete new state")
            original = Path.replace
            calls = []
            def locked_once(source, destination):
                calls.append(1)
                if len(calls) == 1:
                    raise PermissionError("simulated temporary file lock")
                return original(source, destination)
            with patch.object(Path, "replace", locked_once), patch("transnet.atomic_storage.time.sleep"):
                replace_with_retry(temporary, target)
            self.assertEqual(len(calls), 2)
            self.assertEqual(target.read_bytes(), b"complete new state")

    def test_permanent_lock_preserves_both_files(self):
        with tempfile.TemporaryDirectory() as folder:
            target, temporary = Path(folder)/"state", Path(folder)/"state.tmp"
            target.write_bytes(b"old")
            temporary.write_bytes(b"new")
            with patch.object(Path, "replace", side_effect=PermissionError("locked")) as mocked, patch("transnet.atomic_storage.time.sleep"):
                with self.assertRaises(PermissionError):
                    replace_with_retry(temporary, target, attempts=3)
            self.assertEqual(mocked.call_count, 3)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(temporary.read_bytes(), b"new")

    def test_other_errors_propagate(self):
        with patch.object(Path, "replace", side_effect=OSError("disk error")) as mocked:
            with self.assertRaises(OSError):
                replace_with_retry(Path("unused.tmp"), Path("unused"))
        self.assertEqual(mocked.call_count, 1)

    def test_pickle_bytes_match_original_checkpoint_format(self):
        value = dict(batch=29, rng=random.Random(42), weights=np.arange(12).reshape(3,4), history=[dict(batch=28)])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"resume.pkl"
            dump(path, value)
            self.assertEqual(path.read_bytes(), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
            loaded=pickle.loads(path.read_bytes())
            self.assertEqual(loaded["rng"].getstate(), value["rng"].getstate())
            np.testing.assert_array_equal(loaded["weights"], value["weights"])

    def test_json_bytes_match_original_checkpoint_format(self):
        value=dict(batch=29, history=[dict(batch=28)])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"state.json"
            reference=Path(folder)/"reference.json"
            reference.write_text(json.dumps(value, indent=2),encoding="utf-8")
            atomic_json(path, value)
            self.assertEqual(path.read_bytes(), reference.read_bytes())


if __name__ == "__main__":
    unittest.main()
