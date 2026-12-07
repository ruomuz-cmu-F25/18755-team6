"""Retry transient Windows file locks without weakening atomic replacement."""
import json
from pathlib import Path
import pickle
import time


def replace_with_retry(temporary, target, attempts=20):
    temporary, target = Path(temporary), Path(target)
    for attempt in range(attempts):
        try:
            return temporary.replace(target)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(.05 * 2 ** attempt, .5))


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    replace_with_retry(temporary, path)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    replace_with_retry(temporary, path)
