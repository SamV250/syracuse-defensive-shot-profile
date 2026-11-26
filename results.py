"""Single source of truth for every reported number: outputs/results.json.

Each pipeline stage calls `results.update(section, dict)`; README and tests read from here so the
documentation can never drift from the regenerated outputs.
"""
import json
from pathlib import Path

import numpy as np

PATH = Path("outputs/results.json")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def load():
    return json.loads(PATH.read_text()) if PATH.exists() else {}


def update(section, values):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    data = load()
    data[section] = _clean(values)
    PATH.write_text(json.dumps(data, indent=2, sort_keys=True))
