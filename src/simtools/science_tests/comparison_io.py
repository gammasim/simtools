"""Shared comparison output and tolerance parsing."""

import json
import math
from pathlib import Path


def parse_tolerances(values):
    """Parse ``METRIC=VALUE`` advisory relative tolerances.

    Parameters
    ----------
    values : iterable of str or list of str
        Tolerance strings, possibly nested by repeated command-line options.

    Returns
    -------
    dict
        Non-negative relative tolerances by metric name.
    """
    tolerances = {}
    for item in _flatten(values):
        name, separator, raw_value = item.partition("=")
        value = float(raw_value) if separator else math.nan
        if not name or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid tolerance {item!r}; expected METRIC=VALUE with VALUE >= 0.")
        tolerances[name] = value
    return tolerances


def write_json(path, value):
    """Write a JSON document, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _flatten(values):
    for value in values or []:
        if isinstance(value, list | tuple):
            yield from _flatten(value)
        else:
            yield value
