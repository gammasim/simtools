"""Check obdeect reference defaults against a local sim_telarray source checkout."""

import argparse
import re
import subprocess
from pathlib import Path

from simtools.camera.backends.obdeect.reference_defaults import (
    SIM_DEFAULT_REVISION,
    SIM_TELARRAY_DEFAULTS,
)

_HEADER_RELATIVE_PATH = Path("hess") / "cta_defaults.h"
_CONFIG_NAMES = {
    "adjust_gain": "ADJUST_GAIN",
    "camera_degraded_efficiency": "CAMERA_DEGRADED_EFFICIENCY",
    "min_photoelectrons": "MIN_PHOTOELECTRONS",
    "min_photons": "MIN_PHOTONS",
    "mirror_degraded_reflection": "MIRROR_DEGRADED_REFLECTION",
    "nsb_scaling_factor": "NSB_SCALING_FACTOR",
    "pm_average_gain": "PM_AVERAGE_GAIN",
    "pm_collection_efficiency": "PM_COLLECTION_EFFiciency",
    "pm_gain_index": "PM_GAIN_INDEX",
    "pm_transit_time": "PM_TRANSIT_TIME",
    "pm_voltage_variation": "PM_VOLTAGE_VARIATION",
    "secondary_mirror_degraded_reflection": "MIRROR2_DEGRADED_REFLECTION",
}


def _config_entry(header, config_name):
    """Return the initializer for one named sim_telarray configuration item."""
    match = re.search(rf'\{{\s*"{re.escape(config_name)}"\s*,.*?\}},', header, re.DOTALL)
    if match is None:
        raise ValueError(f"Configuration item {config_name} is missing from cta_defaults.h")
    return match.group(0)


def _default_value(header, config_name, expected):
    """Extract a configuration item's default value using its declared type."""
    entry = _config_entry(header, config_name)
    default_match = re.search(r"NULL\s*,\s*\"([^\"]+)\"", entry)
    if default_match is None:
        raise ValueError(f"Default for {config_name} is not a literal string")
    raw_value = default_match.group(1).strip()
    if isinstance(expected, list):
        return [float(value.strip()) for value in raw_value.split(",")]
    if isinstance(expected, int):
        return int(raw_value)
    return float(raw_value)


def _source_revision(source_path):
    """Return the checked out commit for a local sim_telarray source tree."""
    result = subprocess.run(
        ["git", "-C", str(source_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _compare_defaults(header, revision):
    """Return differences between recorded defaults and one source header."""
    errors = []
    if revision != SIM_DEFAULT_REVISION:
        errors.append(
            f"checkout revision {revision} differs from recorded revision {SIM_DEFAULT_REVISION}"
        )
    for parameter, config_name in _CONFIG_NAMES.items():
        expected = SIM_TELARRAY_DEFAULTS[parameter][0]
        try:
            actual = _default_value(header, config_name, expected)
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
            continue
        if actual != expected:
            errors.append(f"{config_name}: source default {actual!r}, recorded {expected!r}")
    return errors


def check_reference_defaults(source_path):
    """Compare recorded defaults and revision with a local sim_telarray checkout.

    Parameters
    ----------
    source_path : pathlib.Path or str
        Path to the root of a sim_telarray git checkout.

    Raises
    ------
    ValueError
        If the checkout revision, a configuration item, or a default differs.
    """
    source_path = Path(source_path).resolve()
    header_path = source_path / _HEADER_RELATIVE_PATH
    if not header_path.is_file():
        raise ValueError(f"sim_telarray header not found: {header_path}")
    try:
        revision = _source_revision(source_path)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot read sim_telarray git revision at {source_path}") from exc

    header = header_path.read_text(encoding="utf-8")
    errors = _compare_defaults(header, revision)
    if errors:
        details = "\n  ".join(errors)
        raise ValueError(
            f"Reference defaults differ for sim_telarray revision {revision}:\n  {details}"
        )
    return revision


def main():
    """Run the opt-in checker for a local sim_telarray source checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-path",
        required=True,
        type=Path,
        help="root of a local sim_telarray git checkout",
    )
    args = parser.parse_args()
    try:
        revision = check_reference_defaults(args.source_path)
    except ValueError as exc:
        parser.error(str(exc))
    parser.exit(message=f"sim_telarray reference defaults match {revision}\n")


if __name__ == "__main__":
    main()
