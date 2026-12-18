"""Builders of model bundles for the sim_telarray export tests."""

import json
from pathlib import Path


def record(owner, value, path_version="1.0.0"):
    return {
        "owner": owner,
        "parameter_version": path_version,
        "schema_version": "1.0.0",
        "value": value,
    }


PIXEL_RATE_TABLE = "assets/LSTN-design/telescope.camera.nsb.pixel_rate/pixel_rate-1.0.0.ecsv"


def pixel_rate_ecsv(rate=0.2, pixels=1855):
    """Return the ECSV text of a night-sky pixel rate table with a common rate."""
    lines = [
        "# %ECSV 1.0",
        "# ---",
        "# datatype:",
        "# - {name: pixel_id, datatype: int64}",
        "# - {name: pixel_rate, unit: GHz, datatype: float64}",
        "# schema: astropy-2.0",
        "pixel_id pixel_rate",
    ]
    lines.extend(f"{pixel} {rate}" for pixel in range(pixels))
    return "\n".join(lines) + "\n"


def write_bundle(directory: Path, instrument, parameters, assets=None):
    """Write a resolved bundle with ``model.json`` and optional ECSV assets."""
    directory.mkdir(parents=True, exist_ok=True)
    assets = dict(assets or {})
    if "telescope.camera.nsb.pixel_rate" in parameters:
        assets.setdefault(PIXEL_RATE_TABLE, pixel_rate_ecsv())
    model = {
        "format": "simulation-model.resolved",
        "format_version": "1.0.0",
        "model_version": "8.0.0",
        "instrument": instrument,
        "design": None,
        "parameters": parameters,
        "absent": [],
    }
    (directory / "model.json").write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")
    for relative, text in assets.items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def telescope_parameters():
    owner = "LSTN-design"
    return {
        "telescope.camera.body": record(
            owner,
            {
                "shape": {"type": "circle"},
                "diameter": {"value": 3.48, "unit": "m"},
                "depth": {"value": 0.0, "unit": "m"},
            },
        ),
        "telescope.camera.signal_chain.sampling_rate": record(
            owner, {"value": 1.024, "unit": "GHz"}
        ),
        "telescope.camera.number_of_pixels": record(owner, {"value": 1855}),
        "telescope.camera.trigger.logic": record(
            owner,
            {
                "type": "analog_sum",
                "clipping": {"value": 9999.0, "unit": "mV"},
                "delay_compensation": {"value": 0.0, "unit": "ns"},
                "minimum_signal_sum": {"value": 7.8, "unit": "mV ns"},
                "minimum_time": {"value": 0.5, "unit": "ns"},
                "shaping_offset": {"value": 0.0, "unit": "ns"},
                "threshold": {"value": 200.0, "unit": "mV"},
            },
        ),
        "telescope.optics.design": record(owner, {"selected": "single_mirror"}),
        "telescope.camera.signal_chain.gain_channels": record(owner, ["high_gain", "low_gain"]),
        "telescope.camera.signal_chain.saturation": record(
            owner,
            {
                "channels": {
                    "high_gain": {"unit": "count", "value": 4249},
                    "low_gain": {"unit": "count", "value": 4249},
                }
            },
        ),
        "telescope.camera.window.model": record(owner, {"selected": "filter"}),
        "telescope.camera.photodetector.flat_fielding": record(owner, {"enabled": True}),
        "telescope.camera.nsb.pixel_rate": record(owner, {"table": PIXEL_RATE_TABLE}),
        "telescope.optics.shadowing.model": record(owner, {"selected": "parameterized"}),
        "telescope.optics.shadowing.parameterized_transmission": record(
            owner, {"function": "constant", "on_axis": {"value": 0.969}}
        ),
        "telescope.position": record(
            owner,
            {
                "authoritative": "utm",
                "ground": {
                    "frame": "ground",
                    "x": {"unit": "m", "value": -70.91},
                    "y": {"unit": "m", "value": -52.35},
                    "z": {"unit": "m", "value": 45.0},
                },
            },
        ),
    }


def site_parameters():
    owner = "OBS-North"
    return {
        "array.location": record(
            owner,
            {
                "coordinate_system": {"value": "EPSG:32628"},
                "observation_level": {"unit": "m", "value": 2156.0},
                "reference_point": {"altitude": {"unit": "m", "value": 2177.0}},
            },
        ),
        "environment.nsb.airmass_scaling": record(
            owner,
            {
                "airglow_fraction": {"value": 0.84},
                "extinction_coefficient": {"value": 0.29},
                "airmass_model": "garstang_1989",
            },
        ),
    }


def global_parameters():
    return {
        "physics.first_interaction_height": record("global", {"unit": "m", "value": 0.0}),
    }
