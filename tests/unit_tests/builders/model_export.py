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


def write_bundle(directory: Path, instrument, parameters, assets=None):
    """Write a resolved bundle with ``model.json`` and optional ECSV assets."""
    directory.mkdir(parents=True, exist_ok=True)
    model = {
        "format": "ctao.simulation-model.resolved",
        "format_version": "1.0.0",
        "model_version": "8.0.0",
        "instrument": instrument,
        "parameters": parameters,
        "absent": [],
    }
    (directory / "model.json").write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")
    for relative, text in (assets or {}).items():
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
        "telescope.camera.digitiser.sampling_rate": record(owner, {"value": 1.024, "unit": "GHz"}),
        "telescope.camera.pixels.count": record(owner, {"value": 1855}),
        "telescope.camera.trigger.algorithm": record(owner, {"selected": "analog_sum"}),
        "telescope.optics.type": record(owner, {"selected": "single_mirror"}),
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
        "telescope.camera.readout.sum_saturation": record(
            owner, {"channels": {"high_gain": {"value": None}, "low_gain": {"value": None}}}
        ),
        "telescope.camera.entrance.window.type": record(owner, {"selected": "filter"}),
        "telescope.camera.photodetector.equalisation": record(owner, {"flatfielding": True}),
        "telescope.camera.night_sky.pixel_rate": record(
            owner, {"value": 0.2, "unit": "GHz", "applies_to": "all_pixels"}
        ),
        "telescope.optics.obscuration.type": record(owner, {"selected": "parametrised"}),
        "telescope.optics.obscuration.parametrised.transmission": record(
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
                "frame": "site",
                "coordinate_system": {"value": "EPSG:32628"},
                "observation_level": {"unit": "m", "value": 2156.0},
                "reference_point": {"frame": "site", "altitude": {"unit": "m", "value": 2177.0}},
            },
        ),
        "conditions.night_sky.airmass_scaling": record(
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
        "software.sim_telarray.input_buffer_limit": record(
            "global", {"unit": "byte", "value": 1000000000}
        ),
        "physics.first_interaction_height": record("global", {"unit": "m", "value": 0.0}),
    }
