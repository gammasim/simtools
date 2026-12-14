"""Model-parameter changes of ray-tracing modes, the same for every backend.

Each mode is a set of model-parameter values, keyed by model path and shaped as the
parameter descriptor requires, that replace those of the telescope model. Backends
receive the changed values as parameter records; the sim_telarray backend derives its
configuration options from the sim_telarray parameters of the changed model.
"""

import hashlib
import io
import json
import uuid
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from simtools.model import sim_telarray_registry
from simtools.model.export_common import facets_table
from simtools.model.model_parameter import ModelParameter
from simtools.simulation.configuration import get_model_writer

FACET_ORIENTATION = "telescope.optics.primary.segmented.facet_orientation"
FOCAL_LENGTH_VARIATION = "telescope.optics.primary.segmented.focal_length_variation"
ALIGNMENT_DISTANCE = "telescope.optics.primary.segmented.alignment_distance"
SURFACE_SCATTERING = "telescope.optics.primary.surface_scattering"
FACET_FOCAL_LENGTH = "telescope.optics.primary.segmented.facet_focal_length"
FACETS = "telescope.optics.primary.segmented.facets"
DISH = "telescope.optics.primary.segmented.dish"
FOCAL_SURFACE = "telescope.optics.focal_surface"
CAMERA_BODY = "telescope.camera.body"
OBSCURATION_TYPE = "telescope.optics.obscuration.type"
FACET_AXES = ("horizontal", "vertical")


def _quantity(value, unit):
    """Return a ``{value, unit}`` record value."""
    return {"value": float(value), "unit": unit}


def facet_orientation_axis(sigma, reference_zenith_angle, cosine_scale, sine_scale):
    """
    Return one axis (horizontal or vertical) of the facet orientation, angles in deg.

    Parameters
    ----------
    sigma, reference_zenith_angle, cosine_scale, sine_scale: float
        Values of the axis [deg].

    Returns
    -------
    dict
        Axis record value.
    """
    return {
        "sigma": _quantity(sigma, "deg"),
        "reference_zenith_angle": _quantity(reference_zenith_angle, "deg"),
        "cosine_scale": _quantity(cosine_scale, "deg"),
        "sine_scale": _quantity(sine_scale, "deg"),
    }


def surface_scattering_record(values):
    """
    Return the surface-scattering record of the primary mirror.

    Parameters
    ----------
    values: list
        [sigma_1 (deg), fraction_2, sigma_2 (deg)] of the two-component Gaussian.

    Returns
    -------
    dict
        Record value of ``telescope.optics.primary.surface_scattering``.
    """
    sigma_1, fraction_2, sigma_2 = values
    return {
        "type": "two_component_gaussian",
        "sigma_1": _quantity(sigma_1, "deg"),
        "fraction_2": {"value": float(fraction_2)},
        "sigma_2": _quantity(sigma_2, "deg"),
    }


def surface_scattering_values(node):
    """Return [sigma_1 (deg), fraction_2, sigma_2 (deg)] of a surface-scattering record."""
    return [node["sigma_1"]["value"], node["fraction_2"]["value"], node["sigma_2"]["value"]]


def facet_orientation_record(horizontal, vertical, frame="primary_mirror_frame"):
    """
    Return the facet-orientation record with the given horizontal and vertical axes.

    Parameters
    ----------
    horizontal, vertical: list
        [sigma, reference_zenith_angle, cosine_scale, sine_scale] of each axis [deg].
    frame: str
        Frame of the facet orientation.

    Returns
    -------
    dict
        Record value of ``telescope.optics.primary.segmented.facet_orientation``.
    """
    return {
        "frame": frame,
        "horizontal": facet_orientation_axis(*horizontal),
        "vertical": facet_orientation_axis(*vertical),
    }


def override_facet_orientation(model, horizontal, vertical):
    """Override the facet orientation of a model in memory (both axes, deg)."""
    model.override(FACET_ORIENTATION, facet_orientation_record(horizontal, vertical))


def facet_orientation_values(node, axis):
    """Return [sigma, reference_zenith_angle, cosine_scale, sine_scale] of one axis [deg]."""
    axis_node = node[axis]
    return [
        axis_node["sigma"]["value"],
        axis_node["reference_zenith_angle"]["value"],
        axis_node["cosine_scale"]["value"],
        axis_node["sine_scale"]["value"],
    ]


# No random mirror errors (focal lengths, reflection angles, alignment).
PERFECT_MIRROR = {
    FOCAL_LENGTH_VARIATION: {
        "gaussian_sigma": _quantity(0.0, "cm"),
        "top_hat_width": _quantity(0.0, "cm"),
    },
    SURFACE_SCATTERING: surface_scattering_record([0.0, 0.0, 0.0]),
    ALIGNMENT_DISTANCE: _quantity(0.0, "cm"),
    FACET_ORIENTATION: facet_orientation_record([0.0, 28.0, 0.0, 0.0], [0.0, 28.0, 0.0, 0.0]),
}


def single_mirror(model, mirror_list, mirror_focal_length, camera_distance):
    """
    Return the changes of the single-mirror mode.

    The mirror is placed alone at the dish centre and imaged from twice its focal
    length; the camera is at that distance. Records are taken from the model where
    the change alters only some of their fields.

    Parameters
    ----------
    model: ModelParameter
        Telescope model the changes apply to.
    mirror_list: str or Path
        Facet table with the single mirror.
    mirror_focal_length: float
        Mirror focal length [cm].
    camera_distance: float
        Distance of camera and light source from the mirror [cm].

    Returns
    -------
    dict
        Model-parameter records by model path.
    """
    focal_surface = dict(model.value(FOCAL_SURFACE))
    focal_surface["focal_length"] = _quantity(camera_distance * u.cm.to(u.m), "m")
    focal_surface["focus_offset"] = {
        "axial_offset": _quantity(0.0, "m"),
        "cosine_scale": _quantity(0.0, "m"),
        "reference_zenith_angle": _quantity(0.0, "deg"),
        "sine_scale": _quantity(0.0, "m"),
    }
    dish = dict(model.value(DISH))
    dish["shape"] = "spherical"
    dish["shape_length"] = _quantity(mirror_focal_length, "cm")
    facet_orientation = dict(model.value(FACET_ORIENTATION))
    facet_orientation["vertical"] = facet_orientation_axis(0.0, 28.0, 0.0, 0.0)
    return {
        FACETS: {"table": str(mirror_list)},
        FACET_FOCAL_LENGTH: _quantity(mirror_focal_length, "cm"),
        ALIGNMENT_DISTANCE: _quantity(0.0, "cm"),
        FACET_ORIENTATION: facet_orientation,
        FOCAL_SURFACE: focal_surface,
        DISH: dish,
        CAMERA_BODY: {**model.value(CAMERA_BODY), "diameter": _quantity(0.0, "m")},
        OBSCURATION_TYPE: {"selected": "parametrised"},
    }


def write_single_mirror_facets(model, mirror_number, zero_focal_length):
    """
    Write the facet table of one mirror of the model as ECSV file.

    The mirror is selected by its panel id (the first facet if no facet has the id) and
    placed at the dish centre.

    Parameters
    ----------
    model: ModelParameter
        Telescope model.
    mirror_number: int
        Mirror panel id.
    zero_focal_length: bool
        Write zero focal length for the mirror.

    Returns
    -------
    pathlib.Path
        Path of the ECSV file in the configuration directory of the model.
    """
    facets = model.table(FACETS)
    mask = np.asarray(facets["mirror_panel_id"] == mirror_number)
    if not mask.any():
        mask[0] = True
    single = facets[mask]
    for column in ("mirror_x", "mirror_y", "mirror_z"):
        single[column] = 0.0
    if zero_focal_length:
        single["focal_length"] = 0.0
    # the facet table of the changed model: descriptor columns (sim_telarray shape codes)
    path = Path(model.config_file_directory) / f"single_mirror_{mirror_number}_facets.ecsv"
    _write_atomic(path, _ecsv_text(_facets_with_descriptor_columns(single)))
    return path


def _facets_with_descriptor_columns(table):
    """Return the facet table with the columns and datatypes of the facets descriptor."""
    converted = _read_ecsv_text(facets_table(_ecsv_text(table)))
    converted["shape_type"] = converted["shape_type"].astype("float64")
    return converted


def _read_ecsv_text(text):
    """Return an astropy table read from ECSV text."""
    return Table.read(text.splitlines(), format="ascii.ecsv")


def _ecsv_text(table):
    """Return the ECSV text of a table."""
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue()


def _write_atomic(path, text):
    """Write a file in one step, so that concurrent readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _option_text(entry):
    """Return the sim_telarray option text of a parameter entry (not a file)."""
    value = entry["value"]
    if value is None:
        return "none"  # sim_telarray spelling of an unset option, as in the configuration files
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, list | tuple):
        return ",".join(str(v) for v in value)
    return str(value)


def sim_telarray_options(model, changes):
    """
    Return the changes as sim_telarray configuration options (name=value).

    The changes are applied to a copy of the model. Options are the sim_telarray
    parameters whose entries differ from those of the unchanged model. Changed table
    parameters are written in sim_telarray table format to a directory, named after the
    changes, in the configuration directory of the model.

    Parameters
    ----------
    model: ModelParameter
        Telescope model the changes apply to.
    changes: dict
        Model-parameter records by model path.

    Returns
    -------
    dict
        Option values as sim_telarray reads them.
    """
    if not changes:
        return {}
    base_parameters, base_tables = model.sim_telarray_parameters()
    changed = ModelParameter(
        model_version=model.model_version,
        site=model.site,
        array_element_name=model.name,
        overwrite_model_parameter_dict={model.name: changes},
        model_reader=model.model_reader,
        context=model.context,
    )
    parameters, tables = changed.sim_telarray_parameters()
    digest = hashlib.sha256(json.dumps(changes, sort_keys=True, default=str).encode()).hexdigest()
    directory = Path(model.config_file_directory) / f"changes-{digest[:16]}"
    writer = get_model_writer(changed)
    options = {}
    for name, entry in parameters.items():
        option = sim_telarray_registry.config_name(name) or name
        base_value = base_parameters.get(name, {}).get("value")
        if entry.get("file") and entry["value"] is not None:
            file_name = entry["value"]
            if base_value == file_name and base_tables.get(file_name) == tables.get(file_name):
                continue
            _write_atomic(directory / file_name, tables[file_name])
            options[option] = str(writer.export_table_parameter(name, entry, directory))
        elif base_value != entry["value"]:
            options[option] = _option_text(entry)
    return options
