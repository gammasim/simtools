#!/usr/bin/python3
"""Helper functions related to model parameters."""

import json
import math
from pathlib import Path

import astropy.units as u

from simtools.io import ascii_handler
from simtools.model.calibration_model import CalibrationModel
from simtools.model.model_parameter import InvalidModelParameterError, split_record_path
from simtools.model.site_model import SiteModel
from simtools.model.telescope_model import TelescopeModel
from simtools.model_repository.reader import resolve_model_reader
from simtools.runtime.context import RunContext


def export_model_files(model, destination=None, update_if_necessary=False):
    """Export the sim_telarray table files of a model into its model directory.

    Parameters
    ----------
    model : ModelParameter
        Model whose table files are exported.
    destination : pathlib.Path, optional
        Target directory. Defaults to the model configuration directory.
    update_if_necessary : bool
        Skip the export if the model files were already exported and not changed since.
    """
    if update_if_necessary and model.model_files_exported:
        return
    _, tables = model.sim_telarray_parameters()
    directory = Path(destination or model.config_file_directory)
    directory.mkdir(parents=True, exist_ok=True)
    for file_name, table_text in tables.items():
        (directory / file_name).write_text(table_text, encoding="utf-8")
    model.model_files_exported = True


def initialize_simulation_models(
    label,
    model_version,
    site,
    telescope_name,
    calibration_device_name=None,
    calibration_device_type=None,
    model_reader=None,
    model_directory=None,
    context=None,
):
    """
    Initialize simulation models for a single telescope, site, and calibration device model.

    Parameters
    ----------
    label: str
        Label for the simulation.
    model_version: str
        Version of the simulation model
    site: str
        Name of the site.
    telescope_name: str
        Name of the telescope.
    calibration_device_name: str, optional
        Name of the calibration device.
    calibration_device_type: str, optional
        Type of the calibration device.
    model_directory: pathlib.Path or str, optional
        Directory for generated model assets and sim_telarray configuration files.

    Returns
    -------
    Tuple
        Tuple containing the telescope site, (optional) calibration device model.
    """
    context = context or RunContext.from_environment()
    overwrite_model_parameter_dict = read_overwrite_model_parameter_dict(context=context)
    common = {
        "site": site,
        "model_version": model_version,
        "label": label,
        "overwrite_model_parameter_dict": overwrite_model_parameter_dict,
        "model_reader": resolve_model_reader(model_reader, context),
        "context": context,
    }
    if model_directory is not None:
        common["model_directory"] = model_directory

    tel_model = TelescopeModel(telescope_name=telescope_name, **common)
    site_model = SiteModel(**common)

    calibration_device_name = calibration_device_name or tel_model.get_calibration_device_name(
        calibration_device_type
    )
    if calibration_device_name is not None:
        calibration_model = CalibrationModel(
            calibration_device_model_name=calibration_device_name, **common
        )
    else:
        calibration_model = None
    for model in tel_model, site_model:
        export_model_files(model)
    return tel_model, site_model, calibration_model


def read_overwrite_model_parameter_dict(overwrite_model_parameters=None, context=None):
    """
    Read and check the overwrite model parameters dictionary.

    The dictionary has the form ``{element: {path: value}}``, where element is a model
    element, its design, its site (``OBS-<site>``) or ``global``, and path is a canonical
    model parameter path. An element without values (``null``) has no overrides. Elements
    and values are checked where the overrides are applied (see ``ModelParameter``).

    Parameters
    ----------
    overwrite_model_parameters: dict or str, optional
        Either a dictionary with model parameters to overwrite, or a JSON string or file path.

    Returns
    -------
    dict
        Dictionary with model parameters to overwrite (empty if none are given).

    Raises
    ------
    ValueError
        If the overrides do not have the form ``{element: {path: value}}``.
    """
    if overwrite_model_parameters is None:
        context = context or RunContext.from_environment()
        overwrite_model_parameters = context.args.get("overwrite_model_parameters")
    if not overwrite_model_parameters:
        return {}

    if isinstance(overwrite_model_parameters, str):
        overwrite_model_parameters = _read_overwrite_string(overwrite_model_parameters)
    if not isinstance(overwrite_model_parameters, dict):
        raise ValueError(
            "Overwrite model parameters must be a mapping of the form {element: {path: value}}, "
            f"got {type(overwrite_model_parameters).__name__}."
        )
    _validate_overwrite_form(overwrite_model_parameters)
    return overwrite_model_parameters


def _read_overwrite_string(overwrite_str):
    """Read overwrite parameters from a JSON string or a file path."""
    try:
        parsed_data = json.loads(overwrite_str)
    except json.JSONDecodeError:
        parsed_data = ascii_handler.collect_data_from_file(file_name=overwrite_str)
    if not isinstance(parsed_data, dict):
        raise ValueError(
            f"Overwrite model parameters must be a mapping, not {type(parsed_data).__name__}."
        )
    return parsed_data


def _validate_overwrite_form(overwrite):
    """Raise ValueError unless every entry is an element with a mapping of model paths."""
    for element, values in overwrite.items():
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError(
                f"Overwrite entry {element!r} must map model parameter paths to values, not "
                f"{type(values).__name__}. Expected {{element: {{path: value}}}}."
            )
        for path in values:
            try:
                split_record_path(path)
            except InvalidModelParameterError as exc:
                raise ValueError(f"Overwrite entry {element!r}: {exc}") from exc


def compute_telescope_transmission(transmission: dict, off_axis: float) -> float:
    """
    Compute telescope transmission (0 < T < 1) for a given off-axis angle.

    Parameters
    ----------
    transmission: dict
        Value of the ``telescope.optics.shadowing.parameterized_transmission`` model
        parameter: ``function`` ("constant" or "angular"), ``on_axis`` and, for the angular
        function, ``amplitude``, ``angular_scale`` (quantity), and ``exponent``.
    off_axis: float
        Off-axis angle in deg.

    Returns
    -------
    float
        Telescope transmission.
    """
    on_axis = transmission["on_axis"]["value"]
    if transmission["function"] == "constant":
        return on_axis

    deg_to_rad = math.pi / 180.0
    angular_scale = u.Quantity(
        transmission["angular_scale"]["value"], transmission["angular_scale"]["unit"]
    ).to_value(u.deg)
    t = math.sin(off_axis * deg_to_rad) / (angular_scale * deg_to_rad)
    amplitude = transmission["amplitude"]["value"]
    exponent = transmission["exponent"]["value"]
    return on_axis / (1.0 + amplitude * t**exponent)


def get_array_elements_for_layout(
    layout_name, site=None, model_version=None, model_reader=None, context=None
):
    """
    Get array elements for a given array layout.

    Parameters
    ----------
    layout_name: str
        Name of the array layout.
    site: str, optional
        Site name (use central configuration if not provided).
    model_version: str, optional
        Model version (use central configuration if not provided).

    Returns
    -------
    list
        List of array elements for the given array layout.
    """
    if not layout_name or (isinstance(layout_name, list) and len(layout_name) > 1):
        raise ValueError("Single array layout name must be provided.")
    layout_name = layout_name[0] if isinstance(layout_name, list) else layout_name
    context = context or RunContext.from_environment()
    site_model = SiteModel(
        site=site or context.args.get("site"),
        model_version=model_version or context.args.get("model_version"),
        label="label",
        overwrite_model_parameter_dict=read_overwrite_model_parameter_dict(context=context),
        model_reader=resolve_model_reader(model_reader, context),
        context=context,
    )
    return site_model.get_array_elements_for_layout(layout_name)
