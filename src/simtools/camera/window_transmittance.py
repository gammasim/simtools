"""Camera-window transmittance derived from the measured camera filter."""

import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

import simtools.data_model.model_data_writer as writer
from simtools.constants import MODEL_PARAMETER_SCHEMA_URL
from simtools.data_model import schema
from simtools.data_model.metadata_collector import MetadataCollector

_logger = logging.getLogger(__name__)

OUTPUT_PARAMETER = "camera_window_transmittance"
THICKNESS_ASSUMPTION = (
    "The thickness of the window samples measured for camera_filter is not documented; "
    "it is assumed to equal the window thickness of camera_window_parameters."
)


def surface_reflectance(refractive_index):
    """
    Return the Fresnel reflectance of one surface at normal incidence.

    Parameters
    ----------
    refractive_index: float or numpy.ndarray
        Refractive index of the window material (the outside is air).

    Returns
    -------
    float or numpy.ndarray
        Reflected fraction ((n - 1) / (n + 1))**2.
    """
    n = np.asarray(refractive_index, dtype=float)
    return ((n - 1.0) / (n + 1.0)) ** 2


def _response_arrays(table, column, *, name, lower=None, upper=None):
    """Return wavelengths in nm and one validated response column of a table."""
    if "wavelength" not in table.colnames or column not in table.colnames:
        raise ValueError(f"{name} requires the columns wavelength and {column}")
    wavelength = u.Quantity(table["wavelength"])
    if wavelength.unit == u.dimensionless_unscaled:
        raise ValueError(f"{name}: the wavelength column needs a unit")
    wavelength_nm = wavelength.to_value(u.nm)
    values = np.asarray(table[column], dtype=float)
    if len(wavelength_nm) < 1:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(wavelength_nm)) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite values")
    if np.any(np.diff(wavelength_nm) <= 0.0):
        raise ValueError(f"{name}: wavelengths must be strictly increasing")
    if (lower is not None and np.any(values < lower)) or (
        upper is not None and np.any(values > upper)
    ):
        raise ValueError(f"{name}: {column} lies outside [{lower}, {upper}]")
    return wavelength_nm, values


def derive_transmittance(filter_table, refractive_index_table):
    """
    Derive the window transmittance without surface reflection from the camera filter.

    The measured camera filter contains the reflection losses of the two window surfaces and the
    absorption in the window material. The tracer computes the reflections itself, so the
    transmittance table must contain only the absorption: the filter divided by the
    transmission (1 - R)**2 of two surfaces, with R from the refractive index at each filter
    wavelength. The refractive index is interpolated linearly and held constant outside its
    table. A table with a single row is a constant refractive index. Values above one are
    clipped to one.

    Parameters
    ----------
    filter_table: astropy.table.Table
        Camera filter with columns wavelength (with unit) and transmission.
    refractive_index_table: astropy.table.Table
        Refractive index with columns wavelength (with unit) and refractive_index.

    Returns
    -------
    tuple
        Table with the columns wavelength [nm] and transmittance, the number of values that were
        clipped to one, and the refractive index used at each filter wavelength.
    """
    if "incidence_angle" in filter_table.colnames:
        raise ValueError("Normal-incidence derivation requires a wavelength-only camera_filter")
    wavelength_nm, transmission = _response_arrays(
        filter_table, "transmission", name="camera_filter", lower=0.0, upper=1.0
    )
    index_wavelength_nm, index = _response_arrays(
        refractive_index_table,
        "refractive_index",
        name="camera_window_refractive_index",
        lower=1.0,
    )
    index_at_wavelength = np.interp(wavelength_nm, index_wavelength_nm, index)
    two_surfaces = (1.0 - surface_reflectance(index_at_wavelength)) ** 2
    ratio = transmission / two_surfaces
    clipped = int(np.count_nonzero(ratio > 1.0))
    table = Table(
        {
            "wavelength": wavelength_nm * u.nm,
            "transmittance": np.clip(ratio, 0.0, 1.0),
        }
    )
    table["wavelength"].description = "Wavelength"
    table["transmittance"].description = "Transmittance at normal incidence"
    return table, clipped, index_at_wavelength


def _read_model_table(telescope, parameter):
    """Read the ECSV file of a model parameter; return table and parameter record."""
    record = telescope.parameters.get(parameter)
    if not record or not record.get("value"):
        raise ValueError(f"Model {telescope.name} has no {parameter} table")
    path = Path(telescope.config_file_directory) / record["value"]
    return Table.read(path, format="ascii.ecsv"), record


def load_refractive_index(telescope, args_dict):
    """
    Return the refractive-index table and a description of where it came from.

    A file given with ``refractive_index_file`` replaces the model parameter
    ``camera_window_refractive_index``; it is used while the table is not yet in the model.

    Parameters
    ----------
    telescope: simtools.model.telescope_model.TelescopeModel
        Telescope model.
    args_dict: dict
        Application arguments; may contain ``refractive_index_file``.

    Returns
    -------
    tuple
        Table and a short text describing its source.
    """
    index_file = args_dict.get("refractive_index_file")
    if index_file:
        return Table.read(Path(index_file), format="ascii.ecsv"), f"file {Path(index_file).name}"
    try:
        table, record = _read_model_table(telescope, "camera_window_refractive_index")
    except ValueError as error:
        raise ValueError(
            f"{error}; add it to the model or give the table with --refractive_index_file"
        ) from error
    return table, f"model parameter, version {record.get('parameter_version')}"


def derive_and_write(telescope, args_dict, *, context):
    """
    Derive the camera-window transmittance of a telescope model and write it with metadata.

    Parameters
    ----------
    telescope: simtools.model.telescope_model.TelescopeModel
        Telescope model with camera_filter (and camera_window_refractive_index, unless a file is
        given).
    args_dict: dict
        Application arguments; ``output_file`` names the product file and the optional
        ``refractive_index_file`` replaces the model's refractive-index table.
    context: simtools.runtime.context.RunContext
        Runtime context.

    Returns
    -------
    astropy.table.Table
        The derived table.
    """
    if args_dict.get("output_file_format") not in (None, "ecsv", "ascii.ecsv"):
        raise ValueError("Camera-window transmittance output requires ECSV format")
    filter_table, filter_record = _read_model_table(telescope, "camera_filter")
    index_table, index_source = load_refractive_index(telescope, args_dict)
    table, clipped, _ = derive_transmittance(filter_table, index_table)
    if clipped:
        _logger.warning(f"{clipped} transmittance values above one were clipped to one")
    table.meta.update(
        {
            "parameter_name": OUTPUT_PARAMETER,
            "parameter_version": args_dict.get("parameter_version"),
            "instrument": telescope.name,
            "site": args_dict.get("site"),
            "model_version": telescope.model_version,
            "camera_filter": f"version {filter_record.get('parameter_version')}",
            "camera_window_refractive_index": index_source,
            "method": "camera_filter / (1 - R)^2 with R = ((n - 1) / (n + 1))^2, clipped to [0, 1]",
            "assumption": THICKNESS_ASSUMPTION,
        }
    )
    output_file = Path(args_dict["output_file"]).with_suffix(".ecsv")
    metadata_args = dict(args_dict)
    metadata_args["output_file"] = output_file.name
    metadata_args["output_file_format"] = "ecsv"
    metadata_args["metadata_product_data_name"] = OUTPUT_PARAMETER
    metadata_args["metadata_product_data_url"] = (
        f"{MODEL_PARAMETER_SCHEMA_URL}/{OUTPUT_PARAMETER}.schema.yml"
    )
    metadata = MetadataCollector(args_dict=metadata_args, context=context)
    writer.ModelDataWriter.write_product_data(
        output_file=output_file,
        output_file_format="ascii.ecsv",
        metadata=metadata,
        product_data=table,
        validate_schema_file=schema.get_model_parameter_schema_file(OUTPUT_PARAMETER),
        context=context,
    )
    return table
