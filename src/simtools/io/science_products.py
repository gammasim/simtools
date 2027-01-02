"""Read science-test products in the units used for comparison and plotting."""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import QTable, Table

from simtools.io import table_handler

FLASHER_CAMERA_SUMMARY = "flasher_camera_summary.ecsv"
FLASHER_SPE_SPECTRUM = "flasher_spe_spectrum.ecsv"
SWITCHED_GAIN = "switched"

# Metric name: table column, unit of the compared values.
OPTICS_METRICS = {
    "d80": ("psf_cm", u.cm),
    "eff_area": ("eff_area", u.m**2),
    "eff_flen": ("eff_flen", u.cm),
}
#: File name and FITS table name of the image-parameter table of one telescope.
IMAGE_PARAMETERS_FILE = "image_parameters.fits.zst"
IMAGE_PARAMETERS_PATH = "IMAGE_PARAMETERS"
#: Metadata document with the cleaning settings and column units of the image parameters.
IMAGE_PARAMETERS_METADATA = "IMAGE_PARAMETERS_METADATA"
#: Integer columns of the image-parameter tables.
IMAGE_INTEGER_COLUMNS = ("run", "event_id", "multiplicity", "n_pixels")
#: Per-shower quantities identifying the simulated shower (energy, height of first interaction
#: and core position); productions with the same seeds agree in all of them.
IMAGE_SHOWER_COLUMNS = ("energy", "h_first_int", "xcore", "ycore")
#: Units of the image-parameter columns (columns not listed are dimensionless).
IMAGE_UNITS = {
    "size": "p.e.",
    "width": "deg",
    "length": "deg",
    "distance": "deg",
    "time_gradient": "ns/deg",
    "zenith": "deg",
    "azimuth": "deg",
    "energy": "TeV",
    "h_first_int": "m",
    "xcore": "m",
    "ycore": "m",
}
_OFFSET_DECIMALS = 5
_REQUIRED_COLUMNS = ("gain", "pixel", "pedestal_mean", "pedestal_std")


def read_optics_file(path):
    """Read one ray-tracing table in the units used by plots and comparisons.

    Parameters
    ----------
    path : str or pathlib.Path
        Field-angle ECSV file.

    Returns
    -------
    dict
        D80 (cm), area (square metres) and focal length (cm) by offset pair in degrees.

    Raises
    ------
    ValueError
        Empty table, missing column, incompatible unit or duplicate offset.
    """
    table = QTable.read(path, format="ascii.ecsv")
    if len(table) == 0:
        raise ValueError(f"Empty optics table {path}.")
    missing = {"off_x", "off_y", *(column for column, _ in OPTICS_METRICS.values())} - set(
        table.colnames
    )
    if missing:
        raise ValueError(f"Missing column(s) {', '.join(sorted(missing))} in {path}.")
    off_x, off_y = (_values(table, column, u.deg) for column in ("off_x", "off_y"))
    values = {
        metric: _values(
            table,
            column,
            unit,
            # validate_optics writes the effective focal length in cm without a unit.
            default_unit=u.cm if metric == "eff_flen" else None,
        )
        for metric, (column, unit) in OPTICS_METRICS.items()
    }
    rows = {}
    for index, key in enumerate(_offset_keys(off_x, off_y, path)):
        rows[key] = {metric: float(column[index]) for metric, column in values.items()}
    return rows


def _offset_keys(off_x, off_y, path):
    """Return the rounded offset pair of each row; reject duplicates."""
    keys = []
    for offset in zip(off_x, off_y, strict=True):
        # Adding zero turns -0.0 into 0.0.
        key = tuple(float(np.round(angle, _OFFSET_DECIMALS)) + 0.0 for angle in offset)
        if key in keys:
            raise ValueError(f"Duplicate off-axis angle {key} in {path}.")
        keys.append(key)
    return keys


def _values(table, column, unit, default_unit=None):
    """Return a table column as numbers in the given unit."""
    data = table[column]
    data_unit = getattr(data, "unit", None) or default_unit
    if data_unit is None:
        raise ValueError(f"Column {column} has no unit.")
    values = np.asarray(getattr(data, "value", data), dtype=float)
    try:
        return values * data_unit.to(unit)
    except u.UnitConversionError as exc:
        raise ValueError(f"Column {column}: {exc}") from exc


def optics_extras_unit(column):
    """Return the unit of a column of the optics extras table."""
    if column == "d68":
        return u.cm
    return u.ns if column.startswith("time_") else u.deg


def read_optics_extras_file(path):
    """Read one table of D68, arrival times and incidence angles of an optics scan.

    Parameters
    ----------
    path : str or pathlib.Path
        ``optics_extras_*.ecsv`` file.

    Returns
    -------
    dict
        Values in cm (D68), ns (times) and deg (angles) by column name, keyed by offset
        pair in degrees.

    Raises
    ------
    ValueError
        Empty table, missing offset columns, column without unit or with an incompatible
        unit, or duplicate offset.
    """
    table = QTable.read(path, format="ascii.ecsv")
    if len(table) == 0 or not {"off_x", "off_y"} <= set(table.colnames):
        raise ValueError(f"Invalid optics extras table {path}.")
    off_x, off_y = (_values(table, column, u.deg) for column in ("off_x", "off_y"))
    values = {
        name: _values(table, name, optics_extras_unit(name))
        for name in table.colnames
        if name not in ("off_x", "off_y")
    }
    return {
        key: {name: float(column[index]) for name, column in values.items()}
        for index, key in enumerate(_offset_keys(off_x, off_y, path))
    }


def read_summary(path):
    """Read per-pixel pedestal statistics sorted by pixel.

    Parameters
    ----------
    path : str or pathlib.Path
        Pedestal summary ECSV file.

    Returns
    -------
    dict
        Pixel indices, pedestal means and standard deviations by gain.

    Raises
    ------
    ValueError
        Missing columns or empty table.
    """
    table = Table.read(path, format="ascii.ecsv")
    missing = sorted(set(_REQUIRED_COLUMNS) - set(table.colnames))
    if missing:
        raise ValueError(f"Missing column(s) {', '.join(missing)} in {path}.")
    table.sort(["gain", "pixel"])
    channels = {}
    gains = np.asarray(table["gain"], dtype=str)
    for gain in np.unique(gains):
        rows = table[gains == gain]
        channels[str(gain)] = tuple(
            np.asarray(rows[column], dtype=float) for column in _REQUIRED_COLUMNS[1:]
        )
    if not channels:
        raise ValueError(f"Empty pedestal summary {path}.")
    return channels


def read_image_parameters(path):
    """Read the image-parameter table of one telescope.

    Parameters
    ----------
    path : str or pathlib.Path
        Table file, or the telescope directory holding it.

    Returns
    -------
    astropy.table.Table
        Image parameters, one row per triggered telescope image. The metadata holds the
        cleaning settings and column units.
    """
    path = Path(path)
    if path.is_dir():
        path = path / IMAGE_PARAMETERS_FILE
    table_handler.validate_table_path(path)
    with table_handler.open_fits(path) as hdus:
        table = table_handler.read_tables(hdus, [IMAGE_PARAMETERS_PATH])[IMAGE_PARAMETERS_PATH]
        table.meta.update(table_handler.metadata_from_hdu(hdus[IMAGE_PARAMETERS_METADATA]))
    return table
