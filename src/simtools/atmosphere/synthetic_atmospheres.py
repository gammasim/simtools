"""Derive synthetic aerosol, volcanic and cloud-layer variants of a transmission table.

The variants add optical depth to a model ``atmospheric_transmission`` table (columns
``wavelength``, ``altitude`` in a.s.l., ``extinction`` as vertical optical depth from the
observatory level):

- ``aerosol_volcanic``: an aerosol power law ``tau = 0.02 (lambda / 550 nm)^-1.39`` plus a
  volcanic episode of +0.065 mag in the V band with the same wavelength dependence, added to
  all levels.
- ``layer``: a gray layer (cloud or aerosol) of optical depth 0.3, added to all levels at and
  above 5 km a.s.l.

The tables are stress inputs without external data.
"""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

_WAVELENGTH = "wavelength"
_ALTITUDE = "altitude"
_EXTINCTION = "extinction"

MAG_PER_NEPER = 2.5 / np.log(10.0)
V_BAND = 550.0 * u.nm
AEROSOL_ANGSTROM_EXPONENT = 1.39
AEROSOL_OPTICAL_DEPTH = 0.02
VOLCANIC_DELTA_V_MAG = 0.065
LAYER_ALTITUDE = 5.0 * u.km
LAYER_OPTICAL_DEPTH = 0.3
_LAYER_SAMPLE_WAVELENGTH = 500.0 * u.nm
_LAYER_SAMPLE_BELOW = 4.5 * u.km
_LAYER_SAMPLE_ABOVE = 5.5 * u.km

VARIANTS_FILE = "atmosphere_variants.ecsv"
REFERENCE = "reference"
AEROSOL_VOLCANIC = "aerosol_volcanic"
LAYER = "layer"


def _values(table, name, unit=None):
    """Return a column as floats, converted to a unit if the column has one."""
    column = table[name]
    if unit is not None and getattr(column, "unit", None) is not None:
        return np.asarray(u.Quantity(column).to_value(unit), dtype=float)
    return np.asarray(column, dtype=float)


def aerosol_optical_depth(wavelength, optical_depth_v):
    """
    Return the optical depth of an aerosol power law.

    Parameters
    ----------
    wavelength : astropy.units.Quantity
        Wavelengths.
    optical_depth_v : float
        Optical depth at 550 nm.

    Returns
    -------
    numpy.ndarray
        ``optical_depth_v (lambda / 550 nm)^-1.39``.
    """
    ratio = (wavelength / V_BAND).to_value(u.dimensionless_unscaled)
    return optical_depth_v * ratio**-AEROSOL_ANGSTROM_EXPONENT


def _with_added_depth(table, added, description):
    """Return a copy of a transmission table with added optical depth per row."""
    variant = table.copy()
    extinction = variant[_EXTINCTION]
    values = _values(variant, _EXTINCTION) + added
    variant[_EXTINCTION] = values * (extinction.unit or u.dimensionless_unscaled)
    variant.meta["synthetic_variant"] = description
    return variant


def aerosol_volcanic_table(table):
    """Return the table with the aerosol and volcanic optical depth added to all levels."""
    wavelength = _values(table, _WAVELENGTH, u.nm) * u.nm
    added = aerosol_optical_depth(wavelength, AEROSOL_OPTICAL_DEPTH) + aerosol_optical_depth(
        wavelength, VOLCANIC_DELTA_V_MAG / MAG_PER_NEPER
    )
    return _with_added_depth(table, added, "aerosol power law and volcanic episode")


def layer_table(table):
    """Return the table with a gray layer added to all levels at and above the layer altitude."""
    altitude = _values(table, _ALTITUDE, u.km)
    added = np.where(altitude >= LAYER_ALTITUDE.to_value(u.km), LAYER_OPTICAL_DEPTH, 0.0)
    return _with_added_depth(table, added, "gray layer")


def transmission_to_top(table):
    """
    Return the direct vertical transmission from the observatory level to the top of the table.

    Parameters
    ----------
    table : astropy.table.Table
        Transmission table.

    Returns
    -------
    tuple of numpy.ndarray
        Wavelengths (nm) with a value at the highest altitude of the table, and transmission.
    """
    altitude = _values(table, _ALTITUDE, u.km)
    top = np.isclose(altitude, altitude.max(), rtol=0, atol=1e-9)
    wavelength = _values(table, _WAVELENGTH, u.nm)[top]
    order = np.argsort(wavelength)
    return wavelength[order], np.exp(-_values(table, _EXTINCTION)[top][order])


def _depth_at(table, wavelength, altitude):
    """Return the optical depth at one wavelength, linearly interpolated in altitude."""
    selected = np.isclose(_values(table, _WAVELENGTH, u.nm), wavelength.to_value(u.nm))
    if not selected.any():
        raise ValueError(f"Transmission table has no wavelength {wavelength}.")
    heights = _values(table, _ALTITUDE, u.km)[selected]
    order = np.argsort(heights)
    if not heights.min() <= altitude.to_value(u.km) <= heights.max():
        raise ValueError(
            f"Transmission table at {wavelength} covers {heights.min():g}-{heights.max():g} km, "
            f"not {altitude}."
        )
    return float(
        np.interp(
            altitude.to_value(u.km), heights[order], _values(table, _EXTINCTION)[selected][order]
        )
    )


def _layer_metrics(table, layered):
    """Return the differences of the layer table from its base table."""
    difference = _values(layered, _EXTINCTION) - _values(table, _EXTINCTION)
    expected = np.where(
        _values(table, _ALTITUDE, u.km) >= LAYER_ALTITUDE.to_value(u.km), LAYER_OPTICAL_DEPTH, 0.0
    )

    def sample(altitude):
        return _depth_at(layered, _LAYER_SAMPLE_WAVELENGTH, altitude) - _depth_at(
            table, _LAYER_SAMPLE_WAVELENGTH, altitude
        )

    return {
        "altitude": {"value": LAYER_ALTITUDE.to_value(u.km), "unit": "km"},
        "optical_depth": LAYER_OPTICAL_DEPTH,
        "difference_max_abs_error": float(np.max(np.abs(difference - expected))),
        "difference_below": sample(_LAYER_SAMPLE_BELOW),
        "difference_above": sample(_LAYER_SAMPLE_ABOVE),
    }


def characterize_synthetic_atmospheres(table, output_path):
    """
    Write the synthetic variants of a transmission table and their record values.

    Writes ``synthetic_transmission_<variant>.ecsv`` for each variant and
    ``atmosphere_variants.ecsv`` with the transmission to the top of the table of the reference
    and each variant.

    Parameters
    ----------
    table : astropy.table.Table
        Model transmission table.
    output_path : str or pathlib.Path
        Output directory.

    Returns
    -------
    dict
        Record values of the aerosol and layer variants.
    """
    output_path = Path(output_path)
    variants = {AEROSOL_VOLCANIC: aerosol_volcanic_table(table), LAYER: layer_table(table)}
    for name, variant in variants.items():
        variant.write(
            output_path / f"synthetic_transmission_{name}.ecsv",
            format="ascii.ecsv",
            overwrite=True,
        )

    wavelength, transmission = transmission_to_top(table)
    columns = {REFERENCE: transmission}
    columns.update({name: transmission_to_top(variant)[1] for name, variant in variants.items()})
    Table({_WAVELENGTH: wavelength * u.nm, **columns}).write(
        output_path / VARIANTS_FILE, format="ascii.ecsv", overwrite=True
    )

    added = _values(variants[AEROSOL_VOLCANIC], _EXTINCTION) - _values(table, _EXTINCTION)
    volcanic = aerosol_optical_depth(V_BAND, VOLCANIC_DELTA_V_MAG / MAG_PER_NEPER)
    return {
        AEROSOL_VOLCANIC: {
            "volcanic_delta_v_mag": float(volcanic * MAG_PER_NEPER),
            "added_optical_depth_min": float(added.min()),
            "added_optical_depth_max": float(added.max()),
            "max_transmission_difference": float(
                np.max(np.abs(columns[AEROSOL_VOLCANIC] - transmission))
            ),
        },
        LAYER: _layer_metrics(table, variants[LAYER])
        | {"max_transmission_difference": float(np.max(np.abs(columns[LAYER] - transmission)))},
    }
