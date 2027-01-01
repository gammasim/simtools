"""Mirror reflectivity and telescope structure of a telescope model.

All quantities are model inputs; no simulation is run. Reflectivities are unweighted means over
300-550 nm of the model tables at their smallest incidence angle. Areas are geometric:
the facets of a segmented dish, or the segments (else the annulus) of the primary of a
dual-mirror telescope. The camera-body area fraction is the camera-body cross section divided by the
(primary) mirror area. Without an explicit ``telescope_structure``, structural shadowing is
parameterised by ``telescope_transmission``, whose first value is the on-axis transmission.
"""

import math
from pathlib import Path

import astropy.units as u
import numpy as np
import yaml
from astropy.table import Table

from simtools.model.mirrors import is_dual_mirror
from simtools.model.model_utils import export_model_files
from simtools.model.telescope_geometry import SHAPES

SUMMARY_PATTERN = "mirror_structure_summary_*.yml"
CURVE_PATTERN = "mirror_reflectivity_*.ecsv"
WAVELENGTH_RANGE_NM = (300, 550)
#: Measured MST mirror reflectivities, mean over 300-550 nm, of two facet types. Which type is
#: mounted at which site is not confirmed, so both are listed for every MST. Record only.
MEASURED_MST_REFLECTIVITY = {"MLT": 0.886, "KPS1": 0.914}
#: Aperture shape code of each segment kind with a diameter.
_SEGMENT_SHAPES = {"circular": 0, "hex": 1, "square": 2, "yhex": 3}


def evaluate(tel_model):
    """Evaluate mirror reflectivity and structure of a telescope model.

    Parameters
    ----------
    tel_model : TelescopeModel
        Telescope model.

    Returns
    -------
    tuple
        Summary dictionary and table of the reflectivity against wavelength.

    Raises
    ------
    ValueError
        A reflectivity table does not cover 300-550 nm or an aperture shape is unknown.
    """
    dual = is_dual_mirror(tel_model)
    low, high = WAVELENGTH_RANGE_NM
    wavelength = np.arange(low, high + 1, 1.0)
    curve = Table([wavelength * u.nm], names=("wavelength",))
    metrics = {}
    prefixes = ("", "secondary_") if dual else ("",)
    for prefix in prefixes:
        parameter = f"{prefix}mirror_reflectivity"
        if prefix and parameter not in tel_model.parameters:
            values = curve["reflectivity"]
        else:
            values = reflectivity_curve(tel_model.get_parameter_table(parameter), wavelength)
        curve[f"{prefix}reflectivity"] = values
        metrics[f"{prefix}reflectivity_mean"] = _metric(np.mean(values))
    measurements = MEASURED_MST_REFLECTIVITY if tel_model.name.startswith("MST") else {}
    for name, value in measurements.items():
        difference = 100.0 * (metrics["reflectivity_mean"]["value"] - value)
        metrics[f"reflectivity_minus_{name.lower()}"] = _metric(difference, "percentage points")

    n_facets, mirror_area = _mirror_geometry(tel_model, dual)
    metrics["n_facets"] = _metric(n_facets)
    metrics["mirror_area"] = _metric(mirror_area, "m2")
    metrics.update(_shadowing(tel_model, mirror_area))
    summary = {
        "telescope": tel_model.name,
        "model_version": tel_model.model_version,
        "wavelength_range_nm": list(WAVELENGTH_RANGE_NM),
        "measurements": measurements,
        "metrics": metrics,
    }
    return summary, curve


def reflectivity_curve(table, wavelength):
    """Reflectivity at the given wavelengths (nm), at the smallest tabulated incidence angle.

    Parameters
    ----------
    table : astropy.table.Table
        Reflectivity table with columns ``wavelength``, ``reflectivity`` and, optionally,
        ``incidence_angle``.
    wavelength : numpy.ndarray
        Wavelengths in nm.

    Returns
    -------
    numpy.ndarray
        Interpolated reflectivity.

    Raises
    ------
    ValueError
        Missing column or table not covering the wavelengths.
    """
    missing = [name for name in ("wavelength", "reflectivity") if name not in table.colnames]
    if missing:
        raise ValueError(f"Reflectivity table misses column(s) {', '.join(missing)}.")
    if "incidence_angle" in table.colnames:
        angle = np.asarray(table["incidence_angle"], dtype=float)
        table = table[angle == angle.min()]
    x = table["wavelength"]
    if getattr(x, "unit", None) is not None:
        x = u.Quantity(x).to_value(u.nm)
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    x = x[order]
    if x[0] > wavelength.min() or x[-1] < wavelength.max():
        raise ValueError(
            f"Reflectivity table covers {x[0]:g}-{x[-1]:g} nm, not "
            f"{wavelength.min():g}-{wavelength.max():g} nm."
        )
    return np.interp(wavelength, x, np.asarray(table["reflectivity"], dtype=float)[order])


def aperture_area(shape_code, width):
    """Area of an aperture of a given shape code and width (flat-to-flat or diameter).

    Parameters
    ----------
    shape_code : int
        Shape code of the model (0 circle, 1 and 3 hexagon, 2 square).
    width : float or numpy.ndarray
        Width in the unit of length used for the area.

    Returns
    -------
    float or numpy.ndarray
        Area.

    Raises
    ------
    ValueError
        Unknown shape code.
    """
    shape = SHAPES.get(int(shape_code))
    if shape is None:
        raise ValueError(f"Unsupported aperture shape code {shape_code}.")
    if shape == "circle":
        return math.pi / 4 * width**2
    if shape == "square":
        return width**2
    return math.sqrt(3) / 2 * width**2


def _metric(value, unit=""):
    value = float(value)
    return {"value": int(value) if value.is_integer() and not unit else value, "unit": unit}


def _length(tel_model, name):
    """Value of a length parameter in metres, zero if the model does not have it."""
    if name not in tel_model.parameters or tel_model.get_parameter_value(name) is None:
        return 0.0
    return tel_model.get_parameter_value_with_unit(name).to_value(u.m)


def _mirror_geometry(tel_model, dual):
    """Return the number of facets and the geometric (primary) mirror area in m2.

    An aspheric primary without segmentation has no facets.
    """
    if dual:
        segments = tel_model.parameters.get("primary_mirror_segmentation", {}).get("value")
        if isinstance(segments, str):
            raise ValueError(
                "File-backed primary_mirror_segmentation (parameter schema 0.1.0) is not "
                f"supported: {segments}."
            )
        if segments:
            return segment_geometry(segments)
        outer = _length(tel_model, "primary_mirror_diameter")
        hole = _length(tel_model, "primary_mirror_hole_diameter")
        return 0, math.pi / 4 * (outer**2 - hole**2)
    export_model_files(tel_model)
    table = tel_model.mirrors.mirror_table
    diameter = u.Quantity(table["mirror_diameter"]).to_value(u.m)
    area = sum(
        aperture_area(code, width)
        for code, width in zip(table["shape_type"], diameter, strict=True)
    )
    return len(table), float(area)


def segment_geometry(segments):
    """Return the number and total area (m2) of the segments of a segmented mirror.

    Parameters
    ----------
    segments : list of dict
        Value of a mirror-segmentation parameter (records of parameter schema 0.2.0). Gaps
        between ring segments are ignored; rotations do not change the areas.

    Returns
    -------
    tuple
        Number of segments and area in m2.

    Raises
    ------
    ValueError
        Unsupported segment kind.
    """
    count, area = 0, 0.0
    for segment in segments:
        kind = segment.get("kind")
        number = segment.get("count", 1)
        if kind == "ring":
            r_min, r_max = (_quantity(segment[key], u.m) for key in ("r_min", "r_max"))
            one = 0.5 * (r_max**2 - r_min**2) * _quantity(segment["dphi"], u.rad)
        elif kind in _SEGMENT_SHAPES:
            one = aperture_area(_SEGMENT_SHAPES[kind], _quantity(segment["diameter"], u.m))
        elif kind == "polygon":
            one = polygon_area(segment["vertices"])
        else:
            raise ValueError(f"Unsupported mirror segment kind {kind}.")
        count += number
        area += number * one
    return count, area


def polygon_area(vertices):
    """Return the area (m2) of a polygon from its vertices (shoelace formula).

    Parameters
    ----------
    vertices : list of dict
        Vertices with ``x`` and ``y`` length quantities, in order around the polygon.

    Returns
    -------
    float
        Area in m2.
    """
    x = np.array([_quantity(vertex["x"], u.m) for vertex in vertices])
    y = np.array([_quantity(vertex["y"], u.m) for vertex in vertices])
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _quantity(entry, unit):
    return u.Quantity(entry["value"], entry["unit"]).to_value(unit)


def _shadowing(tel_model, mirror_area):
    """Return the metrics of the camera body and of the telescope structure."""
    diameter = _length(tel_model, "camera_body_diameter")
    area = 0.0
    if diameter:
        # camera_body_shape defaults to 0 (circular), as in telescope_geometry.
        shape = tel_model.parameters.get("camera_body_shape", {}).get("value", 0)
        area = aperture_area(int(shape), diameter)
    explicit = bool(tel_model.parameters.get("telescope_structure", {}).get("value"))
    elements = len(tel_model.get_parameter_table("telescope_structure")) if explicit else 0
    metrics = {
        "camera_body_diameter": _metric(diameter, "m"),
        "camera_body_area_fraction": _metric(area / mirror_area, "1"),
        "explicit_structure": _metric(explicit),
        "n_structure_elements": _metric(elements),
    }
    if not explicit:
        # A single coefficient may be returned as a scalar.
        transmission = float(
            np.atleast_1d(tel_model.get_parameter_value("telescope_transmission"))[0]
        )
        metrics["parameterised_shadowed_fraction"] = _metric(1.0 - transmission, "1")
    return metrics


def write_results(summary, curve, output_dir):
    """Write the summary and the reflectivity table of one telescope.

    Parameters
    ----------
    summary : dict
        Summary of ``evaluate``.
    curve : astropy.table.Table
        Reflectivity table of ``evaluate``.
    output_dir : pathlib.Path
        Output directory.

    Returns
    -------
    tuple
        Paths of the summary and of the table.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = summary["telescope"]
    summary_file = output_dir / f"mirror_structure_summary_{name}.yml"
    curve_file = output_dir / f"mirror_reflectivity_{name}.ecsv"
    summary_file.write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8")
    curve.write(curve_file, format="ascii.ecsv", overwrite=True)
    return summary_file, curve_file
