"""Compare and report atmospheric and telescope transmission tables.

A result directory holds one subdirectory per telescope with the tables written by
``simtools-validate-transmission``. All differences are absolute differences of the
transmission.
"""

import numpy as np
from astropy.table import Table

from simtools.science_tests import comparison_io, transmission
from simtools.visualization import plot_science_comparison as plots

DEFAULT_TOLERANCES = {
    "atmosphere": 1e-6,
    "atmosphere_curved": 1e-3,
    "telescope_transmission": 1e-6,
}
_ATMOSPHERE = "atmosphere"
_TELESCOPE = "telescope"
_GRID = {
    _ATMOSPHERE: ("curvature", "wavelength", "emission_altitude", "zenith_angle"),
    _TELESCOPE: ("off_axis_angle",),
}


def compare(args, tolerances, result, pdf_pages):
    """Compare transmission tables telescope by telescope.

    Parameters
    ----------
    args : dict
        Application arguments.
    tolerances : dict
        Advisory absolute tolerances overriding ``DEFAULT_TOLERANCES``.
    result : dict
        Comparison result to be filled. The status is set to ``no_reference`` if the
        baseline directory does not exist.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    bool
        True if all telescopes and tables are compared.

    Raises
    ------
    ValueError
        Unknown tolerance name or no telescope directories.
    """
    limits = comparison_io.compare_telescopes(
        args,
        tolerances,
        result,
        pdf_pages,
        defaults=DEFAULT_TOLERANCES,
        read=read_tables,
        compare=_compare_product,
    )
    if limits is None:
        return False
    plots.plot_transmission_differences(
        result["comparisons"], (args["baseline_label"], args["candidate_label"]), pdf_pages
    )
    return not result["diagnostics"]


def read_tables(directory):
    """Read the transmission tables of one telescope.

    Parameters
    ----------
    directory : str or pathlib.Path
        Output path of ``simtools-validate-transmission``.

    Returns
    -------
    dict
        Atmospheric and telescope transmission tables.

    Raises
    ------
    OSError
        Missing table.
    ValueError
        Missing column.
    """
    tables = {}
    for name, file_name in (
        (_ATMOSPHERE, transmission.ATMOSPHERE_FILE),
        (_TELESCOPE, transmission.TELESCOPE_FILE),
    ):
        table = Table.read(directory / file_name, format="ascii.ecsv")
        missing = sorted({*_GRID[name], "transmission", "reference"} - set(table.colnames))
        if missing:
            raise ValueError(f"Missing column(s) {', '.join(missing)} in {file_name}.")
        tables[name] = table
    return tables


def _compare_product(name, tables, limits, changes, diagnostics):
    baseline, candidate = tables["baseline"][name], tables["candidate"][name]
    if len(baseline) != len(candidate) or not all(
        np.array_equal(baseline[column], candidate[column]) for column in _GRID[name]
    ):
        diagnostics.append(f"The {name} grids differ.")
        return
    if len(candidate) == 0:
        diagnostics.append(f"The {name} grids are empty.")
        return
    difference = np.abs(
        np.asarray(candidate["transmission"]) - np.asarray(baseline["transmission"])
    )
    deviation = np.abs(np.asarray(candidate["transmission"]) - np.asarray(candidate["reference"]))
    if not np.all(np.isfinite(difference) & np.isfinite(deviation)):
        diagnostics.append(f"Non-finite {name} transmission.")
        return
    if name == _TELESCOPE:
        limit = limits["telescope_transmission"]
        changes["telescope_transmission"] = _change(difference, limit)
        changes["telescope_transmission_reference"] = _change(deviation, limit)
        return
    same_model = baseline.meta.get("curved_model") == candidate.meta.get("curved_model")
    for curvature, limit_name in (
        (transmission.FLAT, "atmosphere"),
        (transmission.CURVED, "atmosphere_curved"),
    ):
        rows = np.asarray(candidate["curvature"]) == curvature
        if not np.any(rows):
            diagnostics.append(f"The {name} grids have no {curvature} rows.")
            continue
        limit = limits[limit_name]
        changes[f"atmosphere_reference ({curvature})"] = _change(deviation[rows], limit)
        if curvature == transmission.FLAT:
            changes[f"atmosphere ({curvature})"] = _change(difference[rows], limit)
        elif same_model:
            changes[f"atmosphere ({curvature})"] = _change(difference[rows], limits["atmosphere"])
        else:
            # Different curvature models: the difference is recorded, not judged.
            changes[f"atmosphere_model_difference ({curvature})"] = _change(difference[rows])


def _change(differences, tolerance=None):
    value = float(np.max(differences))
    return {
        "value": value,
        "tolerance": tolerance,
        "advisory": tolerance is not None and value > tolerance,
    }
