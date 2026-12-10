"""Comparison helpers for sim_telarray reference tests.

Numbers are compared within 1e-9 relative tolerance; ECSV table columns row by row.
"""

import math

TABLE_COLUMNS_NOT_COMPARED = {
    "use_default_multiplicity",
    "group_order",
    "pixel_order",
    "member_order",
}


def close_number(actual, expected):
    """Return whether two numbers agree within 1e-9 relative; NaN matches NaN."""
    if math.isnan(actual) or math.isnan(expected):
        return math.isnan(actual) and math.isnan(expected)
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def resolve_default_multiplicity(reference, default_multiplicity):
    """Replace reference ``use_default_multiplicity`` groups by their resolved multiplicity."""
    if "use_default_multiplicity" not in reference.colnames or default_multiplicity is None:
        return reference
    resolved = reference.copy()
    resolved["multiplicity"] = [
        default_multiplicity if flag else value
        for flag, value in zip(
            reference["use_default_multiplicity"].tolist(),
            reference["multiplicity"].tolist(),
            strict=True,
        )
    ]
    return resolved
