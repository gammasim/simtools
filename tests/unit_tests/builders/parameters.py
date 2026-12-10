"""Build table values for model-parameter test assets from their packaged schemas.

Values are taken from what a schema declares (``default``, ``allowed_values``,
``allowed_range``, column type). Tests that need realistic values pass them explicitly.
"""

from astropy.table import Table

_EXAMPLE_STRING = "example"


def table_value(column_definitions):
    """Return a one-row table built from the column definitions."""
    return Table(
        {column["name"]: [_scalar_value(column)] for column in column_definitions},
        units={
            column["name"]: column["unit"] for column in column_definitions if column.get("unit")
        },
    )


def columns(data):
    """Return the table column definitions of a table-valued parameter."""
    return data[0].get("table_columns", [])


def _scalar_value(definition):
    """Return a value for a scalar datum or table column from its type and limits."""
    if "default" in definition:
        return definition["default"]
    if definition.get("allowed_values"):
        return definition["allowed_values"][0]
    limits = definition.get("allowed_range", {})
    for limit in ("min", "max"):
        if limit in limits:
            return limits[limit]
    kind = definition.get("type", "string")
    if kind in ("string", "str"):
        return _EXAMPLE_STRING
    if kind in ("boolean", "bool"):
        return False
    if kind.startswith(("int", "uint")):
        return 0
    return 0.0
