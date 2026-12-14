"""Model-parameter output validation against the simulation model."""

from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.application.model_reader import create_model_reader_from_configuration
from simtools.io import ascii_handler
from simtools.model.model_parameter import ModelParameter
from simtools.testing.output_validation.reference import compare_values
from simtools.utils import value_conversion


def _table_file_name(value):
    """Return the table file name of a table-valued record value (None otherwise)."""
    if isinstance(value, dict) and isinstance(value.get("table"), str):
        return value["table"]
    return None


def _compare_tables(generated, reference, tolerance, scaling):
    """Compare two tables column by column.

    Floating-point columns are scaled and compared within a relative tolerance; all other
    columns (identifiers such as pixel ids) must match exactly.
    """
    if generated.colnames != reference.colnames or len(generated) != len(reference):
        return False
    for name in reference.colnames:
        reference_column = np.asarray(reference[name])
        generated_column = np.asarray(generated[name])
        if reference_column.dtype.kind == "f":
            equal = np.allclose(
                generated_column.astype(float) * scaling,
                reference_column.astype(float),
                rtol=tolerance,
            )
        else:
            equal = np.array_equal(generated_column, reference_column)
        if not equal:
            return False
    return True


def _scaled(value, scaling):
    """Scale a numerical value, or the ``value`` entry of a value mapping."""
    if isinstance(value, dict):
        if "value" not in value:
            raise TypeError("mapping without 'value' entry")
        return {**value, "value": _scaled(value["value"], scaling)}
    return np.asarray(value) * scaling


def validate(path, rule, configuration, model_reader=None):
    """Compare a generated parameter value with its model reference.

    The reference is the model value at ``rule["reference_parameter_name"]`` (a dotted model
    parameter path) of the element given by ``configuration`` (``telescope`` or ``site``).

    Parameters
    ----------
    model_reader : object, optional
        Reader selected for the current validation run. A reader is created from
        configuration only when this is omitted.
    """
    parameter_path = rule["reference_parameter_name"]
    if model_reader is None:
        model_reader = create_model_reader_from_configuration(configuration)
    model = ModelParameter(
        model_version=configuration.get("model_version"),
        site=configuration.get("site"),
        array_element_name=configuration.get("telescope"),
        model_reader=model_reader,
    )
    reference_value = model.value(parameter_path)
    generated_value = ascii_handler.collect_data_from_file(path)["value"]
    scaling = rule.get("scaling", 1.0)
    generated_table = _table_file_name(generated_value)
    if generated_table is not None and _table_file_name(reference_value) is not None:
        generated = Table.read(Path(path).parent / generated_table, format="ascii.ecsv")
        if not _compare_tables(generated, model.table(parameter_path), rule["tolerance"], scaling):
            raise AssertionError(
                f"Output '{path}' model parameter '{parameter_path}' differs from the model "
                "reference."
            )
        return
    comparable_value = (
        value_conversion.convert_string_to_list(generated_value)
        if isinstance(generated_value, str)
        else generated_value
    )
    generated_value = comparable_value
    if not np.isclose(scaling, 1.0):
        try:
            generated_value = _scaled(comparable_value, scaling)
        except (TypeError, ValueError) as exc:
            raise AssertionError(
                f"Output '{path}' model parameter '{parameter_path}' cannot be scaled by {scaling}."
            ) from exc
    if not compare_values(generated_value, reference_value, rule["tolerance"], True):
        raise AssertionError(
            f"Output '{path}' model parameter '{parameter_path}' differs from the model reference."
        )
