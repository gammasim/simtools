"""Model-parameter output validation against the simulation model."""

import numpy as np

from simtools.application.model_reader import create_model_reader_from_configuration
from simtools.io import ascii_handler
from simtools.model.model_parameter import ModelParameter
from simtools.testing.output_validation.reference import compare_values
from simtools.utils import value_conversion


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
