"""sim_telarray output and configuration validators."""

import logging
import re

from simtools.model import sim_telarray_registry
from simtools.simtel import sim_telarray_metadata
from simtools.testing import assertions

_logger = logging.getLogger(__name__)
_CFG_IGNORE_KEYS = ("config_release", "Label", "simtools_")
# Image-cleaning scale of the sim_telarray output; not part of the simulation model.
_CFG_IGNORE_PARAMETERS = ("tailcut_scale",)
# Significant digits of a numeric comparison (absorbs unit-conversion round-off).
_NUMERIC_DIGITS = 12
_MODEL_FILE_NAME = re.compile(r"^\w+-\d+\.\d+\.\d+-(?P<element>[\w-]+\.\w+)$")


def validate_output(path, rule):
    """Validate sim_telarray event data and metadata."""
    expected_output = {"event_type": rule.get("event_type", "shower")}
    expected_output.update(
        {name: expectation["range"] for name, expectation in rule.get("event", {}).items()}
    )
    config = {"expected_sim_telarray_output": expected_output}
    if "metadata" in rule:
        config["expected_sim_telarray_metadata"] = rule["metadata"]
    if not assertions.check_output_from_sim_telarray(path, config):
        raise AssertionError(f"Output '{path}' failed sim_telarray validation.")


def _assignment_metadata_keys():
    registry = sim_telarray_metadata.get_meta_parameter_registry(validate=False)
    return {
        name
        for name, definition in registry["meta_parameters"].items()
        if definition["mode"] == "assign"
    }


def _model_file_owner(value):
    """Return the element part of a model file name (``<name>-<version>-<element>.<ext>``).

    TEMPORARY: model file names changed with the hierarchical model; the reference
    configurations still carry the old names. Only the element the file belongs to and
    the extension are compared. Other values are returned unchanged.
    """
    match = _MODEL_FILE_NAME.match(value)
    return f"<model file>-{match.group('element')}" if match else value


def _numeric_value(value):
    """Return numeric values in canonical form, or None if a value is not numeric.

    Integers and floats of equal value compare equal ("1" and "1.0"), values are rounded to
    ``_NUMERIC_DIGITS`` significant digits, and trailing zeros of a list are dropped
    (sim_telarray reads a missing trailing value as zero).
    """
    try:
        numbers = [float(token) for token in re.split(r"[\s,]+", value.strip()) if token]
    except ValueError:
        return None
    while len(numbers) > 1 and not numbers[-1]:
        numbers.pop()
    return tuple(float(f"{number:.{_NUMERIC_DIGITS}g}") for number in numbers)


def _comparable_value(value):
    """Return a value in the form used for comparison."""
    numeric = _numeric_value(value)
    return _model_file_owner(value) if numeric is None else numeric


def _without_parameters(parts, ignore_parameters):
    """Return the split configuration (parameters, control lines) without ignored parameters."""
    parameters, control_lines = parts
    ignored = set(ignore_parameters) | set(_CFG_IGNORE_PARAMETERS)
    return {
        k: _comparable_value(v) for k, v in parameters.items() if k not in ignored
    }, control_lines


def _split_lines(lines, file_label):
    parameters = {}
    control_lines = []
    metadata_keys = _assignment_metadata_keys()
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if any(ignore_key in line for ignore_key in _CFG_IGNORE_KEYS):
            _logger.debug(f"Ignoring line in {file_label}: {line}")
            continue
        if re.match(r"metaparam (global|telescope) (add|set)\b", line):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if separator and key.replace("_", "").isalnum():
            if key not in metadata_keys:
                parameters[key] = value.strip()
            continue
        control_lines.append(line)
    return parameters, control_lines


def _default_text(value):
    """Return a sim_telarray default as configuration text."""
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def _without_unmatched_defaults(reference, output):
    """Drop parameters present on one side only whose value is the sim_telarray default.

    sim_telarray uses its default for a parameter that is not written, so writing the default
    and omitting the line configure the same simulation.
    """
    defaults = {
        name: _comparable_value(_default_text(value))
        for name, value in sim_telarray_registry.default_values().items()
    }

    def at_default(name, value):
        return name in defaults and value == defaults[name]

    return (
        {k: v for k, v in reference.items() if k in output or not at_default(k, v)},
        {k: v for k, v in output.items() if k in reference or not at_default(k, v)},
    )


def compare_config_files(reference_file, output_file, ignore_parameters=()):
    """
    Compare sim_telarray parameters and control lines.

    Numbers compare by value; a parameter written on one side only compares equal when its
    value is the sim_telarray default.

    Parameters
    ----------
    reference_file, output_file: Path
        sim_telarray configuration files.
    ignore_parameters: iterable of str
        Parameter names that are not compared (e.g., values that depend on run settings).
    """
    with (
        open(reference_file, encoding="utf-8") as reference,
        open(output_file, encoding="utf-8") as output,
    ):
        reference_parts = _without_parameters(
            _split_lines(reference, reference_file), ignore_parameters
        )
        output_parts = _without_parameters(_split_lines(output, output_file), ignore_parameters)
    reference_parameters, output_parameters = _without_unmatched_defaults(
        reference_parts[0], output_parts[0]
    )
    reference_parts = (reference_parameters, reference_parts[1])
    output_parts = (output_parameters, output_parts[1])
    if reference_parts != output_parts:
        _logger.error(f"sim_telarray configuration differs: {reference_file} != {output_file}")
        return False
    return True
