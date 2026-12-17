"""Parameter descriptors of the simulation model and validation of values against them.

One descriptor per parameter path (``schemas/model_parameters/<dotted/path>.schema.yml``)
defines the value schema, applicability (``applies_to``) and selectors. Shared documents
(definitions, record, production table, bundle) are in ``schemas/model/``.
"""

from __future__ import annotations

import functools
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from astropy.table import Table
from jsonschema import Draft202012Validator, SchemaError, ValidationError, validators
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from simtools.constants import MODEL_PARAMETER_SCHEMA_PATH, MODEL_SCHEMA_PATH
from simtools.io import ascii_handler
from simtools.utils import names

_STANDARD_SCHEMA_ID = "https://json-schema.org/draft/2020-12/schema"
_DEFINITIONS_FILE = "definitions.schema.yml"
_PARAMETER_METASCHEMA_FILE = "parameter.metaschema.yml"
_PART_METASCHEMA_FILE = "part.metaschema.yml"
_PART_REFERENCE = re.compile(r"^\w+/\w+\.part\.yml$", re.ASCII)
_TABLE_FIELD = "table"
_TABLE_DATATYPES = {"i": "int64", "u": "int64", "f": "float64", "b": "bool", "U": "string"}


class _LoadedDescriptor(dict):
    """A descriptor paired with its local JSON Schema reference registry."""

    def __init__(self, descriptor: dict[str, Any], registry: Registry):
        super().__init__(descriptor)
        self.registry = registry

    def field_errors(self, schema: dict[str, Any], value: Any) -> list[str]:
        """Validate one field using the same keywords and definitions as the whole record."""
        return _schema_errors(value, schema, self.registry)


def _read_schema_document(path: Path) -> dict[str, Any]:
    try:
        document = ascii_handler.collect_data_from_file(file_name=path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load model schema document {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"Model schema document must be an object: {path}")
    return document


def _array_element_kind_error(value: Any, kind: str) -> str | None:
    """Return an error text if value is not the canonical name of an array element of a kind."""
    try:
        valid = names.validate_array_element_name(str(value)) == value
        valid = valid and names.get_array_element_kind(value) == kind
    except ValueError:
        valid = False
    return None if valid else f"{value!r} is not an array element of kind {kind!r}"


def _array_element_kind_keyword(_validator, kind, instance, _schema):
    """JSON Schema keyword ``array_element_kind``: strings must name array elements of a kind."""
    if isinstance(instance, str) and (message := _array_element_kind_error(instance, kind)):
        yield ValidationError(message)


def _quantity_range_keyword(_validator, bounds, instance, _schema):
    """Check a quantity or absolute distribution width in the declared reference unit."""
    if not isinstance(instance, dict):
        return
    value = instance.get("value", instance.get("sigma"))
    if not isinstance(value, int | float):
        return
    unit = bounds["unit"]
    source = instance.get("unit", unit)
    try:
        converted = u.Unit(source).to(unit, value)
    except (TypeError, ValueError) as exc:
        yield ValidationError(f"Cannot convert {source!r} to {unit}: {exc}")
        return
    if not math.isfinite(converted):
        yield ValidationError(f"Expected a finite quantity in {unit}")
        return
    lower = bounds.get("minimum", -math.inf)
    upper = bounds.get("maximum", math.inf)
    # Converting exact endpoints between units can shift them by a few floating-point steps.
    if converted < lower and not math.isclose(converted, lower, rel_tol=1e-15):
        yield ValidationError(f"{value} {source} is below the minimum of {lower} {unit}")
    if converted > upper and not math.isclose(converted, upper, rel_tol=1e-15):
        yield ValidationError(f"{value} {source} exceeds the maximum of {upper} {unit}")


_ModelSchemaValidator = validators.extend(
    Draft202012Validator,
    {
        "array_element_kind": _array_element_kind_keyword,
        "quantity_range": _quantity_range_keyword,
    },
)


def _registry_for(schema_root: Path) -> Registry:
    registry = Registry().with_resource(
        _STANDARD_SCHEMA_ID,
        Resource.from_contents(Draft202012Validator.META_SCHEMA),
    )
    definitions = _read_schema_document(schema_root / _DEFINITIONS_FILE)
    identifier = definitions.get("$id")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError(f"{_DEFINITIONS_FILE} must declare a non-empty $id")
    return registry.with_resource(identifier, Resource.from_contents(definitions))


def _schema_errors(instance: Any, schema_document: dict[str, Any], registry: Registry) -> list[str]:
    validator = _ModelSchemaValidator(schema_document, registry=registry)
    errors = sorted(
        validator.iter_errors(instance), key=lambda error: tuple(map(str, error.absolute_path))
    )
    messages = []
    for error in errors:
        location = ".".join(map(str, error.absolute_path)) or "$"
        messages.append(f"{location}: {error.message}")
    return messages


def _validate_part(
    part: Path, document: dict[str, Any], metaschema: dict[str, Any], registry: Registry
) -> None:
    """Validate a descriptor part against the JSON Schema standard and the part metaschema."""
    try:
        Draft202012Validator.check_schema(document)
    except SchemaError as exc:
        raise ValueError(f"Invalid descriptor part {part}: {exc.message}") from exc
    errors = _schema_errors(document, metaschema, registry)
    if errors:
        raise ValueError(f"Invalid descriptor part {part}: {'; '.join(errors)}")


def _registry_with_parts(descriptor_file: Path, registry: Registry, schema_root: Path) -> Registry:
    """Add the parts of a descriptor, so that it can reference them by relative path.

    Parts are ``<descriptor>/<name>.part.yml`` next to ``<descriptor>.schema.yml`` and are
    referenced as ``$ref: <descriptor>/<name>.part.yml``. Each part is validated.
    """
    parts_dir = descriptor_file.parent / descriptor_file.name.removesuffix(".schema.yml")
    if not parts_dir.is_dir():
        return registry
    part_metaschema = _read_schema_document(schema_root / _PART_METASCHEMA_FILE)
    for part in sorted(parts_dir.glob("*.part.yml")):
        document = _read_schema_document(part)
        _validate_part(part, document, part_metaschema, registry)
        registry = registry.with_resource(
            f"{parts_dir.name}/{part.name}",
            Resource.from_contents(document, default_specification=DRAFT202012),
        )
    return registry


def _part_references(schema: Any) -> set[str]:
    """Return all ``$ref`` values in a schema that refer to descriptor parts."""
    if isinstance(schema, list):
        return set().union(*(_part_references(item) for item in schema))
    if not isinstance(schema, dict):
        return set()
    references = set()
    for key, value in schema.items():
        if key == "$ref" and isinstance(value, str) and _PART_REFERENCE.match(value):
            references.add(value)
        else:
            references |= _part_references(value)
    return references


def _load_descriptors(
    descriptor_root: str | Path = MODEL_PARAMETER_SCHEMA_PATH,
    schema_root: str | Path = MODEL_SCHEMA_PATH,
) -> dict[str, dict[str, Any]]:
    """Load and validate parameter descriptors.

    Descriptors are read from ``descriptor_root`` (one file per parameter path); shared
    documents (metaschema, definitions) are read from ``schema_root``.
    """
    descriptors_dir = Path(descriptor_root)
    root = Path(schema_root)
    registry = _registry_for(root)
    metaschema = _read_schema_document(root / _PARAMETER_METASCHEMA_FILE)
    descriptor_files = sorted(descriptors_dir.rglob("*.schema.yml"))
    if not descriptor_files:
        raise FileNotFoundError(f"No parameter descriptors found under {descriptors_dir}")

    descriptors: dict[str, dict[str, Any]] = {}
    for path in descriptor_files:
        descriptor = _read_schema_document(path)
        relative = path.relative_to(descriptors_dir).as_posix()
        expected_parameter = relative.removesuffix(".schema.yml").replace("/", ".")
        parameter = descriptor.get("parameter")
        if parameter != expected_parameter:
            raise ValueError(
                f"Descriptor parameter path {parameter!r} does not match file path "
                f"{expected_parameter!r} in {path}"
            )
        errors = _schema_errors(descriptor, metaschema, registry)
        if errors:
            raise ValueError(f"Invalid parameter descriptor {parameter}: {'; '.join(errors)}")
        descriptor_registry = _registry_with_parts(path, registry, root)
        for reference in sorted(_part_references(descriptor["value_schema"])):
            if reference not in descriptor_registry:
                raise ValueError(
                    f"Invalid parameter descriptor {parameter}: missing descriptor part "
                    f"{reference!r} in {path}"
                )
        descriptors[parameter] = _LoadedDescriptor(descriptor, descriptor_registry)

    _validate_descriptor_references(descriptors)
    return descriptors


def _validate_descriptor_references(descriptors: dict[str, dict[str, Any]]) -> None:
    """Ensure applicability metadata refers to declared selectors and values."""
    for path, descriptor in descriptors.items():
        for selector_path, applicable_values in descriptor.get("applies_to", {}).items():
            selector = descriptors.get(selector_path)
            if selector is None or "selector" not in selector:
                raise ValueError(f"{path}: applies_to references unknown selector {selector_path}")
            declared = set(selector["selector"]["values"])
            unknown_values = set(applicable_values) - declared
            if unknown_values:
                raise ValueError(
                    f"{path}: applies_to has unknown values for {selector_path}: "
                    f"{sorted(unknown_values)}"
                )


def _validate_parameter_value(
    path: str,
    value: Any,
    descriptor: dict[str, Any],
    registry: Registry | None = None,
) -> None:
    """Validate one parameter value against its descriptor."""
    if value is None:
        if descriptor.get("optional") is True:
            return
        raise ValueError(f"{path}: null is not permitted for a required parameter")

    value_schema = descriptor["value_schema"]
    schema_registry = registry
    if schema_registry is None:
        schema_registry = getattr(descriptor, "registry", None)
    if schema_registry is None:
        schema_registry = Registry().with_resource(
            _STANDARD_SCHEMA_ID,
            Resource.from_contents(Draft202012Validator.META_SCHEMA),
        )
    errors = _schema_errors(value, value_schema, schema_registry)
    if errors:
        raise ValueError(f"{path}: invalid value: {'; '.join(errors)}")

    if path == "physics.cherenkov_photon_wavelength_range":
        lower, upper = (
            u.Quantity(value[key]["value"], value[key]["unit"]).to_value(u.nm)
            for key in ("minimum", "maximum")
        )
        if lower >= upper or math.isclose(lower, upper, rel_tol=1e-15):
            raise ValueError(f"{path}: minimum wavelength must be below maximum wavelength")


_DEFAULT_SELECTOR_FIELD = "selected"


def _selector_field(descriptor: dict[str, Any]) -> str:
    """Return the record field that holds the selected value of a selector parameter."""
    return descriptor["selector"].get("field", _DEFAULT_SELECTOR_FIELD)


def _selected_value(value: Any, field: str = _DEFAULT_SELECTOR_FIELD) -> Any:
    return value.get(field) if isinstance(value, dict) else None


def _explicit_selector_values(
    parameters: dict[str, Any],
    descriptors: dict[str, dict[str, Any]],
    selections: dict[str, Any] | None,
) -> dict[str, str]:
    selector_values = {}
    for selector_path, selector_value in (selections or {}).items():
        descriptor = descriptors.get(selector_path)
        if descriptor is None or "selector" not in descriptor:
            raise ValueError(f"{selector_path}: selection supplied for a non-selector parameter")
        selected = _selection_value(selector_value, _selector_field(descriptor))
        _validate_selection_available(
            selector_path, selected, descriptor, parameters.get(selector_path)
        )
        selector_values[selector_path] = selected
    return selector_values


def _selection_value(value: Any, field: str) -> Any:
    return _selected_value(value, field) if isinstance(value, dict) else value


def _validate_selection_available(
    path: str, selected: Any, descriptor: dict[str, Any], selector_parameter: Any
) -> None:
    if selected in descriptor["selector"]["values"]:
        return
    available = (
        selector_parameter.get("available") if isinstance(selector_parameter, dict) else None
    )
    if not isinstance(available, list) or selected not in available:
        raise ValueError(f"{path}: selected value {selected!r} is not available")


def _parameter_selector_value(
    path: str,
    value: Any,
    descriptor: dict[str, Any],
    selector_values: dict[str, str],
    require_selection: bool,
) -> str | None:
    selected = _selected_value(value, _selector_field(descriptor))
    if selected is None and isinstance(value, dict) and value.get("selection_required") is True:
        available = value["available"]
        selected = selector_values.get(path)
        if selected is None:
            if require_selection:
                raise ValueError(f"{path}: selector selection is required")
            return None
        if selected not in available:
            raise ValueError(f"{path}: selected value {selected!r} is not available")
    if selected not in descriptor["selector"]["values"]:
        raise ValueError(f"{path}: unsupported selector value {selected!r}")
    prior = selector_values.get(path)
    if prior is not None and prior != selected:
        raise ValueError(f"{path}: selection disagrees with selector parameter value")
    return selected


def _validate_parameter_applicability(
    parameters: dict[str, Any],
    descriptors: dict[str, dict[str, Any]],
    selector_values: dict[str, str],
    require_selection: bool,
) -> None:
    for path, value in parameters.items():
        if value is None:
            continue
        for selector_path, allowed_values in descriptors[path].get("applies_to", {}).items():
            _validate_one_applicability(
                path, selector_path, allowed_values, parameters, selector_values, require_selection
            )


def _validate_one_applicability(
    path: str,
    selector_path: str,
    allowed_values: list[str],
    parameters: dict[str, Any],
    selector_values: dict[str, str],
    require_selection: bool,
) -> None:
    selected = selector_values.get(selector_path)
    if selected is None:
        selector_record = parameters.get(selector_path)
        is_deferred = (
            isinstance(selector_record, dict) and selector_record.get("selection_required") is True
        )
        if is_deferred and not require_selection:
            return
        raise ValueError(f"{path}: selector value is required for {selector_path}")
    if selected not in allowed_values:
        raise ValueError(f"{path}: parameter does not apply when {selector_path}={selected!r}")


def _gain_channels(
    parameters: dict[str, Any],
    descriptors: dict[str, dict[str, Any]],
) -> set[str] | None:
    gain_path = "telescope.camera.signal_chain.gain_channels"
    if gain_path not in parameters:
        return None
    value = parameters[gain_path]
    if value is None:
        return None
    if gain_path not in descriptors:
        return None
    if isinstance(value, list):
        return set(value)
    return None


def _validate_gain_coverage(parameters: dict[str, Any], declared: set[str] | None) -> None:
    for path, value in parameters.items():
        if not path.startswith("telescope.camera.") or value is None:
            continue
        channels = value.get("channels") if isinstance(value, dict) else None
        if not isinstance(channels, dict):
            continue
        if declared is None:
            raise ValueError(f"{path}: gain_channels declaration is required")
        actual = set(channels)
        if actual != declared:
            missing = sorted(declared - actual)
            extra = sorted(actual - declared)
            raise ValueError(
                f"{path}: gain channels do not match declaration; missing {missing}, extra {extra}"
            )


def _validate_resolved_model(
    parameters: dict[str, Any],
    descriptors: dict[str, dict[str, Any]],
    *,
    selections: dict[str, Any] | None = None,
    require_selection: bool = False,
) -> None:
    """Validate parameter values, selectors, applicability, and gain coverage."""
    selector_values = _explicit_selector_values(parameters, descriptors, selections)

    for path, value in parameters.items():
        descriptor = descriptors.get(path)
        if descriptor is None:
            raise ValueError(f"Unknown model parameter path: {path}")
        _validate_parameter_value(path, value, descriptor)
        if "selector" in descriptor and value is not None:
            selected = _parameter_selector_value(
                path, value, descriptor, selector_values, require_selection
            )
            if selected is not None:
                selector_values[path] = selected

    _validate_parameter_applicability(parameters, descriptors, selector_values, require_selection)

    declared_channels = _gain_channels(parameters, descriptors)
    _validate_gain_coverage(parameters, declared_channels)


def _table_column_datatype(column) -> str:
    return _TABLE_DATATYPES.get(column.dtype.kind, column.dtype.kind)


def _table_column_unit(column) -> u.UnitBase:
    return u.dimensionless_unscaled if column.unit is None else column.unit


def _array_element_errors(name: str, column, kind: str) -> list[str]:
    """Return errors for column values that are not names of array elements of the given kind."""
    messages = (
        _array_element_kind_error(value, kind) for value in sorted({str(v) for v in column})
    )
    return [f"column {name!r} entry {message}" for message in messages if message]


def _column_range_errors(name: str, column, required: dict[str, Any]) -> list[str]:
    """Check declared physical bounds in the column's specified unit."""
    bounds = {"minimum", "maximum", "exclusiveMinimum"} & required.keys()
    if not bounds or column.dtype.kind not in "iuf":
        return []
    values = np.asarray(column)
    if np.ma.is_masked(column) or not np.isfinite(values).all():
        return [f"column {name!r} must contain finite values"]
    errors = []
    if "minimum" in bounds and np.any(values < required["minimum"]):
        errors.append(f"column {name!r} must be >= {required['minimum']}")
    if "maximum" in bounds and np.any(values > required["maximum"]):
        errors.append(f"column {name!r} must be <= {required['maximum']}")
    if "exclusiveMinimum" in bounds and np.any(values <= required["exclusiveMinimum"]):
        errors.append(f"column {name!r} must be > {required['exclusiveMinimum']}")
    return errors


def _table_column_errors(table: Table, required_columns: list[dict[str, Any]]) -> list[str]:
    errors = []
    for required in required_columns:
        name = required["name"]
        if name not in table.colnames:
            errors.append(f"missing column {name!r}")
            continue
        column = table[name]
        datatype = _table_column_datatype(column)
        if datatype != required["datatype"]:
            errors.append(
                f"column {name!r} has datatype {datatype}, expected {required['datatype']}"
            )
        expected_unit = (
            u.dimensionless_unscaled if required["unit"] is None else u.Unit(required["unit"])
        )
        if _table_column_unit(column) != expected_unit:
            errors.append(
                f"column {name!r} has unit {column.unit or 'dimensionless'}, "
                f"expected {required['unit'] or 'dimensionless'}"
            )
        errors.extend(_column_range_errors(name, column, required))
        if "array_element_kind" in required:
            errors.extend(_array_element_errors(name, column, required["array_element_kind"]))
    return errors


def _required_table_columns(descriptor: dict[str, Any], field: str) -> list[dict[str, Any]]:
    """Return the columns a table referenced at a dotted value field must provide."""
    if field == _TABLE_FIELD:
        return descriptor.get("table", {}).get("columns", [])
    return descriptor.get("tables", {}).get(field, {}).get("columns", [])


def validate_table_columns(
    path: str, table_file: str | Path, descriptor: dict[str, Any], field: str = _TABLE_FIELD
) -> None:
    """Validate that an ECSV table provides the columns declared by its descriptor.

    The table is the reference at ``field`` (dotted path below the record value; ``table``
    for a top-level reference, ``<field>.table`` entries of ``tables`` for nested ones).
    Columns required by the descriptor must be present with matching datatype and unit.
    Additional columns are permitted.
    """
    required_columns = _required_table_columns(descriptor, field)
    if not required_columns:
        return
    try:
        table = Table.read(table_file, format="ascii.ecsv")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read table {table_file}: {exc}") from exc
    errors = _table_column_errors(table, required_columns)
    if errors:
        raise ValueError(f"{path}: table {table_file} invalid: {'; '.join(errors)}")


@functools.cache
def all_descriptors() -> dict[str, dict[str, Any]]:
    """Return the packaged parameter descriptors, keyed by dotted parameter path."""
    return _load_descriptors()


def get_descriptor(path: str) -> dict[str, Any]:
    """Return the descriptor of a parameter path.

    Raises
    ------
    KeyError
        If no descriptor exists for the path.
    """
    try:
        return all_descriptors()[path]
    except KeyError as exc:
        raise KeyError(f"Unknown model parameter path: {path}") from exc


def get_descriptor_file(path: str) -> Path:
    """Return the descriptor file of a parameter path.

    Raises
    ------
    FileNotFoundError
        If no descriptor file exists for the path.
    """
    descriptor_file = MODEL_PARAMETER_SCHEMA_PATH / f"{path.replace('.', '/')}.schema.yml"
    if not descriptor_file.is_file():
        raise FileNotFoundError(f"No model parameter descriptor for {path}: {descriptor_file}")
    return descriptor_file


def validate_table(path: str, table: Table, field: str = _TABLE_FIELD) -> None:
    """Validate that a table provides the columns declared for a field of a parameter path.

    ``field`` is the dotted path of the table reference below the record value (``table`` by
    default).
    """
    errors = _table_column_errors(table, _required_table_columns(get_descriptor(path), field))
    if errors:
        raise ValueError(f"{path}: table invalid: {'; '.join(errors)}")


@functools.cache
def _envelope_validator(schema_file: str) -> Draft202012Validator:
    """Return the validator of a shared envelope schema in ``schemas/model/`` (cached)."""
    return Draft202012Validator(_read_schema_document(Path(MODEL_SCHEMA_PATH) / schema_file))


def validate_envelope(instance: Any, schema_file: str) -> None:
    """Validate a record or bundle file against its envelope schema.

    Parameters
    ----------
    instance : dict
        Content of a parameter record (``record.schema.yml``) or of a resolved bundle
        ``model.json`` (``resolved_bundle.schema.yml``).
    schema_file : str
        File name of the envelope schema in ``schemas/model/``.

    Raises
    ------
    ValueError
        If the instance does not match the schema.
    """
    errors = sorted(
        _envelope_validator(schema_file).iter_errors(instance),
        key=lambda error: tuple(map(str, error.absolute_path)),
    )
    if errors:
        raise ValueError(
            "; ".join(
                f"{'.'.join(map(str, error.absolute_path)) or '$'}: {error.message}"
                for error in errors
            )
        )


def validate_value(path: str, value: Any) -> None:
    """Validate a parameter value against the descriptor of its path."""
    _validate_parameter_value(path, value, get_descriptor(path))


def validate_resolved_model(parameters: dict[str, Any]) -> None:
    """Validate the resolved values ``{path: value}`` of one element (incl. applicability)."""
    _validate_resolved_model(parameters, all_descriptors())
