"""sim_telarray metadata: CTAO FITS metadata builder and meta-parameter registry validation."""

import re
import uuid
from functools import cache

import astropy.units as u
from astropy.time import Time

from simtools import version
from simtools.constants import (
    SIM_TELARRAY_META_PARAMETER_METASCHEMA,
    SIM_TELARRAY_META_PARAMETER_REGISTRY,
)
from simtools.data_model import schema
from simtools.data_model.metadata_model import CTAO_PRODUCT_MODEL_VERSION
from simtools.runtime import dependencies
from simtools.sim_events.simtel_io_metadata import normalize_sim_telarray_metadata
from simtools.utils.primary_particle import PrimaryParticle

PRODUCT_MODEL_VERSION = CTAO_PRODUCT_MODEL_VERSION
NSB_SCALING_PATH = "conditions.night_sky.scaling"
_EMAIL_MAX_LENGTH = 254
_EMAIL_LABEL_MAX_LENGTH = 63
META_PARAMETER_SOURCE_TYPES = ("all", "generated", "model_parameter", "ctao_datamodel")
# sources whose scope and values are fully described by the registry
_REGISTRY_DEFINED_SOURCE_TYPES = {"generated", "ctao_datamodel"}
_SOFTWARE_VERSION_KEYWORDS = {"SIMTELVER", "CORSIKAVER"}
_REGISTRY_SAMPLE_ARGS = {
    "site": "North",
    "primary": "gamma",
    "zenith_angle": 0.0,
    "azimuth_angle": 0.0,
    "ha": 0.0,
    "dec": 0.0,
    "label": "simtools-registry",
    "activity_id": "12345678-1234-5678-1234-567812345678",
    "application_label": "simulate_prod",
    "user_name": "registry",
    "user_organization": "registry",
    "user_email": "registry@example.org",
    "simtel_version": "0.0.0",
    "corsika_version": "0.0.0",
}


def get_ctao_simtel_metadata(args, site_model=None, created=None, calibration=False, context=None):
    """
    Build CTAO metadata for a sim_telarray configuration.

    Parameters
    ----------
    args : dict
        Resolved simulation arguments.
    site_model : ModelParameter, optional
        Site model providing the NSB scaling factor when ``args`` does not override it.
    created : astropy.time.Time, optional
        Timestamp used for the product creation and activity start fields.
    calibration : bool, optional
        Build metadata for calibration (light source) runs without a primary particle.
        Air-shower specific keywords are then omitted and the site defaults to the site model.
    context : RunContext, optional
        Run context; if given, its sim_telarray and CORSIKA versions are added.

    Returns
    -------
    dict
        FITS keywords and serialized values ready for sim_telarray ``metaparam`` lines.
        Keywords without a known value (e.g. contact information not provided) are omitted.
    """
    if context is not None:
        args = {**args, **get_software_versions(context)}
    site = _get_site(args, site_model, calibration)
    if not calibration and not args.get("primary"):
        raise ValueError("A primary particle is required for CTAO sim_telarray metadata.")

    created = Time.now() if created is None else created
    activity_id = str(
        uuid.UUID(str(args["activity_id"])) if args.get("activity_id") else uuid.uuid4()
    )
    production_id = args.get("production_id") or args.get("label") or "simulate_prod"
    if calibration:
        title, datatype = "Simulated CTAO calibration events", "CalibrationSim"
        # SIMNSB belongs to a CTAO simulation grid node, which requires shower angles.
        content = {"CALNSB": _get_nsb_factor(args, site_model)}
    else:
        title, datatype = "Simulated CTAO air-shower events", "AirShowerSim"
        content = _get_shower_metadata(args, site_model)
    metadata = {
        "CTAOMETA": PRODUCT_MODEL_VERSION,
        "TITLE": title,
        "DATALEVL": "SIM",
        "DATADIV": "Event",
        "DATAASSO": "Telescope" if calibration and args.get("telescope") else "Array",
        "DATATYPE": datatype,
        "DATAID": str(uuid.uuid4()),
        "TELESCOP": "Simulated-CTAO",
        "INSTRUME": f"CTAO-{site}",
        "LICENSE": "CC-BY-SA-4.0",
        "LICENURL": "https://creativecommons.org/licenses/by-sa/4.0/",
        "MODEL": "ctao",
        "MODELVER": PRODUCT_MODEL_VERSION,
        "MODELURL": "https://www.ctao.org/",
        "CREATED": _format_time(created),
        "AUTHOR": args.get("user_name"),
        "ORIGIN": args.get("user_organization"),
        "EMAIL": _get_email(args),
        "ACTPROC": "simulation",
        "ACTIVITY": args.get("application_label") or "simulate_prod",
        "ACTID": activity_id,
        "ACTSTART": _format_time(created),
        "SOFTWARE": "simtools",
        "SOFTVER": version.__version__,
        "SOFTURL": "https://github.com/gammasim/simtools",
        "SIMTELVER": args.get("simtel_version"),
        "CORSIKAVER": args.get("corsika_version"),
        "ACTCONF": production_id,
        "SIMPROD": production_id,
        **content,
    }
    return {key: value for key, value in metadata.items() if value is not None}


def _get_site(args, site_model, calibration):
    """Return the validated site for the simulation."""
    site = args.get("site") or (site_model.site if calibration and site_model else None)
    if site not in ("North", "South"):
        raise ValueError(f"Unsupported CTAO site for sim_telarray metadata: {site!r}")
    return site


def _get_shower_metadata(args, site_model):
    """Build the air-shower-specific metadata fields."""
    primary = PrimaryParticle(args.get("primary_id_type") or "common_name", args["primary"])
    return {
        "PDGID": int(primary.pdg_id),
        "MSNGR": _get_messenger(primary),
        "SIMZEN": _get_angle_degrees(args, "zenith_angle", required=True),
        "SIMAZ": _get_angle_degrees(args, "azimuth_angle", required=True),
        "SIMHA": _get_angle_degrees(args, "ha"),
        "SIMDEC": _get_angle_degrees(args, "dec"),
        "SIMNSB": _get_nsb_factor(args, site_model),
    }


def get_software_versions(context=None):
    """Return the known sim_telarray and CORSIKA versions (``simtel_version``, ...)."""
    try:
        build_options = dependencies.get_build_options(context=context)
    except FileNotFoundError, TypeError:
        return {}
    versions = {
        "simtel_version": build_options.get("simtel_tag"),
        "corsika_version": build_options.get("corsika_build_id"),
    }
    return {key: str(value) for key, value in versions.items() if value is not None}


def _get_email(args):
    """Return the contact email (None if unset); raise for a malformed address."""
    email = args.get("user_email")
    if email is None:
        return None
    if not _is_valid_email(email):
        raise ValueError(f"Invalid contact email for CTAO sim_telarray metadata: {email!r}")
    return email


def _is_valid_email(email):
    """Check an address against the local-part, domain-label and length rules of the data model."""
    if not isinstance(email, str) or len(email) > _EMAIL_MAX_LENGTH:
        return False
    if any(character.isspace() for character in email):
        return False
    local, separator, domain = email.partition("@")
    return bool(separator) and _is_valid_email_local_part(local) and _is_valid_email_domain(domain)


def _is_valid_email_local_part(local):
    """Check the local part: non-empty, no leading, trailing or consecutive dots."""
    return (
        bool(local) and not local.startswith(".") and not local.endswith(".") and ".." not in local
    )


def _is_valid_email_domain(domain):
    """Check the domain: at least two valid labels and a non-numeric top-level label."""
    labels = domain.split(".")
    return (
        len(labels) > 1
        and all(_is_valid_email_label(label) for label in labels)
        and not labels[-1].isdigit()
    )


def _is_valid_email_label(label):
    """Check a domain label: 1-63 alphanumeric or hyphen characters, no edge hyphens."""
    return (
        0 < len(label) <= _EMAIL_LABEL_MAX_LENGTH
        and not label.startswith("-")
        and not label.endswith("-")
        and all(character.isalnum() or character == "-" for character in label)
    )


def _format_time(time):
    """Return a UTC ISO timestamp with nanosecond precision."""
    return Time(time, precision=9).utc.isot


@cache
def get_ctao_metadata_registry():
    """Build validator definitions from the CTAO FITS keywords written by simtools."""
    metadata = get_ctao_simtel_metadata(
        _REGISTRY_SAMPLE_ARGS, created=Time("2000-01-01T00:00:00", scale="utc")
    )
    return {
        keyword.lower(): {
            "name": keyword.lower(),
            "scope": "global",
            "mode": "set",
            "source_type": (
                "generated" if keyword in _SOFTWARE_VERSION_KEYWORDS else "ctao_datamodel"
            ),
            "value_schema": {"kind": "scalar", "data_type": _get_value_type(value)},
        }
        for keyword, value in metadata.items()
    }


def _get_value_type(value):
    """Infer a sim_telarray scalar type from a CTAO FITS card value."""
    for python_type, name in ((bool, "boolean"), (int, "integer"), (float, "number")):
        if isinstance(value, python_type):
            return name
    return "string"


def _get_messenger(primary):
    """Map a primary particle to the CTAO messenger vocabulary."""
    if primary.name in ("electron", "proton"):
        return primary.name
    if primary.name == "gamma":
        return "photon"
    return f"pdgid{'+' if primary.pdg_id > 0 else '-'}{abs(primary.pdg_id)}"


def _get_angle(args, name, required=False):
    """Return an angle in degrees as a quantity; plain numbers are taken as degrees."""
    value = args.get(name)
    if value is None:
        if required:
            raise ValueError(f"Missing required angle '{name}' for CTAO sim_telarray metadata.")
        return None
    return value.to(u.deg) if hasattr(value, "to") else float(value) * u.deg


def _get_angle_degrees(args, name, required=False):
    """Return an angle in degrees as a float, or None if it is optional and missing."""
    angle = _get_angle(args, name, required=required)
    return None if angle is None else float(angle.value)


def _get_nsb_factor(args, site_model):
    """Return the dimensionless NSB scaling factor (sim_telarray default: 1.0)."""
    factor = args.get("nsb_scaling_factor")
    if factor is None and site_model is not None and site_model.has(NSB_SCALING_PATH):
        factor = site_model.value(NSB_SCALING_PATH)["value"]
    return 1.0 if factor is None else float(factor)


# --- meta-parameter registry and validation ---------------------------------------------


def get_meta_parameter_registry(schema_version=None, validate=True, source_type="all"):
    """
    Return the expanded sim_telarray meta-parameter registry.

    Parameters
    ----------
    schema_version : str, optional
        Version of the registry schema to load.
    validate : bool, optional
        Whether to validate the loaded registry against the metaschema.
    source_type : str, optional
        Metadata source filter: ``all``, ``generated``, ``model_parameter``, or
        ``ctao_datamodel``.
    """
    registry_source = schema.load_schema(
        SIM_TELARRAY_META_PARAMETER_REGISTRY, schema_version=schema_version or "latest"
    )
    if validate:
        schema.validate_dict_using_schema(
            registry_source,
            schema_file=SIM_TELARRAY_META_PARAMETER_METASCHEMA,
            offline=True,
            ignore_software_version=True,
        )
    if source_type not in META_PARAMETER_SOURCE_TYPES:
        raise ValueError(f"Unsupported source type: {source_type}")
    registry = _build_meta_parameter_registry(registry_source)
    if source_type == "all":
        return registry
    return {
        **registry,
        "meta_parameters": {
            name: definition
            for name, definition in registry["meta_parameters"].items()
            if definition["source_type"] == source_type
        },
    }


def validate_metadata(meta_parameters):
    """
    Validate emitted sim_telarray metadata lines against the registry.

    Parameters
    ----------
    meta_parameters : list of str
        Emitted sim_telarray metadata lines.
    """
    registry = get_meta_parameter_registry(validate=False)["meta_parameters"]
    for line in meta_parameters:
        parsed = _parse_metadata_line(line)
        definition = registry.get(parsed["name"])
        if definition is None:
            raise KeyError(f"Unknown sim_telarray metadata key emitted by writer: {parsed['name']}")
        if definition["mode"] != parsed["mode"]:
            raise ValueError(
                f"sim_telarray metadata mode mismatch for {parsed['name']}: "
                f"{parsed['mode']} != {definition['mode']}"
            )
        if (
            parsed["scope"] is not None
            and definition["source_type"] in _REGISTRY_DEFINED_SOURCE_TYPES
            and definition["scope"] != parsed["scope"]
        ):
            raise ValueError(
                f"sim_telarray metadata scope mismatch for {parsed['name']}: "
                f"{parsed['scope']} != {definition['scope']}"
            )
        if parsed["value"] is None:
            if definition["mode"] in {"set", "assign"}:
                raise ValueError(
                    f"sim_telarray metadata value missing for required key {parsed['name']}"
                )
            continue
        _validate_metadata_value(parsed["name"], parsed["value"], definition["value_schema"])


def validate_metadata_values(metadata):
    """
    Validate known decoded sim_telarray metadata values against the registry.

    Parameters
    ----------
    metadata : dict
        Decoded sim_telarray metadata values, keyed by emitted name.
    """
    registry = get_meta_parameter_registry(validate=False)["meta_parameters"]
    for name, value in normalize_sim_telarray_metadata(metadata).items():
        definition = registry.get(name)
        if (
            definition is None
            or value is None
            or definition["source_type"] not in _REGISTRY_DEFINED_SOURCE_TYPES
            or definition["mode"] == "add"
        ):
            continue
        _validate_metadata_value(name, str(value), definition["value_schema"])


def _parse_metadata_line(line):
    """Parse one emitted sim_telarray metadata line (``metaparam`` or ``name = value``)."""
    parts = line.split(maxsplit=3)
    if len(parts) == 4 and parts[0] == "metaparam":
        scope, mode = parts[1], parts[2]
        name, separator, value = parts[3].partition("=")
        if (
            scope not in ("global", "telescope")
            or mode not in ("add", "set")
            or not name.strip()
            or any(char.isspace() for char in name.strip())
        ):
            raise ValueError(f"Unsupported sim_telarray metadata line: {line}")
        return {
            "scope": scope,
            "mode": mode,
            "name": name.strip().lower(),
            "value": value.strip() if separator else None,
        }

    name, separator, value = line.partition("=")
    if separator and name.strip().replace("_", "").isalnum():
        return {
            "scope": None,
            "mode": "assign",
            "name": name.strip().lower(),
            "value": value.strip(),
        }

    raise ValueError(f"Unsupported sim_telarray metadata line: {line}")


def _build_meta_parameter_registry(registry_source):
    """Build expanded sim_telarray meta_parameter registry from source overlays."""
    meta_parameters = {
        name: {"name": name, "source_type": "generated", **definition}
        for name, definition in registry_source.get("generated_meta_parameters", {}).items()
    }
    for source_name, model_schema in _sim_telarray_schemas().items():
        try:
            emitted_name, _ = _get_emitted_name_and_mode(model_schema)
        except KeyError:
            continue
        if emitted_name not in meta_parameters:
            definition = _build_model_parameter_definition(source_name)
            meta_parameters[definition["name"]] = definition
    meta_parameters.update(get_ctao_metadata_registry())
    return {
        **{
            key: value
            for key, value in registry_source.items()
            if key != "generated_meta_parameters"
        },
        "meta_parameters": meta_parameters,
    }


def _build_model_parameter_definition(source_name):
    """Build one sim_telarray meta_parameter definition from a model parameter schema."""
    model_schema = schema.get_model_parameter_schema(source_name)
    emitted_name, mode = _get_emitted_name_and_mode(model_schema)
    scope = "global" if model_schema.get("instrument", {}).get("class") == "Site" else "telescope"
    definition = {
        "name": emitted_name,
        "scope": scope,
        "mode": mode,
        "source_type": "model_parameter",
        "value_schema": (
            _get_software_definition(model_schema).get("output_value_schema")
            or _derive_value_schema(model_schema)
        ),
    }
    if model_schema.get("description"):
        definition["description"] = " ".join(model_schema["description"].split())
    return definition


@cache
def _sim_telarray_schemas():
    """Return the latest sim_telarray parameter schemas by parameter name."""
    parameter_names, schema_files = schema.get_model_parameter_schema_files()
    return {
        name: schema.load_schema(schema_file, "latest")
        for name, schema_file in zip(parameter_names, schema_files)
    }


def get_config_name(parameter_name):
    """
    Return the sim_telarray configuration name of a sim_telarray parameter.

    Parameters
    ----------
    parameter_name: str
        sim_telarray parameter name (as used in the sim_telarray parameter schemas).

    Returns
    -------
    str or None
        Name written to the sim_telarray configuration file, or None if the parameter has no
        sim_telarray mapping.
    """
    software = _find_software_definition(_sim_telarray_schemas()[parameter_name])
    if software is None:
        return None
    return software.get("internal_parameter_name", parameter_name)


def get_meta_parameter_mode(parameter_name):
    """
    Return the sim_telarray metadata mode (add, set) of a sim_telarray parameter.

    Parameters
    ----------
    parameter_name: str
        sim_telarray parameter name (as used in the sim_telarray parameter schemas).

    Returns
    -------
    str or None
        Metadata mode, or None if the parameter has no sim_telarray mapping or mode.
    """
    software = _find_software_definition(_sim_telarray_schemas()[parameter_name])
    return None if software is None else software.get("meta_parameter_mode")


def _find_software_definition(model_schema):
    """Return the sim_telarray simulation_software definition of a schema, or None."""
    for software in model_schema.get("simulation_software", []):
        if software.get("name") == "sim_telarray":
            return software
    return None


def _get_software_definition(model_schema):
    """Return the sim_telarray simulation_software definition for a model schema."""
    software = _find_software_definition(model_schema)
    if software is None:
        raise KeyError(f"Model parameter without sim_telarray mapping: {model_schema['name']}")
    return software


def _get_emitted_name_and_mode(model_schema):
    """Return emitted sim_telarray metadata name and metadata mode."""
    software = _get_software_definition(model_schema)
    mode = software.get("meta_parameter_mode")
    if mode is None:
        raise KeyError(f"Model parameter without meta parameter mode: {model_schema['name']}")
    return software.get("internal_parameter_name", model_schema["name"]), mode


def _derive_value_schema(model_schema):
    """Infer value schema from model parameter schema structure."""
    data = model_schema.get("data", [])
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or len(data) == 0:
        return {"kind": "scalar", "data_type": "string"}

    if len(data) > 1 and all(_is_numeric_type(entry.get("type")) for entry in data):
        return {"kind": "fixed_numeric_tuple", "item_type": "number", "length": len(data)}

    datum = data[0]
    data_type = datum.get("type")
    if data_type == "file":
        value_schema = {"kind": "file_name"}
        if datum.get("default") is None:
            value_schema["allow_none_literal"] = True
        return value_schema
    if _is_integer_type(data_type):
        return {"kind": "scalar", "data_type": "integer"}
    if _is_numeric_type(data_type):
        return {"kind": "scalar", "data_type": "number"}
    return {"kind": "scalar", "data_type": "boolean" if data_type == "boolean" else "string"}


def _is_integer_type(data_type):
    """Check whether a schema data type is integer-like."""
    return data_type in {"int", "int64", "uint", "uint32", "uint64"}


def _is_numeric_type(data_type):
    """Check whether a schema data type is numeric-like."""
    return _is_integer_type(data_type) or data_type in {"double", "float64", "float32"}


def _validate_metadata_value(name, value, value_schema):
    """Validate one emitted metadata value against its value schema."""
    kind = value_schema["kind"]
    if kind == "scalar":
        _validate_scalar_value(name, value, value_schema["data_type"], value_schema)
    elif kind == "file_name":
        _validate_file_name_value(name, value, value_schema)
    elif kind == "fixed_numeric_tuple":
        _validate_numeric_tuple(name, value, value_schema["length"])
    elif kind == "sim_telarray_key_value_string":
        if not re.fullmatch(value_schema["regex"], value):
            raise ValueError(f"sim_telarray metadata value for {name} does not match regex")
    else:
        raise ValueError(f"Unsupported value schema kind for {name}: {kind}")


def _validate_file_name_value(name, value, value_schema):
    """Validate a file-like metadata value."""
    if value_schema.get("allow_none_literal") and value == "none":
        return
    if value == "" and not value_schema.get("allow_empty", False):
        raise ValueError(f"Empty file-like metadata value for {name}")


def _validate_numeric_tuple(name, value, length):
    """Validate a whitespace-separated tuple of numbers of fixed length."""
    parts = value.split()
    if len(parts) != length:
        raise ValueError(
            f"sim_telarray metadata tuple length mismatch for {name}: {len(parts)} != {length}"
        )
    for part in parts:
        float(part)


def _validate_scalar_value(name, value, data_type, value_schema):
    """Validate one scalar metadata value against its sim_telarray data type."""
    if data_type == "string":
        if value == "" and not value_schema.get("allow_empty", False):
            raise ValueError(f"Empty string metadata value for {name}")
    elif data_type == "integer":
        int(value)
    elif data_type == "number":
        float(value)
    elif data_type == "boolean":
        if value not in ("0", "1", "true", "false", "True", "False"):
            raise ValueError(f"Invalid boolean metadata value for {name}: {value}")
    else:
        raise ValueError(f"Unsupported scalar metadata data type for {name}: {data_type}")
