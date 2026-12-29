"""Build and validate production definitions from resolved application options."""

from simtools.chain.chain_spec import parse_chain
from simtools.constants import SCHEMA_PATH
from simtools.data_model import schema

_DEFINITION_SCHEMA = SCHEMA_PATH / "production_definition.schema.yml"
_SCHEMA_NAME = "production_definition"
_SCHEMA_VERSION = "2.0.0"


def production_definition_from_arguments(args_dict):
    """Create validated production data from resolved grid application arguments."""
    stages = list(parse_chain(args_dict["simulation_software"]).stages)
    definition = {
        "schema_name": _SCHEMA_NAME,
        "schema_version": _SCHEMA_VERSION,
        "axes": args_dict.get("axis") or [],
        "limits_lookup": {
            "file": (
                str(args_dict["corsika_limits"])
                if args_dict.get("corsika_limits") is not None
                else None
            ),
            "interpolation": "point",
        },
        "run_number_allocation": {
            "offset": int(args_dict.get("run_number_offset", 0)),
            "runs": args_dict.get("number_of_runs"),
        },
        "job_sizes": {
            "showers_per_run": args_dict.get("showers_per_run"),
            "showers_per_grid_point": args_dict.get("showers_per_grid_point"),
            "max_showers_per_run": args_dict.get("max_showers_per_run"),
        },
        "simulation_stages": stages,
    }
    schema_definition = schema.load_schema(_DEFINITION_SCHEMA, _SCHEMA_VERSION)
    return schema.validate_dict_using_schema(
        definition,
        json_schema=schema_definition,
        offline=True,
    )
