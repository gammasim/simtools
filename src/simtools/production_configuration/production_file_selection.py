"""Discover, filter, group, and validate production metadata manifests."""

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from math import isclose
from pathlib import Path

import astropy.units as u

from simtools.chain.chain_spec import parse_chain
from simtools.chain.stages import get_stage_class, stage_role
from simtools.constants import SCHEMA_PATH
from simtools.data_model import schema
from simtools.io import ascii_handler
from simtools.io.file_type import product_suffixes
from simtools.production_configuration.jobs_io import read_job_grid
from simtools.runtime import software_catalog
from simtools.sim_events.simtel_io_metadata import read_sim_telarray_metadata

_logger = logging.getLogger(__name__)

SIMULATE_PROD_JOB_METADATA = "simulate_prod_job_metadata.yml"

_RUN_NUMBER_PATTERN = re.compile(r"(?:^|_)run0*(\d+)(?:_|\.|$)")
_FILE_TYPE_PRODUCTS = {
    "reduced_event_data": "production_reduced_event_data",
    "sim_telarray": "production_sim_telarray",
    "eventio": "production_eventio",
    "sim_telarray_log": "production_sim_telarray_log",
    "sim_telarray_histogram": "production_sim_telarray_histogram",
    "corsika": "production_corsika",
    "corsika_log": "production_corsika_log",
    "trigger_histograms": "trigger_histograms",
}
_FILE_TYPE_SUFFIXES = {
    file_type: product_suffixes(product_id) for file_type, product_id in _FILE_TYPE_PRODUCTS.items()
}
_MANIFEST_SCHEMAS = {
    "simulate_prod_job": "simulate_prod_job_metadata.schema.yml",
    "trigger_histograms": "trigger_histograms_metadata.schema.yml",
}
_GROUPING_EXCLUDE_KEYS = frozenset(
    """run_number random_seed corsika_seeds simulation_seed instrument_seed
    random_instrument_instances sim_telarray_seed_file event_number_first_shower
    correct_for_b_field_alignment output_path grid_output_path
    sim_telarray_seed sim_telarray_instrument_seed sim_telarray_random_instrument_instances
    """.split()
)  # The last three keys belong to manifests written before the seed arguments were renamed.
_SIMTEL_METADATA_MANIFEST_KEYS = {
    "primary": ("primary", "primary_particle", "particle"),
    "azimuth_angle": ("simaz", "azimuth_angle", "azimuth"),
    "zenith_angle": ("zenith", "zenith_angle"),
    "energy_min": ("energy_min",),
    "energy_max": ("energy_max",),
    "view_cone_min": ("viewcone_min", "view_cone_min"),
    "view_cone_max": ("viewcone_max", "view_cone_max"),
    "core_scatter_max": ("core_scatter_max",),
}


@dataclass(frozen=True)
class ProductionManifest:
    """A loaded production metadata manifest and its file path."""

    path: Path
    data: dict

    @property
    def directory(self):
        """Return the manifest parent directory."""
        return self.path.parent

    @property
    def run_number(self):
        """Return the run number recorded in this manifest."""
        return int(self.data.get("configuration", {})["run_number"])


@dataclass
class ProductionFileGroup:
    """Selected production files sharing one simulation configuration."""

    configuration: dict
    run_numbers: list[int] = field(default_factory=list)
    file_paths: list[Path] = field(default_factory=list)
    missing_run_numbers: list[int] = field(default_factory=list)
    duplicate_run_numbers: list[int] = field(default_factory=list)
    files_by_run_number: dict[int, list[Path]] = field(default_factory=dict, repr=False)


def get_manifest_schema_metadata(product_type):
    """Return the current schema name and version for a manifest product type."""
    schema_file = _MANIFEST_SCHEMAS.get(product_type)
    if schema_file is None:
        raise ValueError(f"Unknown production manifest product type: {product_type}")
    definition = schema.load_schema(SCHEMA_PATH / schema_file, "latest")
    return {
        "schema_name": str(definition["schema_name"]).removesuffix(".schema"),
        "schema_version": str(definition["schema_version"]),
    }


def find_manifests(production_path, manifest_name=SIMULATE_PROD_JOB_METADATA):
    """Return sorted production metadata manifests below a directory."""
    if not Path(production_path).is_dir():
        raise FileNotFoundError(f"Production path not found: {production_path}")
    return sorted(path for path in Path(production_path).rglob(manifest_name) if path.is_file())


def load_manifest(manifest_path):
    """Load and validate one production manifest YAML file."""
    manifest_path = Path(manifest_path)
    data = ascii_handler.collect_data_from_file(manifest_path)
    _validate_manifest_structure(data, manifest_path)
    return ProductionManifest(path=manifest_path, data=data)


def discover_manifests(production_path, manifest_name=SIMULATE_PROD_JOB_METADATA):
    """Load all production metadata manifests below a directory."""
    return [load_manifest(path) for path in find_manifests(production_path, manifest_name)]


def discover_product_manifests(production_path, product_type, manifest_pattern="*.yml"):
    """Load all manifests of one product type below a directory."""
    production_path = Path(production_path)
    if not production_path.is_dir():
        raise FileNotFoundError(f"Production path not found: {production_path}")
    manifests = []
    for path in sorted(production_path.rglob(manifest_pattern)):
        data = ascii_handler.collect_data_from_file(path)
        if not isinstance(data, dict) or data.get("product_type") != product_type:
            continue
        _validate_manifest_structure(data, path)
        manifests.append(ProductionManifest(path=path, data=data))
    return manifests


def select_file_groups(
    production_path,
    selections=None,
    file_type="reduced_event_data",
    require_complete_runs=False,
    manifest_name=SIMULATE_PROD_JOB_METADATA,
    job_grid_file=None,
):
    """
    Discover manifests, filter jobs, and group selected files by configuration.

    Parameters
    ----------
    production_path : str or Path
        Directory containing the job output directories.
    selections : list[str], optional
        Selection expressions (KEY=VALUE).
    file_type : str or tuple of str, optional
        Manifest file type to select. For several acceptable types, the first type listed by
        all selected jobs is used.
    require_complete_runs : bool, optional
        Raise if runs of the job grid are missing. Requires ``job_grid_file``.
    manifest_name : str, optional
        File name of the job manifests.
    job_grid_file : str or Path, optional
        Job grid of the production. Without it, only gaps between the first and last run
        of each group are found.

    Returns
    -------
    dict
        Number of manifests, matching jobs and groups, the groups, and the grid points
        with missing runs but no selected output (None without job grid: not checked).
    """
    if require_complete_runs and not job_grid_file:
        raise ValueError(
            "Checking for complete runs requires the job grid of the production ('job_grid_file')."
        )
    manifests = discover_manifests(production_path, manifest_name=manifest_name)
    selected = filter_manifests(manifests, selections or [])
    groups = group_selected_files(selected, file_type=file_type)
    missing_grid_points = None
    if job_grid_file:
        missing_grid_points = _find_missing_runs(groups, manifests, selections or [], job_grid_file)
    else:
        _logger.info(
            "No job grid given: missing runs are found only between the first and last run "
            "of each configuration group."
        )
    result = {
        "metadata_files_read": len(manifests),
        "matching_jobs": len(selected),
        "configuration_groups": len(groups),
        "groups": groups,
        "missing_grid_points": missing_grid_points,
    }
    if require_complete_runs:
        reject_missing_runs(result)
    return result


def reject_missing_runs(selection_result):
    """Raise if a file selection has missing runs or grid points without selected output."""
    missing = {
        "Missing run numbers in selected production groups": [
            group.missing_run_numbers
            for group in selection_result["groups"]
            if group.missing_run_numbers
        ],
        "Missing run numbers of grid points without selected output": [
            point["run_numbers"] for point in selection_result["missing_grid_points"] or []
        ],
    }
    messages = [
        f"{text}: " + "; ".join(",".join(map(str, runs)) for runs in run_lists)
        for text, run_lists in missing.items()
        if run_lists
    ]
    if messages:
        raise ValueError(". ".join(messages))


def _find_missing_runs(groups, manifests, selections, job_grid_file):
    """
    Compare the runs found with the job grid and set the missing runs of each group.

    Returns
    -------
    list[dict]
        Configuration and missing run numbers of grid points without selected output.
    """
    grid_points = _read_grid_points(job_grid_file)
    found = [manifest.run_number for manifest in manifests]
    _validate_runs_belong_to_grid(found, grid_points, job_grid_file)
    _validate_run_configurations(manifests, grid_points, job_grid_file)
    found = set(found)
    parsed = [_parse_selection(selection) for selection in selections]
    for group in groups:
        group.missing_run_numbers = []

    missing_grid_points = []
    for configuration, run_numbers in grid_points:
        missing = [
            run
            for run in run_numbers
            if run not in found
            and all(
                _grid_run_may_match(configuration | {"run_number": run}, key, expected)
                for key, expected in parsed
            )
        ]
        if not missing:
            continue
        point_groups = [
            group for group in groups if not set(group.run_numbers).isdisjoint(run_numbers)
        ]
        if not point_groups:
            missing_grid_points.append({"configuration": configuration, "run_numbers": missing})
        for group in point_groups:
            group.missing_run_numbers = sorted({*group.missing_run_numbers, *missing})
    return missing_grid_points


def _read_grid_points(job_grid_file):
    """Return the configuration and planned run numbers of each job-grid point."""
    rows, metadata = read_job_grid(job_grid_file)
    fixed = {key: metadata[key] for key in ("site", "simulation_software") if metadata.get(key)}
    grid_points = {}
    for row in rows:
        configuration = fixed | {
            key: {"value": float(value.value), "unit": str(value.unit)}
            if isinstance(value, u.Quantity)
            else value
            for key, value in row.items()
            if key not in ("run_number", "run_index")
        }
        _, run_numbers = grid_points.setdefault(
            normalize_for_comparison(configuration), (configuration, [])
        )
        run_numbers.append(int(row["run_number"]))
    return list(grid_points.values())


def _validate_runs_belong_to_grid(found, grid_points, job_grid_file):
    """Reject runs that are not in the job grid, and runs planned or found more than once."""
    planned = [run for _, run_numbers in grid_points for run in run_numbers]
    duplicates = _duplicate_run_numbers(planned)
    if duplicates:
        raise ValueError(
            f"Duplicate run numbers in job grid {job_grid_file}: {', '.join(map(str, duplicates))}"
        )
    unknown = sorted(set(found) - set(planned))
    if unknown:
        raise ValueError(
            f"Run numbers not in job grid {job_grid_file}: {', '.join(map(str, unknown))}"
        )
    duplicates = _duplicate_run_numbers(found)
    if duplicates:
        raise ValueError(
            "Duplicate run numbers in production; cannot compare with the job grid: "
            + ", ".join(map(str, duplicates))
        )


def _validate_run_configurations(manifests, grid_points, job_grid_file):
    """Reject runs simulated with another configuration than planned in the job grid."""
    planned = {run: configuration for configuration, runs in grid_points for run in runs}
    mismatches = []
    for manifest in manifests:
        configuration = manifest.data["configuration"]
        fields = [
            key
            for key, value in planned[manifest.run_number].items()
            if key in configuration and not _grid_value_matches(value, configuration[key])
        ]
        if fields:
            mismatches.append(f"run {manifest.run_number} ({', '.join(fields)})")
    if mismatches:
        raise ValueError(
            f"Configuration differs from job grid {job_grid_file}: {'; '.join(mismatches)}"
        )


def _grid_value_matches(planned, observed):
    """Return whether a job configuration value agrees with the value planned in the job grid."""
    if isinstance(observed, list) and len(observed) == 1 and not isinstance(planned, list):
        observed = observed[0]
    if isinstance(planned, str) and isinstance(observed, str):
        return planned.lower() == observed.lower()
    return normalize_for_comparison(planned) == normalize_for_comparison(observed)


def _grid_run_may_match(configuration, key, expected):
    """Return whether a planned run matches a selection; fields not in the grid always match."""
    data = {"configuration": configuration}
    value = _get_dotted_value(data, key if "." in key else f"configuration.{key}")
    return value is None or values_match(value, expected)


def filter_manifests(manifests, selections):
    """Return manifests matching all selection expressions."""
    parsed = [_parse_selection(selection) for selection in selections]
    return [
        manifest
        for manifest in manifests
        if all(_selection_matches(manifest.data, key, expected) for key, expected in parsed)
    ]


def _resolve_file_type(manifests, file_type):
    """Return the first acceptable file type listed by all manifests (the first if none)."""
    if isinstance(file_type, str):
        return file_type
    for candidate in file_type:
        if all(manifest.data.get("files", {}).get(candidate) for manifest in manifests):
            return candidate
    return file_type[0]


def group_selected_files(manifests, file_type="reduced_event_data"):
    """Group selected files by configuration fields except the run number.

    ``file_type`` is a manifest file type or a tuple of acceptable types.
    """
    file_type = _resolve_file_type(manifests, file_type)
    groups = {}
    for manifest in manifests:
        check_manifest(manifest)
        relative_paths = manifest.data.get("files", {}).get(file_type, [])
        files = [resolve_relative_manifest_path(manifest.directory, p) for p in relative_paths]
        if not files:
            raise ValueError(f"Manifest {manifest.path} lists no files of type '{file_type}'.")
        configuration = _configuration_without_excluded_keys(manifest.data.get("configuration", {}))
        group = groups.setdefault(
            normalize_for_comparison(configuration),
            ProductionFileGroup(configuration=configuration),
        )
        group.run_numbers.append(manifest.run_number)
        group.files_by_run_number.setdefault(manifest.run_number, []).extend(files)

    grouped = list(groups.values())
    for group in grouped:
        group.run_numbers.sort()
        group.file_paths = [
            file_path
            for run_number in group.run_numbers
            for file_path in group.files_by_run_number[run_number]
        ]
        group.duplicate_run_numbers = _duplicate_run_numbers(group.run_numbers)
        if group.duplicate_run_numbers:
            raise ValueError(
                "Duplicate run numbers in selected production group: "
                + ", ".join(map(str, group.duplicate_run_numbers))
            )
        group.missing_run_numbers = _missing_run_numbers(group.run_numbers)
    return grouped


def check_manifest(manifest):
    """Validate a manifest against its output directory and listed files."""
    if not isinstance(manifest, ProductionManifest):
        manifest = load_manifest(manifest)

    _validate_manifest_structure(manifest.data, manifest.path)
    seen_paths, unverifiable_fields = _validate_listed_files(manifest)
    if manifest.data["product_type"] == "simulate_prod_job":
        _validate_no_unlisted_files(manifest, seen_paths)
    return {"valid": True, "unverifiable_fields": unverifiable_fields}


def _validate_listed_files(manifest):
    """Validate each listed manifest file; return resolved paths and unverifiable fields."""
    seen_paths = set()
    unverifiable_fields = sorted(manifest.data.get("configuration", {}))
    for file_type, relative_paths in manifest.data.get("files", {}).items():
        for relative_path in relative_paths:
            file_path = resolve_relative_manifest_path(manifest.directory, relative_path)
            if file_path in seen_paths:
                raise ValueError(
                    f"Duplicate output file listed in {manifest.path}: {relative_path}"
                )
            seen_paths.add(file_path)
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Manifest {manifest.path} references missing file: {relative_path}"
                )
            _validate_file_type(file_path, file_type, manifest.path)
            _validate_filename_run_number(file_path, manifest)
            if file_type in software_catalog.formats_of(software_catalog.response_software()):
                unverifiable_fields = _compare_simtel_metadata(
                    file_path, manifest, unverifiable_fields
                )
    return seen_paths, unverifiable_fields


def _validate_no_unlisted_files(manifest, seen_paths):
    """Reject production files in the job directory that the manifest does not list."""
    actual_paths = {
        (manifest.directory / relative_path).resolve()
        for paths in inventory_production_files(manifest.directory).values()
        for relative_path in paths
    }
    unexpected = sorted(path.name for path in actual_paths - seen_paths)
    if unexpected:
        raise ValueError(
            f"Unexpected production files not listed in {manifest.path}: " + ", ".join(unexpected)
        )


def _result_file_type(simulation_software):
    """Return the file type of the principal output of the last stage of the chain (or None)."""
    last_stage = parse_chain(simulation_software).stages[-1]
    result = stage_role(get_stage_class(last_stage), "production_result")
    return next(
        (file_type for file_type, product in _FILE_TYPE_PRODUCTS.items() if product == result),
        None,
    )


def inventory_production_files(job_directory, simulation_software=None):
    """Return nested production outputs grouped by manifest file type.

    Paths in the returned inventory are relative to ``job_directory`` so that
    manifests can describe the standard ``sim_telarray/runNNNNNN`` and
    ``corsika/runNNNNNN`` output layout. With ``simulation_software`` (the chain), files
    with a suffix shared by several types (EventIO and sim_telarray, ``.simtel.zst``) get
    the type of the chain's principal output.
    """
    job_directory = Path(job_directory)
    preferred = _result_file_type(simulation_software) if simulation_software else None
    inventory = {}
    for file_path in sorted(path for path in job_directory.rglob("*") if path.is_file()):
        file_type = _production_file_type(file_path, preferred)
        if file_type is not None:
            relative_path = file_path.relative_to(job_directory).as_posix()
            inventory.setdefault(file_type, []).append(relative_path)
    return inventory


def validate_required_production_outputs(file_inventory, simulation_software, job_directory):
    """Require the principal output of the last stage of the chain before marking a job complete."""
    last_stage = parse_chain(simulation_software).stages[-1]
    required_type = _result_file_type(simulation_software)
    if required_type is None:
        raise ValueError(
            f"Cannot check the output of stage '{last_stage}': it does not end a production chain."
        )
    if not file_inventory.get(required_type):
        raise ValueError(
            f"Incomplete production job {job_directory}: no '{required_type}' output file found."
        )


def stable_configuration_hash(value, length=8):
    """Return a short stable hash for normalized configuration data."""
    payload = json.dumps(normalize_for_comparison(value), sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:length]


def write_selection_file(selection_result, output_file):
    """Write selected file groups to a YAML file."""
    output = {
        "product_type": "production_file_selection",
        **{key: selection_result[key] for key in ("metadata_files_read", "matching_jobs")},
        "configuration_groups": selection_result["configuration_groups"],
        "groups": [
            {
                "configuration": group.configuration,
                "run_numbers": group.run_numbers,
                "missing_run_numbers": group.missing_run_numbers,
                "files": [str(path) for path in group.file_paths],
            }
            for group in selection_result["groups"]
        ],
        "missing_grid_points": selection_result["missing_grid_points"],
    }
    ascii_handler.write_data_to_file(output, output_file)


def selection_summary(selection_result):
    """Return a compact summary string for logging or console output."""
    missing = sorted(
        {run for group in selection_result["groups"] for run in group.missing_run_numbers}
    )
    missing_points = selection_result["missing_grid_points"]
    return (
        f"Metadata files read: {selection_result['metadata_files_read']}\n"
        f"Matching jobs: {selection_result['matching_jobs']}\n"
        f"Configuration groups: {selection_result['configuration_groups']}\n"
        f"Missing runs: {', '.join(map(str, missing)) if missing else 'none'}\n"
        f"Grid points without selected output: "
        f"{'not checked (no job grid)' if missing_points is None else len(missing_points)}"
    )


def normalize_for_comparison(value):
    """Normalize quantities and containers for exact matching and grouping."""
    if isinstance(value, u.Quantity):
        value = {"value": value.value, "unit": value.unit}
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        quantity = float(value["value"]) * u.Unit(value["unit"])
        return (round(float(quantity.si.value), 12), str(quantity.si.unit))
    if isinstance(value, dict):
        return tuple(
            (key, normalize_for_comparison(value[key]))
            for key in sorted(value)
            if key not in _GROUPING_EXCLUDE_KEYS
        )
    if isinstance(value, list | tuple):
        return tuple(normalize_for_comparison(item) for item in value)
    return value


def _validate_manifest_structure(data, manifest_path):
    """Validate required manifest fields and supported version."""

    def malformed(detail):
        return ValueError(f"Malformed metadata in {manifest_path}: {detail}")

    if not isinstance(data, dict):
        raise malformed("expected a mapping.")
    for key in ("schema_version", "product_type", "status", "configuration", "files"):
        if key not in data:
            raise malformed(f"missing '{key}'.")
    product_type = data["product_type"]
    if product_type in _MANIFEST_SCHEMAS:
        supported = _supported_manifest_versions(product_type)
    else:
        supported = {get_manifest_schema_metadata(t)["schema_version"] for t in _MANIFEST_SCHEMAS}
    if str(data["schema_version"]) not in supported:
        raise ValueError(
            f"Unsupported production metadata schema version in {manifest_path}: "
            f"{data['schema_version']}"
        )
    if data["status"] != "complete":
        raise ValueError(f"Production job is not complete in {manifest_path}.")
    if not isinstance(data["configuration"], dict):
        raise malformed("configuration is not a mapping.")
    if product_type == "simulate_prod_job" and "run_number" not in data["configuration"]:
        raise malformed("missing configuration.run_number.")
    if not isinstance(data["files"], dict):
        raise malformed("files is not a mapping.")
    if (schema_file := _MANIFEST_SCHEMAS.get(product_type)) is not None:
        schema.validate_dict_using_schema(
            ascii_handler.to_builtin(data), schema_file=SCHEMA_PATH / schema_file, offline=True
        )


def _supported_manifest_versions(product_type):
    """Return schema versions supported by the manifest product."""
    schema_documents = ascii_handler.collect_data_from_file(
        SCHEMA_PATH / _MANIFEST_SCHEMAS[product_type]
    )
    if isinstance(schema_documents, dict):
        schema_documents = [schema_documents]
    return {str(document["schema_version"]) for document in schema_documents}


def _parse_selection(selection):
    """Parse a KEY=VALUE selection expression."""
    if "=" not in selection:
        raise ValueError(f"Selection must use KEY=VALUE syntax: {selection}")
    key, expected = selection.split("=", maxsplit=1)
    if not key:
        raise ValueError(f"Selection key is empty: {selection}")
    return key, expected.strip().strip("\"'")


def _selection_matches(data, key, expected):
    """Return whether one dotted-path selection matches."""
    value = _get_dotted_value(data, key)
    if value is None and "." not in key:
        value = _get_dotted_value(data, f"configuration.{key}")
    return values_match(value, expected)


def _get_dotted_value(data, key):
    """Return a nested value addressed by a dotted key path."""
    value = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def values_match(value, expected):
    """Return whether a manifest value matches a command-line selection value."""
    if value is None:
        return False
    if isinstance(value, list):
        return any(values_match(item, expected) for item in value)
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        return _quantity_matches(value, expected)
    return str(value) == expected


def _quantity_matches(value, expected):
    """Return whether a stored quantity matches a textual quantity exactly after conversion."""
    stored = float(value["value"]) * u.Unit(value["unit"])
    try:
        expected_quantity = u.Quantity(expected)
    except TypeError, ValueError:
        return str(value) == expected
    if expected_quantity.unit == u.dimensionless_unscaled:
        expected_quantity = expected_quantity.value * stored.unit
    return stored.unit.is_equivalent(expected_quantity.unit) and isclose(
        stored.to_value(expected_quantity.unit), expected_quantity.value
    )


def _configuration_without_excluded_keys(configuration):
    """Return configuration fields used for grouping."""
    return {key: value for key, value in configuration.items() if key not in _GROUPING_EXCLUDE_KEYS}


def resolve_relative_manifest_path(directory, relative_path):
    """Resolve one manifest-relative path and reject paths escaping the job directory."""
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"Manifest file path must be relative: {relative_path}")
    resolved = (directory / path).resolve()
    try:
        resolved.relative_to(directory.resolve())
    except ValueError as exc:
        raise ValueError(f"Manifest file path escapes job directory: {relative_path}") from exc
    return resolved


def _validate_file_type(file_path, file_type, manifest_path):
    """Validate a file suffix for known manifest file types."""
    suffixes = _FILE_TYPE_SUFFIXES.get(file_type)
    if suffixes and not any(file_path.name.endswith(suffix) for suffix in suffixes):
        raise ValueError(
            f"Manifest {manifest_path} lists {file_path.name} as '{file_type}', "
            "but its suffix is inconsistent."
        )


def _production_file_type(file_path, preferred=None):
    """Return the manifest type for a recognized production output file.

    ``preferred`` wins over the other types whose suffixes match the file.
    """
    candidates = [preferred] if preferred else []
    candidates += [file_type for file_type in _FILE_TYPE_SUFFIXES if file_type != preferred]
    for file_type in candidates:
        if file_type != "trigger_histograms" and any(
            file_path.name.endswith(suffix) for suffix in _FILE_TYPE_SUFFIXES[file_type]
        ):
            return file_type
    return None


def _validate_filename_run_number(file_path, manifest):
    """Validate encoded run numbers when the filename contains one."""
    if "run_number" not in manifest.data.get("configuration", {}):
        return
    match = _RUN_NUMBER_PATTERN.search(file_path.name)
    if match and int(match.group(1)) != manifest.run_number:
        raise ValueError(
            f"Run number mismatch for {file_path.name}: filename encodes "
            f"{int(match.group(1))}, manifest records {manifest.run_number}."
        )


def _compare_simtel_metadata(file_path, manifest, unverifiable_fields):
    """Compare manifest configuration with matching embedded sim_telarray metadata."""
    try:
        metadata, _ = read_sim_telarray_metadata(file_path)
    except OSError, ValueError, AttributeError:
        return unverifiable_fields

    remaining = set(unverifiable_fields)
    configuration = manifest.data.get("configuration", {})
    for manifest_key, metadata_keys in _SIMTEL_METADATA_MANIFEST_KEYS.items():
        metadata_key = next((key for key in metadata_keys if key in metadata), None)
        if manifest_key not in configuration or metadata_key is None:
            continue
        if not _embedded_metadata_matches(configuration[manifest_key], metadata[metadata_key]):
            raise ValueError(
                f"Manifest {manifest.path} field configuration.{manifest_key} does not match "
                f"embedded sim_telarray metadata in {file_path.name}."
            )
        remaining.discard(manifest_key)
    return sorted(remaining)


def _embedded_metadata_matches(manifest_value, metadata_value):
    """Return whether one embedded metadata value matches a manifest value."""
    if isinstance(manifest_value, u.Quantity):
        manifest_value = {"value": manifest_value.value, "unit": manifest_value.unit}
    if isinstance(manifest_value, dict) and set(manifest_value) == {"value", "unit"}:
        return _quantity_matches(manifest_value, str(metadata_value))
    return str(manifest_value).lower() == str(metadata_value).lower()


def _duplicate_run_numbers(run_numbers):
    """Return sorted duplicate run numbers."""
    return sorted(number for number, count in Counter(run_numbers).items() if count > 1)


def _missing_run_numbers(run_numbers):
    """Return missing run numbers between the minimum and maximum selected run."""
    if not run_numbers:
        return []
    present = set(run_numbers)
    return [number for number in range(min(present), max(present) + 1) if number not in present]
