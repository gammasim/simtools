"""Tests for production metadata file discovery, filtering, and grouping."""

from pathlib import Path

import astropy.units as u
import pytest

from simtools.data_model import schema
from simtools.io.ascii_handler import collect_data_from_file, write_data_to_file
from simtools.production_configuration.jobs_io import read_job_grid, serialize_job_grid
from simtools.production_configuration.production_file_selection import (
    ProductionFileGroup,
    ProductionManifest,
    _compare_simtel_metadata,
    _embedded_metadata_matches,
    _get_dotted_value,
    _missing_run_numbers,
    _parse_selection,
    _production_file_type,
    _quantity_matches,
    _validate_file_type,
    _validate_filename_run_number,
    _validate_manifest_structure,
    check_manifest,
    discover_product_manifests,
    filter_manifests,
    find_manifests,
    get_manifest_schema_metadata,
    group_selected_files,
    inventory_production_files,
    load_manifest,
    normalize_for_comparison,
    reject_missing_runs,
    resolve_relative_manifest_path,
    select_file_groups,
    selection_summary,
    stable_configuration_hash,
    validate_required_production_outputs,
    values_match,
    write_selection_file,
)
from tests.unit_tests.builders.production import (
    write_job_grid,
    write_job_manifest,
    write_production_runs,
)

SIM_TELARRAY_LOG_TYPE = "sim_telarray_log"
CORSIKA_LOG_TYPE = "corsika_log"
SIMTEL_SOFTWARE = "simtel"
CORSIKA_SOFTWARE = "corsika"


def test_select_file_groups_filters_quantities_and_orders_runs(tmp_test_directory):
    write_job_manifest(tmp_test_directory, "job-000002", 2, he_interaction="qgs3")
    write_job_manifest(tmp_test_directory, "job-000001", 1, he_interaction="qgs3")
    write_job_manifest(tmp_test_directory, "job-000003", 3, he_interaction="epos")

    result = select_file_groups(
        tmp_test_directory,
        selections=[
            "configuration.corsika_he_interaction=qgs3",
            "configuration.zenith_angle=20 deg",
        ],
        file_type="reduced_event_data",
    )

    assert result["metadata_files_read"] == 3
    assert result["matching_jobs"] == 2
    assert result["configuration_groups"] == 1
    assert result["groups"][0].run_numbers == [1, 2]
    assert [path.name for path in result["groups"][0].file_paths] == [
        "gamma_run000001.reduced_event_data.fits.zst",
        "gamma_run000002.reduced_event_data.fits.zst",
    ]


def test_select_file_groups_separates_different_configurations(tmp_test_directory):
    write_job_manifest(tmp_test_directory, "job-000001", 1, he_interaction="qgs3")
    write_job_manifest(
        tmp_test_directory,
        "job-000002",
        2,
        he_interaction="qgs3",
        zenith={"value": 0.3490658503988659, "unit": "rad"},
    )

    result = select_file_groups(tmp_test_directory)

    assert result["configuration_groups"] == 1
    assert result["groups"][0].run_numbers == [1, 2]


def test_select_file_groups_reports_missing_runs(tmp_test_directory):
    write_job_manifest(tmp_test_directory, "job-000001", 1)
    write_job_manifest(tmp_test_directory, "job-000003", 3)

    result = select_file_groups(tmp_test_directory)

    assert result["groups"][0].missing_run_numbers == [2]


def test_select_file_groups_keeps_multiple_files_from_one_run(tmp_test_directory):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    second_file = manifest_path.parent / "gamma_run000001.part0002.reduced_event_data.fits.zst"
    second_file.touch()
    manifest = collect_data_from_file(manifest_path)
    manifest["files"]["reduced_event_data"].append(second_file.name)
    write_data_to_file(manifest, manifest_path)

    result = select_file_groups(tmp_test_directory)

    assert result["groups"][0].run_numbers == [1]
    assert [path.name for path in result["groups"][0].file_paths] == [
        "gamma_run000001.reduced_event_data.fits.zst",
        "gamma_run000001.part0002.reduced_event_data.fits.zst",
    ]


@pytest.mark.parametrize(
    ("present", "missing"),
    [([1, 2, 4, 5], [3]), ([1, 2, 3], [4, 5]), ([3, 4, 5], [1, 2])],
)
def test_job_grid_reveals_missing_runs(tmp_test_directory, present, missing):
    job_grid_file = write_job_grid(tmp_test_directory)
    write_production_runs(tmp_test_directory, present)

    result = select_file_groups(tmp_test_directory, job_grid_file=job_grid_file)

    assert result["groups"][0].missing_run_numbers == missing
    assert result["missing_grid_points"] == []
    with pytest.raises(
        ValueError, match=f"selected production groups: {','.join(map(str, missing))}$"
    ):
        select_file_groups(
            tmp_test_directory, job_grid_file=job_grid_file, require_complete_runs=True
        )


def test_job_grid_reveals_grid_point_without_output(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory, zenith_angles=(20.0, 40.0))
    write_production_runs(tmp_test_directory, range(1, 6))

    result = select_file_groups(tmp_test_directory, job_grid_file=job_grid_file)

    assert result["groups"][0].missing_run_numbers == []
    (missing_point,) = result["missing_grid_points"]
    assert missing_point["run_numbers"] == [6, 7, 8, 9, 10]
    assert missing_point["configuration"]["zenith_angle"] == {"value": 40.0, "unit": "deg"}
    assert "Grid points without selected output: 1" in selection_summary(result)
    output_file = Path(tmp_test_directory) / "selection.yml"
    write_selection_file(result, output_file)
    assert collect_data_from_file(output_file)["missing_grid_points"] == [missing_point]
    with pytest.raises(ValueError, match="without selected output: 6,7,8,9,10"):
        select_file_groups(
            tmp_test_directory, job_grid_file=job_grid_file, require_complete_runs=True
        )


@pytest.mark.parametrize(
    ("selections", "missing_run_numbers", "missing_points"),
    [
        (["configuration.zenith_angle=20 deg"], [5], 0),
        (["zenith_angle=40 deg"], None, 1),
        (["configuration.run_number=1"], [], 0),
        # Not a job-grid field: missing runs cannot be excluded.
        (["status=complete"], [5], 1),
    ],
)
def test_job_grid_check_is_restricted_to_selection(
    tmp_test_directory, selections, missing_run_numbers, missing_points
):
    job_grid_file = write_job_grid(tmp_test_directory, zenith_angles=(20.0, 40.0))
    write_production_runs(tmp_test_directory, range(1, 5))

    result = select_file_groups(
        tmp_test_directory, selections=selections, job_grid_file=job_grid_file
    )

    groups = result["groups"]
    assert (groups[0].missing_run_numbers if groups else None) == missing_run_numbers
    assert len(result["missing_grid_points"]) == missing_points


def test_job_grid_reports_missing_selected_run_without_matching_group(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory)
    write_production_runs(tmp_test_directory, range(1, 5))

    with pytest.raises(ValueError, match=r"without selected output: 5$"):
        select_file_groups(
            tmp_test_directory,
            selections=["configuration.run_number=5"],
            job_grid_file=job_grid_file,
            require_complete_runs=True,
        )


def test_job_grid_rejects_duplicate_planned_runs(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory, zenith_angles=(20.0, 40.0))
    rows, metadata = read_job_grid(job_grid_file)
    for row in rows:
        row["run_number"] = row["run_index"] + 1
    serialize_job_grid(rows, job_grid_file, metadata=metadata)
    write_production_runs(tmp_test_directory, range(1, 6))

    with pytest.raises(ValueError, match=r"Duplicate run numbers in job grid .*: 1, 2, 3, 4, 5$"):
        select_file_groups(tmp_test_directory, job_grid_file=job_grid_file)


def test_job_grid_accepts_complete_production(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory, zenith_angles=(20.0, 40.0))
    write_production_runs(tmp_test_directory, range(1, 6))
    write_production_runs(tmp_test_directory, range(6, 11), zenith=40.0)

    result = select_file_groups(
        tmp_test_directory, job_grid_file=job_grid_file, require_complete_runs=True
    )

    assert [group.run_numbers for group in result["groups"]] == [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
    ]


def test_job_grid_rejects_runs_of_other_productions(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory)
    write_production_runs(tmp_test_directory, [1, 6])
    with pytest.raises(ValueError, match=r"not in job grid .*: 6"):
        select_file_groups(tmp_test_directory, job_grid_file=job_grid_file)


def test_job_grid_rejects_runs_with_other_configuration(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory, zenith_angles=(20.0, 40.0))
    write_production_runs(tmp_test_directory, [1, 6])
    write_job_manifest(tmp_test_directory, "job-000002", 2, he_interaction="epos")

    with pytest.raises(
        ValueError,
        match=r"differs from job grid .*: run 2 \(corsika_he_interaction\); run 6 \(zenith_angle\)$",
    ):
        select_file_groups(tmp_test_directory, job_grid_file=job_grid_file)


def test_job_grid_accepts_equivalent_configuration_values(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory, runs_per_point=1)
    manifest_path = write_job_manifest(
        tmp_test_directory, "job-000001", 1, zenith={"value": 0.3490658503988659, "unit": "rad"}
    )
    manifest = collect_data_from_file(manifest_path)
    manifest["configuration"]["model_version"] = ["7.0.0"]
    write_data_to_file(manifest, manifest_path)

    result = select_file_groups(
        tmp_test_directory, job_grid_file=job_grid_file, require_complete_runs=True
    )

    assert result["groups"][0].run_numbers == [1]


def test_job_grid_rejects_duplicate_runs_in_different_groups(tmp_test_directory):
    job_grid_file = write_job_grid(tmp_test_directory)
    write_job_manifest(tmp_test_directory, "job-000001", 1)
    write_job_manifest(tmp_test_directory, "job-000002", 1, he_interaction="epos")
    with pytest.raises(ValueError, match="cannot compare with the job grid: 1"):
        select_file_groups(tmp_test_directory, job_grid_file=job_grid_file)


def test_require_complete_runs_needs_job_grid(tmp_test_directory):
    write_job_manifest(tmp_test_directory, "job-000001", 1)

    with pytest.raises(ValueError, match="requires the job grid"):
        select_file_groups(tmp_test_directory, require_complete_runs=True)


def test_reject_missing_runs_without_job_grid_finds_gaps(tmp_test_directory, caplog):
    write_production_runs(tmp_test_directory, [1, 3])

    with caplog.at_level("INFO"):
        result = select_file_groups(tmp_test_directory)

    assert "No job grid given" in caplog.text
    assert "without selected output: not checked" in selection_summary(result)
    with pytest.raises(ValueError, match=r"Missing run numbers.*2"):
        reject_missing_runs(result)


def test_select_file_groups_rejects_duplicate_runs(tmp_test_directory):
    write_job_manifest(tmp_test_directory, "job-000001", 1)
    write_job_manifest(tmp_test_directory, "job-000002", 1)

    with pytest.raises(ValueError, match="Duplicate run numbers"):
        select_file_groups(tmp_test_directory)


def test_check_manifest_rejects_paths_outside_job_directory(tmp_test_directory):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    manifest = {
        "schema_name": "simulate_prod_job_metadata",
        "schema_version": "2.0.0",
        "product_type": "simulate_prod_job",
        "job_id": "job-000001",
        "status": "complete",
        "catalog_metadata": {"runNumber": 1},
        "configuration": {
            "run_number": 1,
            "primary": "gamma",
            "site": "North",
            "array_layout_name": "CTAO-North-Alpha",
            "model_version": "7.0.0",
            "simulation_software": ["corsika", "sim_telarray"],
            "azimuth_angle": {"value": 180.0, "unit": "deg"},
            "zenith_angle": {"value": 20.0, "unit": "deg"},
            "energy_min": {"value": 0.03, "unit": "TeV"},
            "energy_max": {"value": 300.0, "unit": "TeV"},
            "view_cone_min": {"value": 0.0, "unit": "deg"},
            "view_cone_max": {"value": 10.0, "unit": "deg"},
            "cores_per_shower": 10,
            "core_scatter_max": {"value": 500.0, "unit": "m"},
            "showers_per_run": 100,
            "model_parameter_overrides": {},
            "atmosphere": {},
        },
        "files": {"sim_telarray": ["../gamma_run000001.simtel.zst"]},
    }
    write_data_to_file(manifest, manifest_path)

    with pytest.raises(ValueError, match="escapes job directory"):
        check_manifest(manifest_path)


def test_check_manifest_rejects_missing_files(tmp_test_directory):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    (manifest_path.parent / "gamma_run000001.reduced_event_data.fits.zst").unlink()

    with pytest.raises(FileNotFoundError, match="references missing file"):
        check_manifest(manifest_path)


def test_check_manifest_rejects_unlisted_production_files(tmp_test_directory):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    (manifest_path.parent / "gamma_run000001.simtel.log.gz").touch()

    with pytest.raises(ValueError, match="Unexpected production files"):
        check_manifest(manifest_path)


def test_check_manifest_rejects_duplicate_output_entries(tmp_test_directory):
    simtel_file = Path(tmp_test_directory) / "gamma_run000001.simtel.zst"
    simtel_file.touch()
    manifest = ProductionManifest(
        path=Path(tmp_test_directory) / "manifest.yml",
        data={
            "schema_version": "1.0.0",
            "product_type": "custom_product",
            "status": "complete",
            "configuration": {},
            "files": {"sim_telarray": [simtel_file.name, simtel_file.name]},
        },
    )

    with pytest.raises(ValueError, match="Duplicate output file listed"):
        check_manifest(manifest)


def test_check_manifest_accepts_non_simulation_product_manifest(tmp_test_directory):
    manifest = ProductionManifest(
        path=Path(tmp_test_directory) / "selection.yml",
        data={
            "schema_version": "1.0.0",
            "product_type": "production_file_selection",
            "status": "complete",
            "configuration": {},
            "files": {},
        },
    )

    assert check_manifest(manifest) == {"valid": True, "unverifiable_fields": []}


def test_inventory_production_files_discovers_nested_simulation_outputs(tmp_test_directory):
    job_directory = Path(tmp_test_directory)
    simtel_file = job_directory / "sim_telarray" / "run000001" / "gamma_run000001.simtel.zst"
    log_file = job_directory / "sim_telarray" / "run000001" / "gamma_run000001.simtel.log.gz"
    reduced_file = (
        job_directory / "sim_telarray" / "run000001" / "gamma_run000001.reduced_event_data.fits.zst"
    )
    simtel_file.parent.mkdir(parents=True)
    simtel_file.touch()
    log_file.touch()
    reduced_file.touch()
    (job_directory / "trigger.trigger_histograms.fits.zst").touch()
    (job_directory / "unrecognized.txt").touch()

    assert inventory_production_files(job_directory) == {
        "reduced_event_data": [
            "sim_telarray/run000001/gamma_run000001.reduced_event_data.fits.zst"
        ],
        "sim_telarray": ["sim_telarray/run000001/gamma_run000001.simtel.zst"],
        SIM_TELARRAY_LOG_TYPE: ["sim_telarray/run000001/gamma_run000001.simtel.log.gz"],
    }


def test_embedded_metadata_matches_in_memory_and_serialized_quantities():
    assert _embedded_metadata_matches(0 * u.deg, "0.0")
    assert _embedded_metadata_matches({"value": 20.0, "unit": "deg"}, "20")
    assert not _embedded_metadata_matches(20 * u.deg, "21")
    assert _embedded_metadata_matches("Gamma", "gamma")


def test_check_manifest_compares_embedded_simtel_metadata(tmp_test_directory, mocker):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    mocker.patch(
        "simtools.production_configuration.production_file_selection.read_sim_telarray_metadata",
        return_value=({"primary": "gamma", "zenith": "20 deg", "simaz": "180.0"}, None),
    )

    result = check_manifest(manifest_path)

    assert "primary" not in result["unverifiable_fields"]
    assert "zenith_angle" not in result["unverifiable_fields"]
    assert "azimuth_angle" not in result["unverifiable_fields"]


def test_compare_simtel_metadata_skips_configuration_fields_without_metadata(mocker):
    manifest = ProductionManifest(
        path=Path("manifest.yml"),
        data={"configuration": {"primary": "gamma"}},
    )
    mocker.patch(
        "simtools.production_configuration.production_file_selection.read_sim_telarray_metadata",
        return_value=({"primary": "gamma"}, None),
    )

    assert _compare_simtel_metadata(Path("file.simtel"), manifest, ["primary"]) == []


def test_check_manifest_rejects_mismatched_embedded_simtel_metadata(tmp_test_directory, mocker):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    mocker.patch(
        "simtools.production_configuration.production_file_selection.read_sim_telarray_metadata",
        return_value=({"primary": "proton"}, None),
    )

    with pytest.raises(ValueError, match=r"configuration\.primary"):
        check_manifest(manifest_path)


def test_validate_required_production_outputs_rejects_incomplete_job(tmp_test_directory):
    with pytest.raises(ValueError, match="no 'sim_telarray' output"):
        validate_required_production_outputs(
            {"reduced_event_data": ["gamma.reduced_event_data.fits.zst"]},
            ["corsika", "sim_telarray"],
            tmp_test_directory,
        )


OBDEECT_CAMERA_CHAIN = [
    "corsika_to_stream",
    "obdeect_atmosphere",
    "obdeect_optics",
    "obdeect_camera",
]


def test_eventio_output_of_obdeect_chain_is_typed_eventio(tmp_test_directory):
    """A ``.simtel.zst`` of a chain ending in obdeect camera is EventIO, not sim_telarray."""
    job_directory = Path(tmp_test_directory)
    run_directory = job_directory / "sim_telarray" / "run000001"
    run_directory.mkdir(parents=True)
    (run_directory / "shower.simtel.zst").touch()
    assert inventory_production_files(job_directory, OBDEECT_CAMERA_CHAIN) == {
        "eventio": ["sim_telarray/run000001/shower.simtel.zst"]
    }
    assert inventory_production_files(job_directory, ["corsika", "sim_telarray"]) == {
        "sim_telarray": ["sim_telarray/run000001/shower.simtel.zst"]
    }


def test_validate_required_production_outputs_requires_eventio_for_obdeect_chain(
    tmp_test_directory,
):
    with pytest.raises(ValueError, match="no 'eventio' output"):
        validate_required_production_outputs(
            {"sim_telarray": ["shower.simtel.zst"]}, OBDEECT_CAMERA_CHAIN, tmp_test_directory
        )
    validate_required_production_outputs(
        {"eventio": ["shower.simtel.zst"]}, OBDEECT_CAMERA_CHAIN, tmp_test_directory
    )


def test_production_file_type_prefers_the_chain_result():
    assert _production_file_type(Path("file.simtel.zst"), "eventio") == "eventio"
    assert _production_file_type(Path("file.simtel.zst"), "sim_telarray") == "sim_telarray"
    assert _production_file_type(Path("file.simtel.zst")) == "sim_telarray"


def test_validate_required_production_outputs_accepts_required_output(tmp_test_directory):
    validate_required_production_outputs(
        {CORSIKA_SOFTWARE: ["shower.corsika.zst"]}, [CORSIKA_SOFTWARE], tmp_test_directory
    )


def test_validate_required_production_outputs_uses_last_stage_of_chain(tmp_test_directory):
    validate_required_production_outputs(
        {"sim_telarray": ["run000001.simtel.zst"]},
        ["corsika", "sim_telarray"],
        tmp_test_directory,
    )
    with pytest.raises(ValueError, match="no 'corsika' output"):
        validate_required_production_outputs({}, ["corsika"], tmp_test_directory)


@pytest.mark.parametrize("last_stage", ["corsika_to_stream", "light_emission"])
def test_validate_required_production_outputs_rejects_stage_without_result(
    tmp_test_directory, last_stage
):
    chain = ["corsika", last_stage] if last_stage == "corsika_to_stream" else [last_stage]
    with pytest.raises(ValueError, match=f"stage '{last_stage}': it does not end a production"):
        validate_required_production_outputs(
            {"corsika": ["shower.corsika.zst"]}, chain, tmp_test_directory
        )


def test_manifest_schema_versions():
    schema_file = "simulate_prod_job_metadata.schema.yml"

    assert get_manifest_schema_metadata("simulate_prod_job")["schema_version"] == "2.0.0"
    assert (
        "simulation_software"
        in schema.load_schema(schema_file, "2.0.0")["properties"]["configuration"]["properties"]
    )
    assert (
        "simulation_software"
        in schema.load_schema(schema_file, "1.0.0")["properties"]["configuration"]["properties"]
    )


def test_stable_configuration_hash_is_deterministic_and_short():
    configuration = {"zenith_angle": {"value": 20.0, "unit": "deg"}}

    first_hash = stable_configuration_hash(configuration)
    second_hash = stable_configuration_hash({"zenith_angle": {"unit": "deg", "value": 20.0}})

    assert first_hash == second_hash
    assert len(first_hash) == 8
    assert stable_configuration_hash(configuration, length=12) != first_hash


def test_find_manifests_rejects_missing_production_path(tmp_test_directory):
    with pytest.raises(FileNotFoundError, match="Production path not found"):
        find_manifests(Path(tmp_test_directory) / "missing")


def test_discover_product_manifests_filters_invalid_and_other_products(tmp_test_directory, mocker):
    paths = [Path(tmp_test_directory) / name for name in ("keep.yml", "skip.yml", "invalid.yml")]
    for path in paths:
        path.touch()
    data = {
        "keep.yml": {
            "schema_version": "1.0.0",
            "product_type": "custom_product",
            "status": "complete",
            "configuration": {},
            "files": {},
        },
        "skip.yml": {"product_type": "other_product"},
        "invalid.yml": ["not a mapping"],
    }
    collect_data = collect_data_from_file
    mocker.patch(
        "simtools.production_configuration.production_file_selection.ascii_handler.collect_data_from_file",
        side_effect=lambda file_name: data.get(Path(file_name).name, collect_data(file_name)),
    )

    result = discover_product_manifests(tmp_test_directory, "custom_product")

    assert [manifest.path.name for manifest in result] == ["keep.yml"]


def test_discover_product_manifests_rejects_missing_production_path(tmp_test_directory):
    with pytest.raises(FileNotFoundError, match="Production path not found"):
        discover_product_manifests(Path(tmp_test_directory) / "missing", "custom_product")


def test_group_selected_files_rejects_missing_file_type(tmp_test_directory):
    manifest_path = write_job_manifest(tmp_test_directory, "job-000001", 1)
    manifest = load_manifest(manifest_path)

    with pytest.raises(ValueError, match="lists no files"):
        group_selected_files([manifest], file_type=CORSIKA_SOFTWARE)


def test_group_selected_files_resolves_first_common_file_type(tmp_test_directory):
    manifest = load_manifest(write_job_manifest(tmp_test_directory, "job-000001", 1))
    listed = manifest.data["files"]

    groups = group_selected_files([manifest], file_type=("eventio", "sim_telarray"))

    assert [path.name for path in groups[0].file_paths] == [
        Path(name).name for name in listed["sim_telarray"]
    ]
    with pytest.raises(ValueError, match="lists no files of type 'eventio'"):
        group_selected_files([manifest], file_type=("eventio", CORSIKA_SOFTWARE))


def test_write_selection_file_and_summary(tmp_test_directory):
    group = ProductionFileGroup(
        configuration={"primary": "gamma"},
        run_numbers=[1, 3],
        file_paths=[Path("job-000001/file.simtel.zst")],
        missing_run_numbers=[2],
    )
    result = {
        "metadata_files_read": 3,
        "matching_jobs": 2,
        "configuration_groups": 1,
        "groups": [group],
        "missing_grid_points": [],
    }
    output_file = Path(tmp_test_directory) / "selection.yml"

    write_selection_file(result, output_file)

    assert "Missing runs: 2" in selection_summary(result)
    assert collect_data_from_file(output_file)["groups"][0]["files"] == [
        "job-000001/file.simtel.zst"
    ]


def test_normalize_for_comparison_handles_quantities_and_sequences():
    assert normalize_for_comparison(1 * u.m) == (1.0, "m")
    assert normalize_for_comparison([1 * u.m, (2 * u.s,)]) == ((1.0, "m"), ((2.0, "s"),))


def test_filter_manifests_supports_unqualified_configuration_keys():
    manifest = ProductionManifest(
        path=Path("manifest.yml"),
        data={"configuration": {"primary": "gamma"}},
    )

    assert filter_manifests([manifest], ["primary=gamma"]) == [manifest]
    assert _get_dotted_value({"configuration": {}}, "configuration.primary") is None
    assert not filter_manifests([manifest], ["missing=value"])


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (None, "expected a mapping"),
        ({}, "missing 'schema_version'"),
        (
            {
                "schema_version": "9.9.9",
                "product_type": "custom",
                "status": "complete",
                "configuration": {},
                "files": {},
            },
            "Unsupported production metadata schema",
        ),
        (
            {
                "schema_version": "1.0.0",
                "product_type": "custom",
                "status": "running",
                "configuration": {},
                "files": {},
            },
            "not complete",
        ),
        (
            {
                "schema_version": "1.0.0",
                "product_type": "custom",
                "status": "complete",
                "configuration": [],
                "files": {},
            },
            "configuration is not a mapping",
        ),
        (
            {
                "schema_version": "2.0.0",
                "product_type": "simulate_prod_job",
                "status": "complete",
                "configuration": {},
                "files": {},
            },
            "configuration.run_number",
        ),
        (
            {
                "schema_version": "1.0.0",
                "product_type": "custom",
                "status": "complete",
                "configuration": {},
                "files": [],
            },
            "files is not a mapping",
        ),
    ],
)
def test_validate_manifest_structure_rejects_malformed_data(data, message, tmp_test_directory):
    with pytest.raises(ValueError, match=message):
        _validate_manifest_structure(data, Path(tmp_test_directory) / "manifest.yml")


@pytest.mark.parametrize("selection", ["missing_separator", "=value"])
def test_parse_selection_rejects_invalid_syntax(selection):
    with pytest.raises(ValueError, match="Selection"):
        _parse_selection(selection)


def test_quantity_selection_rejects_invalid_expected_quantity():
    assert not _quantity_matches({"value": 1, "unit": "m"}, "not-a-quantity")


def test_manifest_path_and_file_suffix_validation(tmp_test_directory):
    with pytest.raises(ValueError, match="must be relative"):
        resolve_relative_manifest_path(tmp_test_directory, "/absolute/file.simtel.zst")
    with pytest.raises(ValueError, match="suffix is inconsistent"):
        _validate_file_type(Path(tmp_test_directory) / "file.txt", "sim_telarray", "manifest.yml")


@pytest.mark.parametrize(
    ("file_type", "suffix"),
    [
        ("reduced_event_data", ".reduced_event_data.fits.zst"),
        ("sim_telarray", ".simtel"),
        (SIM_TELARRAY_LOG_TYPE, ".simtel.log"),
        (SIM_TELARRAY_LOG_TYPE, ".simtel.err"),
        ("sim_telarray_histogram", ".hdata"),
        (CORSIKA_SOFTWARE, ".corsika"),
        (CORSIKA_LOG_TYPE, ".corsika.log"),
        (CORSIKA_LOG_TYPE, ".corsika.err"),
        ("trigger_histograms", ".trigger_histograms.fits.zst"),
    ],
)
@pytest.mark.parametrize("compression", ["", ".gz", ".zst"])
def test_all_production_file_types_accept_compression_suffixes(
    file_type, suffix, compression, tmp_test_directory
):
    if suffix.endswith(".fits.zst") and compression:
        with pytest.raises(ValueError, match="suffix is inconsistent"):
            _validate_file_type(
                Path(tmp_test_directory) / f"run000001{suffix}{compression}",
                file_type,
                "manifest.yml",
            )
        return
    _validate_file_type(
        Path(tmp_test_directory) / f"run000001{suffix}{compression}",
        file_type,
        "manifest.yml",
    )


def test_filename_run_number_validation_allows_unencoded_names_and_rejects_mismatch():
    no_run_manifest = ProductionManifest(Path("manifest.yml"), {"configuration": {}})
    _validate_filename_run_number(Path("output.simtel"), no_run_manifest)
    run_manifest = ProductionManifest(Path("manifest.yml"), {"configuration": {"run_number": 2}})

    with pytest.raises(ValueError, match="Run number mismatch"):
        _validate_filename_run_number(Path("gamma_run000001.simtel"), run_manifest)


def test_production_file_type_and_quantity_helpers():
    assert _production_file_type(Path("file.simtel.zst")) == "sim_telarray"
    assert _production_file_type(Path("file.txt")) is None
    assert _quantity_matches({"value": 100, "unit": "GeV"}, "0.1 TeV")


def test_empty_selection_summary_has_no_missing_runs():
    result = {
        "metadata_files_read": 0,
        "matching_jobs": 0,
        "configuration_groups": 0,
        "groups": [],
        "missing_grid_points": [],
    }
    assert "Missing runs: none" in selection_summary(result)
    assert _missing_run_numbers([]) == []


@pytest.mark.parametrize(
    ("value", "expected", "matches"),
    [
        (["CTAO-North-Alpha"], "CTAO-North-Alpha", True),
        (["CTAO-North-Alpha", "CTAO-South-Alpha"], "CTAO-South-Alpha", True),
        (["CTAO-North-Alpha"], "CTAO-South-Alpha", False),
        ([], "CTAO-North-Alpha", False),
    ],
)
def test_selection_matches_list_members(value, expected, matches):
    assert values_match(value, expected) is matches


@pytest.mark.parametrize("software", [SIMTEL_SOFTWARE, CORSIKA_SOFTWARE])
def test_inventory_production_files_includes_stderr(tmp_test_directory, software):
    stderr = Path(tmp_test_directory) / f"run000001.{software}.err.gz"
    stderr.touch()
    key = SIM_TELARRAY_LOG_TYPE if software == SIMTEL_SOFTWARE else CORSIKA_LOG_TYPE
    assert inventory_production_files(tmp_test_directory) == {key: [stderr.name]}
