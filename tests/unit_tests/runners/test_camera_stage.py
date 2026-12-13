"""Tests for the obdeect camera stage (``obdeect camera run``) of the obdeect chain."""

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.camera.backends.obdeect import backend as obdeect_backend
from simtools.model_repository import obdeect_bundles
from simtools.runners import camera_stage
from simtools.runners.camera_stage import (
    LIGHT_SOURCE_TELESCOPE_ID,
    ObdeectCameraStage,
    _camera_fields,
    _camera_groups,
    _export_camera,
)
from simtools.runners.chain_spec import parse_chain
from simtools.runners.stages import STDIN, StageInputs, StreamTo, get_stage_class
from simtools.sim_events.file_info import validate_camera_output
from simtools.simulation_software.obdeect.streams import STREAM_TELESCOPE_ID_OFFSET
from simtools.utils.run_seeds import RunSeeds
from tests.unit_tests.builders.obdeect_camera import synthetic_camera_model

CameraStage = get_stage_class("obdeect_camera")
CAMERA_CHAIN = ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
FLASHER_CHAIN = ["obdeect_flasher", "obdeect_camera"]
SUFFIXES = {
    "obdeect_camera_events": ".simtel.zst",
    "obdeect_camera_model": ".camera.json",
    "stage_log": ".log",
    "stage_resources": ".resources.json",
}


def test_validate_camera_output_with_no_triggered_events(tmp_test_directory):
    from obdeect.camera import _core
    from zstandard import ZstdCompressor

    output = Path(tmp_test_directory) / "camera.simtel"
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(
            11,
            0,
            "",
            "",
            {
                "telescopes": [{"telescope": 1, "x": 0.0, "y": 0.0, "z": 0.0}],
                "groups": [],
                "pointing_azimuth": 0.0,
                "pointing_zenith": 0.0,
            },
        )
        writer.write_telescope(synthetic_camera_model(), 1)
    finally:
        writer.close()
    validate_camera_output([output])
    compressed = output.with_suffix(".simtel.zst")
    compressed.write_bytes(ZstdCompressor().compress(output.read_bytes()))
    validate_camera_output([compressed])


def test_validate_camera_output_rejects_missing_and_invalid_files(tmp_test_directory):
    output = Path(tmp_test_directory) / "camera.simtel"
    with pytest.raises(ValueError, match="No obdeect camera output"):
        validate_camera_output([])
    with pytest.raises(ValueError, match="camera output"):
        validate_camera_output([output])
    output.write_bytes(b"not eventio")
    with pytest.raises(ValueError, match="camera output"):
        validate_camera_output([output])


def test_validate_camera_output_rejects_mismatched_telescope_ids(tmp_test_directory):
    from obdeect.camera import _core

    output = Path(tmp_test_directory) / "camera.simtel"
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(
            11,
            0,
            "",
            "",
            {
                "telescopes": [{"telescope": 1, "x": 0.0, "y": 0.0, "z": 0.0}],
                "groups": [],
                "pointing_azimuth": 0.0,
                "pointing_zenith": 0.0,
            },
        )
        writer.write_telescope(synthetic_camera_model(), 2)
    finally:
        writer.close()
    with pytest.raises(ValueError, match="inconsistent telescope IDs"):
        validate_camera_output([output])


def test_validate_camera_output_rejects_truncated_event_payload(tmp_test_directory):
    from obdeect.camera import _core

    output = Path(tmp_test_directory) / "camera.simtel"
    config = {
        "telescopes": [{"telescope": 1, "x": 0.0, "y": 0.0, "z": 0.0}],
        "groups": [{"telescopes": [1], "multiplicity": 1, "window": 1.0}],
        "pointing_azimuth": 0.0,
        "pointing_zenith": 0.0,
    }
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(11, 0, "", "", config)
        writer.write_telescope(synthetic_camera_model(), 1)
        writer.write_event(
            1,
            config,
            [{"telescope": 1, "triggered": False, "time_origin": 0.0, "delay": 0.0}],
            [],
        )
    finally:
        writer.close()

    validate_camera_output([output])
    truncated = Path(tmp_test_directory) / "truncated.simtel"
    truncated.write_bytes(output.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Invalid obdeect camera output"):
        validate_camera_output([truncated])


class _RunFiles:
    """File naming of a run: ``<directory>/run<N><suffix>`` (stage files add the stage name)."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def _base(self, run_number):
        return "run" if run_number is None else f"run{run_number:06d}"

    def get_file_name(self, file_type, run_number=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory / f"{self._base(run_number)}{SUFFIXES[file_type]}"

    def get_stage_file_name(self, stage_name, file_type, run_number=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory / f"{self._base(run_number)}.{stage_name}{SUFFIXES[file_type]}"


class _FakeRepository:
    """Canonical repository stand-in: writes minimal bundles (the camera build is faked too)."""

    def write_telescope_bundles(self, model_version, telescope, output_dir):
        output = Path(output_dir)
        site = output / "OBS-North"
        for directory, name, document in (
            (output / telescope, telescope, {"parameters": {}}),
            (
                site,
                "OBS-North",
                {"parameters": {"conditions.night_sky.scaling": {"value": {"value": 1.0}}}},
            ),
            (output / "global", "global", {"parameters": {}}),
        ):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "model.json").write_text(
                json.dumps({"instrument": name, "model_version": model_version, **document}),
                encoding="utf-8",
            )
        return {"telescope": output / telescope, "site": site, "global": output / "global"}


def _fake_camera_model(
    telescope_bundle_dir,
    *,
    analog_step_ns,
    night_sky_scaling=None,
    nsb_autoscale=True,
    **_,
):
    """Camera model stand-in: named after the telescope; LSTN-02 has a different camera."""
    name = Path(telescope_bundle_dir).name
    model = synthetic_camera_model()
    model["name"] = name
    model["run"]["analog_step"] = analog_step_ns
    model["camera"]["digitiser"]["sampling_rate"] = 2.0 if name == "LSTN-02" else 1.0
    model["conditions"]["night_sky"]["airmass_scaling"] = {
        "airglow_fraction": 0.5 if nsb_autoscale else 0.0,
        "extinction_coefficient": 0.15,
    }
    rate = 1.0 if night_sky_scaling is None else night_sky_scaling
    layout = model["camera"]["pixels"]["layout"]
    layout["nsb_rate"] = [rate] * len(layout["id"])
    return model


@pytest.fixture(autouse=True)
def canonical_bundles(mocker):
    """Canonical bundles and the obdeect camera build of the camera stage, faked."""
    mocker.patch.object(
        obdeect_bundles.source, "repository_from_environment", return_value=_FakeRepository()
    )
    mocker.patch.object(obdeect_backend, "camera_model_from_bundle", side_effect=_fake_camera_model)
    mocker.patch(
        "simtools.camera.backends.obdeect.array_trigger.array_config_from_bundles",
        return_value={"groups": []},
    )


class _FakeBundle:
    """Bundle stand-in: writes a minimal model.json."""

    def __init__(self, instrument, parameters=None):
        self.instrument = instrument
        self.parameters = parameters or {}

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(
            json.dumps({"instrument": self.instrument, "parameters": self.parameters}),
            encoding="utf-8",
        )
        return directory


def _telescope(name, values=None, tables=None):
    """Telescope model stand-in: resolved values, tables and bundles of one telescope.

    LSTN-02 has a different camera (see ``_fake_camera_model``) and so a different camera input.
    """
    if values is None:
        values = {
            "telescope.camera.digitiser": {"rate": 2.0 if name == "LSTN-02" else 1.0},
            "telescope.camera.night_sky.pixel_rate": {"table": "nsb.ecsv"},
            "telescope.position": {"ground": {"x": int(name[-2:])}},
        }
    tables = tables or {"telescope.camera.night_sky.pixel_rate": "pixel_id pixel_rate\n0 0.2\n"}
    return SimpleNamespace(
        name=name,
        model_version="7.0.0",
        model_files_exported=True,
        site="North",
        bundles={
            "instrument": _FakeBundle(name),
            "site": _FakeBundle(
                "OBS-North", {"conditions.night_sky.scaling": {"value": {"value": 1.0}}}
            ),
            "global": _FakeBundle("global"),
        },
        paths=lambda: sorted(values),
        value=lambda path: values[path],
        table_text=lambda path, field="table": tables[path],
    )


@pytest.fixture
def run_files(tmp_test_directory):
    return _RunFiles(Path(tmp_test_directory) / "output")


@pytest.fixture
def array_model():
    return SimpleNamespace(
        telescope_models={"LSTN-01": _telescope("LSTN-01"), "LSTN-02": _telescope("LSTN-02")},
        site_model=SimpleNamespace(site="North", get_nsb_integrated_flux=lambda: 0.2),
        layout_name="test",
        model_version="7.0.0",
        run_seeds=RunSeeds(11, 22),
    )


# The run files come from the calibration (light-source outputs are not in a run directory).
def _inputs(array_model, run_files, chain=CAMERA_CHAIN, light_source=True, args=None):
    return StageInputs(
        array_models=(array_model,),
        simulation_parameters=(SimpleNamespace(zenith_angle=20.0, azimuth_angle=180.0),),
        shower_configurations=(),
        args={} if args is None else args,
        context=None,
        chain=parse_chain(list(chain)),
        calibration=SimpleNamespace(runner_service=run_files) if light_source else None,
    )


@pytest.fixture
def stage(array_model, run_files):
    (stage,) = CameraStage.instances(_inputs(array_model, run_files))
    return stage


def _command_tokens(line):
    """Return the tokens of the obdeect camera command inside the accounting wrapper."""
    text = line.split(" && ")[0].split(" | ")[-1].removeprefix("{ ").split(" 2> ")[0]
    tokens = shlex.split(text)
    return tokens[tokens.index("camera") :]


def _option(tokens, name):
    """Return the values following every occurrence of an option."""
    return [tokens[index + 1] for index, token in enumerate(tokens) if token == name]


def test_stage_catalog_entry():
    assert CameraStage.name == "obdeect_camera"


def test_chains_with_camera_stage_are_valid():
    assert parse_chain(CAMERA_CHAIN).stages[-1] == "obdeect_camera"
    assert parse_chain(FLASHER_CHAIN).stages[-1] == "obdeect_camera"


def test_instances_take_pointing_and_seed(stage):
    assert stage.zenith_deg == pytest.approx(20.0)
    assert stage.azimuth_deg == pytest.approx(180.0)
    assert stage.seed == 22


def test_telescopes_with_one_camera_share_a_camera_model(array_model, run_files, mocker):
    array_model.telescope_models = {"LSTN-01": _telescope("LSTN-01")}
    mocker.patch.object(camera_stage, "files_of_run", return_value=run_files)
    (stage,) = CameraStage.instances(_inputs(array_model, run_files, light_source=False))
    assert len(stage.cameras) == 1
    assert set(stage.telescope_cameras.values()) == {0}


def test_mixed_array_has_one_camera_per_distinct_camera(array_model, run_files, mocker):
    mocker.patch.object(camera_stage, "files_of_run", return_value=run_files)
    (stage,) = CameraStage.instances(_inputs(array_model, run_files, light_source=False))
    assert len(stage.cameras) == 2
    assert stage.telescope_cameras == {
        STREAM_TELESCOPE_ID_OFFSET: 0,
        STREAM_TELESCOPE_ID_OFFSET + 1: 1,
    }
    assert [model["name"] for model in stage.cameras] == ["LSTN-01", "LSTN-02"]


def test_instances_use_analog_step_options(array_model, run_files):
    chain = parse_chain([*CAMERA_CHAIN[:-1], "obdeect_camera:analog_step_ns=0.25"])
    inputs = _inputs(array_model, run_files)
    inputs = StageInputs(**{**inputs.__dict__, "chain": chain})
    (stage,) = CameraStage.instances(inputs)
    assert stage.cameras[0]["run"]["analog_step"] == pytest.approx(0.25)


def test_array_without_telescopes_is_an_error(array_model, run_files):
    array_model.telescope_models = {}
    with pytest.raises(ValueError, match="at least one telescope"):
        CameraStage.instances(_inputs(array_model, run_files))


def test_camera_groups_keep_the_telescope_ids():
    camera = _export_camera("LSTN-01", "7.0.0", 0.5, 0.0)
    cameras, telescope_cameras = _camera_groups({3: camera, 7: dict(camera, name="LSTN-07")})
    assert len(cameras) == 1
    assert telescope_cameras == {3: 0, 7: 0}


def test_prepare_runs_camera_with_one_model_per_telescope(stage, run_files):
    (line,) = stage.prepare(None, input_file="run000001.photon_stream.pst")
    tokens = _command_tokens(line)
    assert tokens[:3] == ["camera", "run", "run000001.photon_stream.pst"]
    assert tokens[tokens.index("--seed") + 1] == "22"
    assert "--nsb" in tokens
    assert "--output" not in tokens
    model_file = stage.camera_model_file(None, 0)
    expected = [f"{telescope}={model_file}" for telescope in sorted(stage.telescope_cameras)]
    assert _option(tokens, "--telescope-model") == expected
    eventio = _option(tokens, "--eventio")[0]
    events = run_files.get_file_name("obdeect_camera_events", run_number=None)
    assert eventio == str(events.with_suffix(""))
    assert line.endswith(f"&& zstd -q -f --rm {shlex.quote(eventio)}")


def test_prepare_writes_each_camera_model(stage):
    stage.prepare(None, input_file="photons.pst")
    for index, model in enumerate(stage.cameras):
        written = json.loads(stage.camera_model_file(None, index).read_text(encoding="utf-8"))
        assert written["name"] == model["name"]


def test_prepare_reads_a_streamed_input(stage):
    (line,) = stage.prepare(1, input_file=STDIN)
    assert _command_tokens(line)[2] == "-"


def test_prepare_requires_input(stage):
    with pytest.raises(ValueError, match="needs an input photon stream"):
        stage.prepare(1)


def test_prepare_rejects_downstream_stage(stage):
    with pytest.raises(ValueError, match="must end the chain"):
        stage.prepare(1, input_file=STDIN, output=StreamTo(("cat",)))


def test_file_list_records_the_run_files(stage):
    stage.prepare(1, input_file="photons.pst")
    assert set(stage.file_list) == {
        "obdeect_camera_output",
        "obdeect_camera_resources",
        "obdeect_camera_log",
        "obdeect_camera_camera_model",
    }


def test_light_source_run_uses_the_flasher_telescope_and_no_run_directory(array_model, run_files):
    array_model.telescope_models = {"MSTS-04": _telescope("MSTS-04")}
    array_model.run_seeds = RunSeeds(5, 6)
    inputs = _inputs(array_model, run_files, chain=FLASHER_CHAIN, light_source=True)
    inputs = StageInputs(
        **{
            **inputs.__dict__,
            "simulation_parameters": (SimpleNamespace(zenith_angle=0.0, azimuth_angle=0.0),),
        }
    )
    (stage,) = CameraStage.instances(inputs)
    assert stage.telescope_cameras == {LIGHT_SOURCE_TELESCOPE_ID: 0}
    assert stage.seed == 6
    assert stage.output_file(10).name == "run.simtel.zst"


def test_shower_outputs_are_in_the_run_directory(run_files):
    cameras = [_export_camera("LSTN-01", "7.0.0", 0.5, 0.0)]
    stage = ObdeectCameraStage(
        run_files,
        cameras,
        {STREAM_TELESCOPE_ID_OFFSET: 0},
        zenith_deg=20.0,
        azimuth_deg=180.0,
        seed=22,
        model_version="7.0.0",
    )
    assert stage.output_file(10).name == "run000010.simtel.zst"
    assert stage.camera_model_file(10, 0).name == "run000010.camera0.camera.json"


def test_stream_telescope_ids_of_a_shower_array(array_model):
    ids = camera_stage._stream_telescope_ids(array_model, light_source=False)
    assert sorted(ids.values()) == [STREAM_TELESCOPE_ID_OFFSET, STREAM_TELESCOPE_ID_OFFSET + 1]
    assert camera_stage._stream_telescope_ids(array_model, light_source=True) == {
        "LSTN-01": LIGHT_SOURCE_TELESCOPE_ID,
        "LSTN-02": LIGHT_SOURCE_TELESCOPE_ID,
    }


def test_camera_seed_uses_run_and_seed_file(array_model, run_files, tmp_test_directory):
    seed_file = Path(tmp_test_directory) / "seeds.txt"
    seed_file.write_text("# instrument seeds\n101\n202\n", encoding="utf-8")
    array_model.run_seeds = RunSeeds(5, 6, seed_file)
    (stage,) = CameraStage.instances(_inputs(array_model, run_files))
    seeds = [
        int(_option(_command_tokens(stage.prepare(n, input_file="photons.pst")[0]), "--seed")[0])
        for n in (1, 2, 3)
    ]
    assert len(set(seeds)) == 3
    assert seeds[0] == int(
        _option(_command_tokens(stage.prepare(1, input_file="photons.pst")[0]), "--seed")[0]
    )


def test_shower_camera_command_passes_array_trigger(stage):
    stage.array_config = {"schema": "obdeect.camera.array_trigger", "groups": []}
    (line,) = stage.prepare(1, input_file="photons.pst")
    config_file = Path(_option(_command_tokens(line), "--array-config")[0])
    assert json.loads(config_file.read_text(encoding="utf-8")) == stage.array_config


def test_export_array_trigger_uses_the_bundles_of_the_layout(array_model, mocker):
    array_config = mocker.patch(
        "simtools.camera.backends.obdeect.array_trigger.array_config_from_bundles",
        return_value={"groups": []},
    )
    assert camera_stage._export_array_trigger(array_model) == {"groups": []}
    bundles, name = array_config.call_args.args[0], array_config.call_args.kwargs["name"]
    assert name == "test"
    assert [telescope.name for telescope, _ in bundles] == ["LSTN-01", "LSTN-02"]


def test_camera_model_uses_nsb_factor_and_autoscale_setting():
    plain = _export_camera("LSTN-01", "7.0.0", 0.5, 0.0)
    assert plain["conditions"]["night_sky"]["airmass_scaling"]["airglow_fraction"] == pytest.approx(
        0.5
    )
    scaled = _export_camera("LSTN-01", "7.0.0", 0.5, 0.0, nsb_factor=2.0, nsb_autoscale=False)
    assert scaled["conditions"]["night_sky"]["airmass_scaling"][
        "airglow_fraction"
    ] == pytest.approx(0.0)
    kwargs = obdeect_backend.camera_model_from_bundle.call_args.kwargs
    assert kwargs["night_sky_scaling"] == pytest.approx(2.0)
    assert kwargs["nsb_autoscale"] is False


def test_export_camera_exports_identical_telescopes_once():
    identical = _telescope("LSTN-03")
    identical.value = _telescope("LSTN-01").value
    other = _telescope("LSTN-02")
    exported = {}
    cameras = [
        _export_camera(model.name, "7.0.0", 0.5, 0.0, model=model, exported=exported)
        for model in (_telescope("LSTN-01"), identical, other)
    ]
    assert obdeect_backend.camera_model_from_bundle.call_count == 2
    assert len(exported) == 2
    assert [camera["name"] for camera in cameras] == ["LSTN-01", "LSTN-03", "LSTN-02"]
    assert [camera["provenance"]["telescope"] for camera in cameras] == [
        "LSTN-01",
        "LSTN-03",
        "LSTN-02",
    ]
    assert _camera_fields(cameras[0]) == _camera_fields(cameras[1])


def test_camera_key_ignores_the_position_and_compares_table_content():
    first = _telescope("LSTN-01")
    moved = _telescope("LSTN-03")
    moved.value = lambda path: (
        {"ground": {"x": 99}} if path == "telescope.position" else first.value(path)
    )
    settings = {"analog_step_ns": 0.5}
    assert camera_stage._camera_key(first, "7.0.0", settings) == camera_stage._camera_key(
        moved, "7.0.0", settings
    )
    other_table = _telescope(
        "LSTN-01",
        tables={"telescope.camera.night_sky.pixel_rate": "pixel_id pixel_rate\n0 0.3\n"},
    )
    assert camera_stage._camera_key(first, "7.0.0", settings) != camera_stage._camera_key(
        other_table, "7.0.0", settings
    )
    assert camera_stage._camera_key(first, "7.0.0", settings) != camera_stage._camera_key(
        first, "7.0.0", {"analog_step_ns": 0.25}
    )


def test_table_fields_of_nested_record_values():
    value = {"table": "a.ecsv", "shaping": {"table": "b.ecsv"}, "items": [{"table": "c.ecsv"}]}
    assert camera_stage._table_fields(value) == ["table", "shaping.table", "items.table"]


def test_simulation_metadata_names_array_site_and_telescopes(array_model):
    metadata = camera_stage._simulation_metadata(array_model, {"LSTN-01": 1, "LSTN-02": 2})
    assert metadata["global"]["array_config_name"] == "test"
    assert metadata["global"]["array_config_version"] == "7.0.0"
    assert metadata["global"]["site_config_name"] == "North"
    assert metadata["global"]["nsb_integrated_flux"] == pytest.approx(0.2)
    assert metadata["global"]["simtools_version"]
    assert metadata["telescopes"] == {
        1: {"optics_config_variant": "LSTN-01", "camera_config_variant": "LSTN-01"},
        2: {"optics_config_variant": "LSTN-02", "camera_config_variant": "LSTN-02"},
    }


def test_simulation_metadata_without_telescope_names_for_shared_ids(array_model):
    """Light-source runs give all telescopes one stream id: no per-telescope names."""
    metadata = camera_stage._simulation_metadata(array_model, {"LSTN-01": 1, "LSTN-02": 1})
    assert metadata["telescopes"] == {}


def test_simulation_metadata_of_light_array_without_layout(array_model):
    """The array model of a light-source run (LightArray) has no layout name."""
    del array_model.layout_name
    metadata = camera_stage._simulation_metadata(array_model, {"MSTS-04": 1})
    assert metadata["global"]["array_config_name"] is None


def test_simulation_metadata_adds_dependency_provenance(array_model, mocker):
    mocker.patch.object(
        camera_stage.dependencies,
        "get_dependency_metadata",
        return_value={"simtools_git_revision": "abc123"},
    )
    metadata = camera_stage._simulation_metadata(array_model, {"LSTN-01": 1}, context="context")
    assert metadata["global"]["simtools_git_revision"] == "abc123"


def test_installed_version_of_missing_distribution():
    assert camera_stage._installed_version("simtools-no-such-distribution") is None


def test_prepare_writes_metadata_file_for_eventio_output(stage):
    (line,) = stage.prepare(None, input_file="run000001.photon_stream.pst")
    (metadata_path,) = _option(_command_tokens(line), "--metadata")
    metadata_file = Path(metadata_path)
    assert metadata_file.name.endswith(".metadata.json")
    assert json.loads(metadata_file.read_text(encoding="utf-8")) == json.loads(
        json.dumps(stage.metadata)
    )
    # The stage fixture is a light-source run (one stream id for all telescopes): no names.
    assert stage.metadata["telescopes"] == {}
