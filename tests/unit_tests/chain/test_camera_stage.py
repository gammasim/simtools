"""Tests for the obdeect camera stage (``obdeect camera run``) of the obdeect chain."""

import json
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import pytest

from simtools.chain import camera_stage
from simtools.chain.camera_stage import (
    LIGHT_SOURCE_TELESCOPE_ID,
    ObdeectCameraStage,
    _camera_fields,
    _camera_groups,
    _export_camera,
    _trace_length_ns,
    _with_skip_cuts,
)
from simtools.chain.chain_spec import parse_chain
from simtools.chain.stages import STDIN, StageInputs, StreamTo, get_stage_class
from simtools.model.nsb import NsbSettings, airmass_scale
from simtools.sim_events.file_info import validate_camera_output
from simtools.sim_events.simulation_parameters import SimulationParameters
from simtools.simulation_software.obdeect.streams import STREAM_TELESCOPE_ID_OFFSET
from simtools.utils.run_seeds import RunSeeds, derive_seed
from tests.unit_tests.builders.obdeect_camera import (
    camera_parameters,
    camera_tables,
    export_camera_model,
    read_table_stub,
    scalar_entry,
)

CameraStage = get_stage_class("obdeect_camera")
CAMERA_CHAIN = ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
FLASHER_CHAIN = ["obdeect_flasher", "obdeect_optics", "obdeect_camera"]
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
        writer.write_telescope(export_camera_model(), 1)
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


def test_validate_camera_output_rejects_corrupt_gzip(tmp_test_directory):
    output = Path(tmp_test_directory) / "camera.simtel.gz"
    output.write_bytes(b"\x1f\x8bcorrupt")
    with pytest.raises(ValueError, match="Invalid obdeect camera output"):
        validate_camera_output([output])


def test_validate_camera_output_propagates_read_errors(tmp_test_directory):
    """A denied read says nothing about the output and must not be reported as invalid."""
    output = Path(tmp_test_directory) / "camera.simtel"
    output.write_bytes(b"not eventio")
    output.chmod(0)
    try:
        if os.access(output, os.R_OK):
            pytest.skip("File permissions are not enforced for this user.")
        with pytest.raises(PermissionError):
            validate_camera_output([output])
    finally:
        output.chmod(0o600)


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
        writer.write_telescope(export_camera_model(), 2)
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
        writer.write_telescope(export_camera_model(), 1)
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


def _telescope(name, parameters=None, configuration=None):
    """Telescope model with the camera parameters of the test builder."""
    parameters = camera_parameters() if parameters is None else parameters
    configuration = {} if configuration is None else configuration
    return SimpleNamespace(
        name=name,
        model_version="7.0.0",
        model_files_exported=True,
        parameters=parameters,
        get_simulation_software_parameters=lambda software: (
            configuration if software == "sim_telarray" else None
        ),
        model_reader=SimpleNamespace(get_parameter_table=read_table_stub(camera_tables())),
    )


@pytest.fixture
def run_files(tmp_test_directory):
    return _RunFiles(Path(tmp_test_directory) / "output")


@pytest.fixture
def array_model():
    return SimpleNamespace(
        telescope_models={"LSTN-01": _telescope("LSTN-01"), "LSTN-02": _telescope("LSTN-02")},
        site_model=SimpleNamespace(
            get_simulation_software_parameters=lambda _: {},
            parameters={},
            site="North",
            get_nsb_integrated_flux=lambda: 0.2,
        ),
        layout_name="test-layout",
        model_version="7.0.0",
        run_seeds=RunSeeds(11, 22),
    )


# The run files come from the calibration (light-source outputs are not in a run directory).
def _inputs(array_model, run_files, chain=CAMERA_CHAIN, light_source=True):
    return StageInputs(
        array_models=(array_model,),
        simulation_parameters=(SimpleNamespace(zenith_angle=20.0, azimuth_angle=180.0),),
        shower_configurations=(),
        args={},
        context=None,
        chain=parse_chain(list(chain)),
        calibration=SimpleNamespace(runner_service=run_files),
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
    return [tokens[i + 1] for i, token in enumerate(tokens) if token == name]


def test_stage_catalog_entry():
    assert CameraStage.consumes == ("photons_camera",)
    assert CameraStage.produces == "camera_events"
    assert CameraStage.streams is True


def test_chains_with_camera_stage_are_valid():
    assert parse_chain(CAMERA_CHAIN).stages[-1] == "obdeect_camera"
    assert parse_chain(FLASHER_CHAIN).stages[-1] == "obdeect_camera"


def test_chain_does_not_need_sim_telarray():
    assert "sim_telarray" not in parse_chain(CAMERA_CHAIN).stages


def test_instances_take_pointing_and_seed(stage):
    assert stage.zenith_deg == pytest.approx(20.0)
    assert stage.azimuth_deg == pytest.approx(180.0)
    assert stage.seed == 22


def test_telescopes_with_one_camera_share_a_camera_model(stage):
    assert len(stage.cameras) == 1
    assert set(stage.telescope_cameras.values()) == {0}


def test_mixed_array_has_one_camera_per_distinct_camera():
    other = camera_parameters()
    other["photon_delay"] = {**other["photon_delay"], "value": other["photon_delay"]["value"] + 1}
    exports = {
        STREAM_TELESCOPE_ID_OFFSET: _export_camera(_telescope("LSTN-01"), "7.0.0", 0.5, 0.0),
        STREAM_TELESCOPE_ID_OFFSET + 1: _export_camera(
            _telescope("LSTN-02", other), "7.0.0", 0.5, 0.0
        ),
    }
    cameras, telescope_cameras = _camera_groups(exports)
    assert len(cameras) == 2
    assert telescope_cameras == {STREAM_TELESCOPE_ID_OFFSET: 0, STREAM_TELESCOPE_ID_OFFSET + 1: 1}
    assert [model["name"] for model in cameras] == ["LSTN-01", "LSTN-02"]


def test_instances_use_analog_step_options(array_model, run_files):
    chain = parse_chain([*CAMERA_CHAIN[:-1], "obdeect_camera:analog_step_ns=0.25"])
    inputs = _inputs(array_model, run_files)
    inputs = StageInputs(**{**inputs.__dict__, "chain": chain})
    (stage,) = CameraStage.instances(inputs)
    assert stage.cameras[0]["electronics"]["analog_step"] == pytest.approx(0.25)


def test_array_without_telescopes_is_an_error(array_model, run_files):
    array_model.telescope_models = {}
    with pytest.raises(ValueError, match="at least one telescope"):
        CameraStage.instances(_inputs(array_model, run_files))


def test_trace_length_is_readout_bins_over_sampling_rate():
    parameters = camera_parameters()
    expected = parameters["fadc_bins"]["value"] / (parameters["fadc_mhz"]["value"] * 1e-3)
    assert _trace_length_ns(parameters) == pytest.approx(expected)


def test_camera_groups_keep_the_telescope_ids():
    camera = _export_camera(_telescope("LSTN-01"), "7.0.0", 0.5, 0.0)
    cameras, telescope_cameras = _camera_groups({3: camera, 7: dict(camera, name="LSTN-07")})
    assert len(cameras) == 1
    assert telescope_cameras == {3: 0, 7: 0}


def test_prepare_runs_camera_with_one_model_per_telescope(stage, run_files):
    (line,) = stage.prepare(None, input_file="run000001.photon_stream.pst")
    tokens = _command_tokens(line)
    assert tokens[:3] == ["camera", "run", "run000001.photon_stream.pst"]
    assert tokens[tokens.index("--seed") + 1] == str(derive_seed(22, "camera"))
    assert "--nsb" in tokens
    assert "--output" not in tokens
    model_file = stage.camera_model_file(None, 0)
    expected = [f"{telescope}={model_file}" for telescope in sorted(stage.telescope_cameras)]
    assert _option(tokens, "--telescope-model") == expected
    eventio = _option(tokens, "--eventio")[0]
    events = run_files.get_file_name("obdeect_camera_events", run_number=None)
    assert eventio == str(events.with_suffix(""))
    assert line.endswith(f"&& zstd -q -f --rm {shlex.quote(eventio)}")


def test_prepare_writes_each_camera_model(array_model, run_files):
    other = camera_parameters()
    other["photon_delay"] = {**other["photon_delay"], "value": other["photon_delay"]["value"] + 1}
    array_model.telescope_models["LSTN-02"] = _telescope("LSTN-02", other)
    (stage,) = CameraStage.instances(_inputs(array_model, run_files))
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


def test_shower_outputs_are_in_the_run_directory(run_files, array_model):
    cameras = [_export_camera(_telescope("LSTN-01"), "7.0.0", 0.5, 0.0)]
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


def test_camera_seed_without_seed_file_depends_on_run(stage):
    seeds = [
        _option(_command_tokens(stage.prepare(n, input_file="photons.pst")[0]), "--seed")[0]
        for n in (1, 2)
    ]

    assert seeds[0] != seeds[1]
    assert seeds[0] == str(derive_seed(22, "camera", 1))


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


def test_export_array_trigger_uses_layout_and_atmosphere(tmp_test_directory, run_context):
    directory = Path(tmp_test_directory)
    (directory / "profile.dat").write_text(
        "0 1 1 0.0003 1 1 1\n4 1 1 0.0001 1 1 1\n", encoding="utf-8"
    )
    trigger = {
        "name": "LSTN_array",
        "multiplicity": {"value": 2},
        "width": {"value": 120, "unit": "ns"},
        "min_separation": {"value": 30, "unit": "m"},
    }
    site_values = {
        "atmospheric_profile": "profile.dat",
        "atmospheric_transmission": "trans.dat",
        "array_triggers": [trigger],
    }
    site = SimpleNamespace(
        site="North",
        model_version="6.0.2",
        model_files_exported=True,
        config_file_directory=directory,
        get_parameter_value=site_values.__getitem__,
        get_parameter_value_with_unit=lambda name: 2000 * u.m,
    )

    def telescope(x):
        values = {
            "array_element_position_ground": [x, 0, 0] * u.m,
            "focal_length": 2800 * u.cm,
            "mirror_offset": 90 * u.cm,
            "focus_offset": [5 * u.cm, 0 * u.deg, 0 * u.one, 0 * u.one],
        }
        return SimpleNamespace(
            get_parameter_value_with_unit=values.__getitem__,
            get_parameter_value=lambda name: [5, 0, 0, 0],
        )

    array = SimpleNamespace(
        site_model=site,
        layout_name="test",
        telescope_models={"LSTN-01": telescope(0), "LSTN-02": telescope(50)},
    )
    config = camera_stage._export_array_trigger(array, run_context)
    assert [t["telescope"] for t in config["telescopes"]] == [1, 2]
    assert config["telescopes"][1]["x"] == 50
    assert config["groups"][0]["multiplicity"] == 2
    assert config["groups"][0]["min_separation"] == 30


def test_export_array_trigger_keeps_profiles_of_sites_and_model_versions(
    ecsv_atmosphere_models, run_context
):
    """Sites and model versions sharing an output directory keep their own profiles."""
    for case in ecsv_atmosphere_models:
        site_model = case.array_model.site_model
        site_model.parameters["array_triggers"] = {"value": [], "type": "dict", "unit": None}
        camera_stage._export_array_trigger(
            SimpleNamespace(site_model=site_model, layout_name="test", telescope_models={}),
            run_context,
        )

    profiles = run_context.paths.get_output_directory().rglob("atmosphere-profile.dat")
    altitudes = [
        float(profile.read_text(encoding="utf-8").splitlines()[-1].split()[0])
        for profile in profiles
    ]
    assert sorted(altitudes) == pytest.approx([case.altitude for case in ecsv_atmosphere_models])


def test_camera_model_carries_simtools_scaled_nsb():
    parameters = camera_parameters()
    parameters["nsb_autoscale_airmass"] = scalar_entry([0.5, 0.15])
    telescope = _telescope("LSTN-01", parameters)
    settings = NsbSettings(zenith_angle=60.0, manual_factor=None, autoscale=True)
    plain = _export_camera(telescope, "7.0.0", 0.5, 0.0)
    scaled = _export_camera(telescope, "7.0.0", 0.5, 0.0, nsb=(settings, 1.0))
    expected = airmass_scale(60.0, 0.5, 0.15)
    assert scaled["electronics"]["nsb_autoscale_airmass"] == [0.0, 0.15]
    assert scaled["pixels"]["nsb_rate"][0] == pytest.approx(
        plain["pixels"]["nsb_rate"][0] * expected
    )


def test_export_camera_takes_the_skip_cuts_of_the_sim_telarray_configuration():
    """min_photons, min_photoelectrons and store_photoelectrons are sim_telarray configuration."""
    configuration = {
        "min_photons": {"value": 450.0},
        "min_photoelectrons": {"value": 30},
        "store_photoelectrons": {"value": 26},
    }
    camera = _export_camera(_telescope("LSTN-01", configuration=configuration), "7.0.0", 0.5, 0.0)
    assert camera["trigger"]["min_photons"] == pytest.approx(450.0)
    assert camera["trigger"]["min_photoelectrons"] == 30
    assert camera["trigger"]["store_photoelectrons"] == 26
    without = _export_camera(_telescope("LSTN-01"), "7.0.0", 0.5, 0.0)
    assert without["trigger"]["min_photons"] == pytest.approx(0.0)
    assert without["trigger"]["min_photoelectrons"] == 0
    assert "store_photoelectrons" not in without["trigger"]


def test_with_skip_cuts_adds_only_the_skip_cut_parameters():
    configuration = {
        "min_photons": {"value": 450.0},
        "min_photoelectrons": {"value": 30},
        "store_photoelectrons": {"value": 26},
        "trigger_telescopes": {"value": 2},
    }
    parameters = {"mirror_class": {"value": 1}}
    result = _with_skip_cuts(_telescope("LSTN-01", configuration=configuration), parameters)
    assert result == {
        "mirror_class": {"value": 1},
        "min_photons": {"value": 450.0},
        "min_photoelectrons": {"value": 30},
        "store_photoelectrons": {"value": 26},
    }
    assert parameters == {"mirror_class": {"value": 1}}


def test_with_skip_cuts_takes_the_configured_cuts_only():
    configuration = {"min_photoelectrons": {"value": 10}}
    result = _with_skip_cuts(_telescope("LSTN-01", configuration=configuration), {})
    assert result == {"min_photoelectrons": {"value": 10}}


def test_with_skip_cuts_configuration_overrides_instrument_parameter():
    telescope = _telescope("LSTN-01", configuration={"min_photons": {"value": 50.0}})
    result = _with_skip_cuts(telescope, {"min_photons": {"value": 0.0}, "x": {"value": 1}})
    assert result == {"min_photons": {"value": 50.0}, "x": {"value": 1}}


@pytest.mark.parametrize("configuration", [{}, None])
def test_with_skip_cuts_without_configuration_keeps_parameters(configuration):
    telescope = _telescope("LSTN-01")
    telescope.get_simulation_software_parameters = lambda software: configuration
    parameters = {"mirror_class": {"value": 1}}
    assert _with_skip_cuts(telescope, parameters) == parameters


def test_simulation_metadata_names_array_site_and_telescopes(array_model):
    metadata = camera_stage._simulation_metadata(array_model, {"LSTN-01": 1, "LSTN-02": 2})
    assert metadata["global"]["array_config_name"] == "test-layout"
    assert metadata["global"]["array_config_version"] == "7.0.0"
    assert metadata["global"]["site_config_name"] == "North"
    assert metadata["global"]["nsb_integrated_flux"] == pytest.approx(0.2)
    assert metadata["global"]["simtools_version"]
    assert metadata["telescopes"] == {
        1: {
            "optics_config_variant": "LSTN-01",
            "camera_config_variant": "LSTN-01",
            "default_trigger": "AnalogSum",
            "asum_threshold": 200.0,
        },
        2: {
            "optics_config_variant": "LSTN-02",
            "camera_config_variant": "LSTN-02",
            "default_trigger": "AnalogSum",
            "asum_threshold": 200.0,
        },
    }


@pytest.mark.parametrize(
    ("trigger", "threshold"),
    [("Majority", "discriminator_threshold"), ("DigitalSum", "dsum_threshold")],
)
def test_trigger_metadata_records_active_threshold(trigger, threshold):
    parameters = {
        "default_trigger": {"value": trigger},
        "discriminator_threshold": {"value": 4.5},
        "dsum_threshold": {"value": 7},
        "asum_threshold": {"value": 200.0},
    }
    expected = {"discriminator_threshold": 4.5, "dsum_threshold": 7}[threshold]
    assert camera_stage._trigger_metadata(parameters) == {
        "default_trigger": trigger,
        threshold: expected,
    }


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"default_trigger": {"value": "Pulsar"}},
        {"default_trigger": {"value": "AnalogSum"}},
    ],
)
def test_trigger_metadata_empty_without_known_trigger_threshold(parameters):
    assert camera_stage._trigger_metadata(parameters) == {}


def test_simulation_metadata_without_telescope_names_for_shared_ids(array_model):
    """Light-source runs give all telescopes one stream id: no per-telescope names."""
    metadata = camera_stage._simulation_metadata(array_model, {"LSTN-01": 1, "LSTN-02": 1})
    assert metadata["telescopes"] == {}
    assert metadata["global"]["array_config_name"] == "test-layout"


def test_simulation_metadata_of_light_array_without_layout(array_model):
    """The array model of a light-source run (LightArray) has no layout name."""
    del array_model.layout_name
    array_model.telescope_models = {"MSTS-04": _telescope("MSTS-04")}
    metadata = camera_stage._simulation_metadata(array_model, {"MSTS-04": 1})
    assert metadata["global"]["array_config_name"] is None
    assert metadata["global"]["site_config_name"] == "North"


def test_simulation_metadata_adds_dependency_provenance(array_model, mocker):
    mocker.patch.object(
        camera_stage.provenance,
        "get_dependency_metadata",
        return_value={"simtools_git_revision": "abc123"},
    )
    metadata = camera_stage._simulation_metadata(array_model, {"LSTN-01": 1}, context="context")
    assert metadata["global"]["simtools_git_revision"] == "abc123"


def test_prepare_writes_metadata_file_for_eventio_output(stage, run_files):
    (line,) = stage.prepare(None, input_file="run000001.photon_stream.pst")
    tokens = _command_tokens(line)
    (metadata_path,) = _option(tokens, "--metadata")
    metadata_file = Path(metadata_path)
    assert metadata_file.name.endswith(".metadata.json")
    assert json.loads(metadata_file.read_text(encoding="utf-8")) == json.loads(
        json.dumps(stage.metadata)
    )
    # The stage fixture is a light-source run (one stream id for all telescopes): no names.
    assert stage.metadata["telescopes"] == {}
    assert stage.metadata["global"]["array_config_name"] == "test-layout"


def test_light_source_metadata_names_the_flasher_telescope(array_model):
    """A light-source run has one telescope, with stream id 1: its name is in the metadata."""
    array_model.telescope_models = {"MSTS-04": _telescope("MSTS-04")}
    telescope_ids = camera_stage._stream_telescope_ids(array_model, light_source=True)
    metadata = camera_stage._simulation_metadata(array_model, telescope_ids)
    assert metadata["telescopes"] == {
        camera_stage.LIGHT_SOURCE_TELESCOPE_ID: {
            "optics_config_variant": "MSTS-04",
            "camera_config_variant": "MSTS-04",
            "default_trigger": "AnalogSum",
            "asum_threshold": 200.0,
        }
    }


def test_export_camera_exports_identical_telescopes_once(monkeypatch):
    calls = []
    real_backend = camera_stage.get_backend("obdeect")

    class CountingBackend(real_backend):
        def export(self, request):
            calls.append(request.telescope_name)
            return super().export(request)

    monkeypatch.setattr(camera_stage, "get_backend", lambda _name: CountingBackend)
    other = camera_parameters()
    other["photon_delay"] = {**other["photon_delay"], "value": other["photon_delay"]["value"] + 1}
    named = {
        name: entry if entry.get("file") else {**entry, "instrument": "LSTN-02"}
        for name, entry in camera_parameters().items()
    }
    named["array_element_position_ground"] = {"value": [1.0, 2.0, 3.0], "instrument": "LSTN-02"}
    telescopes = [_telescope("LSTN-01"), _telescope("LSTN-02", named), _telescope("LSTN-03", other)]
    exported = {}
    cached = [_export_camera(t, "7.0.0", 0.5, 0.0, exported=exported) for t in telescopes]
    assert calls == ["LSTN-01", "LSTN-03"]
    assert len(exported) == 2
    for telescope, model in zip(telescopes, cached):
        assert _camera_fields(model) == _camera_fields(_export_camera(telescope, "7.0.0", 0.5, 0.0))
    assert [model["name"] for model in cached] == ["LSTN-01", "LSTN-02", "LSTN-03"]
    assert cached[1]["provenance"]["telescope"] == "LSTN-02"
    assert cached[0]["provenance"]["telescope"] == "LSTN-01"


def test_export_camera_keeps_instrument_of_file_parameters():
    """Files of the same name under different instruments are different tables: no reuse."""
    other_instrument = camera_parameters()
    other_instrument["camera_pixel_layout"] = {
        **other_instrument["camera_pixel_layout"],
        "instrument": "LSTN-02",
    }
    telescopes = [_telescope("LSTN-01"), _telescope("LSTN-02", other_instrument)]
    exported = {}
    for telescope in telescopes:
        _export_camera(telescope, "7.0.0", 0.5, 0.0, exported=exported)
    assert len(exported) == 2


def _pedestal_inputs(array_model, run_context, chain=("obdeect_camera",), **args):
    """Inputs of a pedestal run: no CORSIKA configuration, no light source."""
    array_model.site = "North"
    args = {"run_mode": "pedestals", "number_of_events": 200, **args}
    parameters = SimulationParameters.from_args(
        {"run_mode": args["run_mode"], "zenith_angle": 20.0 * u.deg}, 1, array_model.site_model
    )
    return StageInputs(
        array_models=(array_model,),
        simulation_parameters=(parameters,),
        shower_configurations=(None,),
        args=args,
        context=run_context,
        chain=parse_chain(list(chain)),
    )


@pytest.mark.parametrize(("run_mode", "with_nsb"), [("pedestals", True), ("pedestals_dark", False)])
def test_pedestal_command(array_model, run_context, run_mode, with_nsb):
    inputs = _pedestal_inputs(array_model, run_context, run_mode=run_mode, stars="none")
    (stage,) = CameraStage.instances(inputs, label="test")
    (line,) = stage.prepare(1)

    tokens = _command_tokens(line)
    # no positional argument: obdeect would read it as input photons
    assert tokens[:4] == ["camera", "run", "--seed", str(stage._seed_for_run(1))]
    assert _option(tokens, "--run-number") == ["1"]
    assert _option(tokens, "--telescope") == ["1", "2"]
    assert _option(tokens, "--pedestal-events") == ["200"]
    assert ("--nsb" in tokens) is with_nsb
    assert not {"--nsb-scale", "--array-config", "-i", "-"} & set(tokens)
    assert _option(tokens, "--pointing-zenith-deg") == ["20.0"]
    assert _option(tokens, "--pointing-azimuth-deg") == ["0.0"]
    assert [value.split("=")[0] for value in _option(tokens, "--telescope-model")] == ["1", "2"]
    metadata = json.loads(Path(_option(tokens, "--metadata")[0]).read_text(encoding="utf-8"))
    assert metadata["telescopes"]["1"]["optics_config_variant"] == "LSTN-01"

    # the output has the path of the sim_telarray chain, which the pedestal analysis reads
    output = stage.output_file(1)
    assert output.parts[-3:] == (
        "sim_telarray",
        "run000001",
        f"{run_mode}_run000001_za20deg_azm000deg_North_test-layout_7.0.0_test.simtel.zst",
    )
    assert _option(tokens, "--eventio") == [str(output.with_suffix(""))]
    assert stage.file_list["obdeect_camera_output"] == [output]
    assert line.endswith(shlex.join(["zstd", "-q", "-f", "--rm", str(output.with_suffix(""))]))


def test_pedestal_run_takes_no_input_photons(array_model, run_context):
    (stage,) = CameraStage.instances(_pedestal_inputs(array_model, run_context))

    with pytest.raises(ValueError, match="take no input photons"):
        stage.prepare(1, input_file="photons.pst")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"run_mode": "pedestals_nsb_only"}, "cannot simulate run mode 'pedestals_nsb_only'"),
        ({"run_mode": "pedestals_flasher_dc"}, "cannot simulate run mode"),
        ({"run_mode": None}, "needs input photons"),
        ({"stars": "stars.lis"}, "neither 'stars' nor 'write_hdata'"),
        ({"write_hdata": True}, "neither 'stars' nor 'write_hdata'"),
        ({"number_of_events": 0}, "positive integer"),
        ({"number_of_events": None}, "positive integer"),
    ],
)
def test_pedestal_run_rejects_unsupported_settings(array_model, run_context, args, message):
    with pytest.raises(ValueError, match=message):
        CameraStage.instances(_pedestal_inputs(array_model, run_context, **args))


def test_pedestal_run_mode_needs_the_camera_alone(array_model, run_context):
    inputs = _pedestal_inputs(array_model, run_context, chain=CAMERA_CHAIN)

    with pytest.raises(ValueError, match="needs simulation_software 'obdeect_camera'"):
        CameraStage.instances(inputs)
