"""Light-source and light-emission stages (model-free parts)."""

import dataclasses
import json
import shlex
from pathlib import Path

import astropy.units as u
import pytest

from simtools.runners import stages
from simtools.runners.chain_runner import ChainRunner
from simtools.runners.chain_spec import SimulationChain, parse_chain
from simtools.runners.light_source_stages import LightSourceStage
from simtools.runners.stages import StageInputs, StreamTo, get_stage_class
from simtools.simulation_software import light_sources

LIGHT_EMISSION_PHOTONS = "light_emission_photons"


PHOTONS_CAMERA = "photons_camera"


PHOTONS_SKY = "photons_sky"


FlasherSourceStage = get_stage_class("obdeect_flasher")


IlluminatorSourceStage = get_stage_class("obdeect_illuminator")


LightEmissionStage = get_stage_class("light_emission")


class _RunFiles:
    """File naming of a run: ``<directory>/run<N>.<stage>.pst``."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def get_stage_file_name(self, stage_name, file_type, run_number=None):
        assert file_type == "photon_stream"
        return self.directory / f"run{run_number:06d}.{stage_name}.pst"


_FLASHER = "MSFx-FlashCam"
_ILLUMINATOR = "ILLN-01"
_TELESCOPE = "MSTS-01"


def _q(value, unit):
    return {"value": value, "unit": unit}


def _telescope_records():
    focus = {
        "axial_offset": _q(0.0, "m"),
        "cosine_scale": _q(0.0, "m"),
        "sine_scale": _q(0.0, "m"),
        "reference_zenith_angle": _q(0.0, "deg"),
    }
    return {
        "telescope.position": {"ground": {"x": _q(0.0, "m"), "y": _q(0.0, "m"), "z": _q(0.0, "m")}},
        "telescope.positioner.axes_offsets": {
            "azimuth_to_elevation": _q(0.0, "m"),
            "elevation_to_optical": _q(0.0, "m"),
        },
        "telescope.optics.bounding_sphere": _q(15.0, "m"),
        "telescope.optics.type": {"selected": "single_mirror"},
        "telescope.optics.focal_surface": {"focal_length": _q(16.0, "m"), "focus_offset": focus},
        "telescope.optics.primary.type": {"selected": "segmented"},
        "telescope.optics.primary.segmented.dish": {
            "shape": "parabolic",
            "shape_length": _q(1.0, "m"),
            "vertex_offset": _q(0.5, "m"),
        },
        "telescope.camera.body": {
            "diameter": _q(2.4, "m"),
            "depth": _q(0.0, "m"),
            "shape": {"type": "circle"},
        },
        "telescope.camera.readout.window": {"bins": {"value": 40}, "offset": {"value": 0}},
    }


def _light_source_records(selected, position, **extra):
    return {
        "light_source.type": {"selected": selected},
        "light_source.position": position,
        "light_source.emission.photons_per_pulse": {"emitted": 1000},
        "light_source.emission.spectrum": {"type": "monochromatic", "wavelength": _q(355.0, "nm")},
        "light_source.emission.angular_distribution": {
            "type": "isotropic",
            "width": _q(0.0, "deg"),
        },
        "light_source.emission.pulse_shape": {"type": "gaussian", "width": _q(1.5, "ns")},
        "software.simtools.photon_bunch_size": {"value": 1},
        **extra,
    }


@pytest.fixture
def light_source_models(model_repository):
    """Add a telescope, a flasher and an illuminator to the in-memory model repository."""
    for path, value in _telescope_records().items():
        model_repository.set_record(_TELESCOPE, path, value)
    flasher = _light_source_records(
        "flat_fielding",
        {
            "frame": "primary_mirror_frame",
            "x": _q(0.02, "m"),
            "y": _q(0.0, "m"),
            "z": _q(3.0, "m"),
        },
    )
    illuminator = _light_source_records(
        "illuminator",
        {"ground": {"x": _q(110.0, "m"), "y": _q(0.0, "m"), "z": _q(0.0, "m")}},
        **{"light_source.positioner.emission_point": {"z": _q(5.0, "m")}},
    )
    for name, records in ((_FLASHER, flasher), (_ILLUMINATOR, illuminator)):
        for path, value in records.items():
            model_repository.set_record(name, path, value)
    return model_repository


@pytest.fixture
def light_source_context(run_context, light_source_models):
    """Run context of the unit-test model, with the instrument seed and simulation seed."""
    return run_context.replace(args={"simulation_seed": [3, 21]})


def _inputs(context, **args):
    base = {
        "site": "South",
        "model_version": "8.0.0",
        "telescope": _TELESCOPE,
        "number_of_events": 2,
        "run_number": 1,
    }
    return StageInputs(
        array_models=(),
        simulation_parameters=(),
        shower_configurations=(),
        args=base | args,
        context=context,
        calibration=type(
            "Calibration",
            (),
            {"runner_service": _RunFiles(context.paths.get_output_directory("light"))},
        ),
    )


def test_registered_stage_classes():
    for stage in (FlasherSourceStage, IlluminatorSourceStage):
        assert issubclass(stage, LightSourceStage)
        assert stage.consumes is None
        assert stage.streams is True
        assert stages.applied_factors_of(stage.name, {}) == frozenset()
    assert (FlasherSourceStage.spec.light_source, IlluminatorSourceStage.spec.light_source) == (
        "flasher",
        "illuminator",
    )
    assert FlasherSourceStage.produces == PHOTONS_CAMERA
    assert IlluminatorSourceStage.produces == PHOTONS_SKY


def test_stage_needs_one_telescope(light_source_context):
    inputs = _inputs(
        light_source_context,
        light_source=_FLASHER,
        telescope=None,
        telescopes=[_TELESCOPE, "MSTS-02"],
    )
    with pytest.raises(ValueError, match="exactly one telescope"):
        FlasherSourceStage.instances(inputs)
    inputs = _inputs(light_source_context, light_source=_FLASHER, telescope=None, telescopes=None)
    with pytest.raises(ValueError, match="exactly one telescope"):
        FlasherSourceStage.instances(inputs)


def test_flasher_stage_instance(light_source_context):
    inputs = _inputs(light_source_context, light_source=_FLASHER)
    (stage,) = FlasherSourceStage.instances(inputs, label="test")
    assert isinstance(stage.request, light_sources.FlasherRequest)
    assert stage.request.events == (2,)
    assert stage.request.photons == (1000,)
    assert stage.request.wavelength_nm == pytest.approx(355.0)
    assert stage.request.position_m == pytest.approx((0.02, 0.0, 2.5))
    assert stage.request.seed == 21  # Simulation seed.
    assert stage.file_token == "_MSTS-01_MSFx-FlashCam_355nm"
    assert stage.get_resources(runtime=3.0) == {"runtime": 3.0, "n_events": 2}
    assert stage.environment() == {}


def test_stage_resources_sum_events_of_all_photon_levels(light_source_context):
    inputs = _inputs(light_source_context, light_source=_FLASHER, flasher_photons="10,20")
    (stage,) = FlasherSourceStage.instances(inputs)
    assert stage.get_resources() == {"runtime": None, "n_events": 4}


def test_stage_options_take_precedence(light_source_context):
    inputs = _inputs(light_source_context, light_source=_FLASHER, number_of_events=2)
    chain = parse_chain(["obdeect_flasher:number_of_events=5,wavelength=355"])
    inputs = dataclasses.replace(inputs, chain=chain)
    (stage,) = FlasherSourceStage.instances(inputs)
    assert stage.request.events == (5,)
    assert stage.request.wavelength_nm == pytest.approx(355.0)


def test_illuminator_stage_instance(light_source_context):
    inputs = _inputs(
        light_source_context,
        light_source=_ILLUMINATOR,
        wavelength=[355.0 * u.nm],
        light_source_position=[0.0, 0.0, 100.0],
        light_source_pointing=[0.0, 0.0, -1.0],
    )
    (stage,) = IlluminatorSourceStage.instances(inputs)
    assert isinstance(stage.request, light_sources.IlluminatorRequest)
    assert stage.request.position_m == pytest.approx((0.0, 0.0, 100.0))
    assert stage.request.events == 2


def test_stage_rejects_other_light_source_type(light_source_context):
    inputs = _inputs(light_source_context, light_source=_ILLUMINATOR, wavelength=355.0 * u.nm)
    with pytest.raises(ValueError, match="is of type 'illuminator'"):
        FlasherSourceStage.instances(inputs)


def test_stage_accepts_single_telescope_list(light_source_context):
    inputs = _inputs(
        light_source_context, light_source=_FLASHER, telescope=None, telescopes=[_TELESCOPE]
    )
    assert FlasherSourceStage.instances(inputs)[0].file_token.startswith("_MSTS-01")


@pytest.fixture
def flasher_stage(light_source_context):
    inputs = _inputs(light_source_context, light_source=_FLASHER)
    return FlasherSourceStage.instances(inputs)[0]


def test_prepare_writes_file_without_stream(flasher_stage):
    (line,) = flasher_stage.prepare(5)
    tokens = shlex.split(line)
    assert tokens[1:3] == ["-m", "simtools.simulation_software.flasher_stream"]
    request = light_sources.flasher_request_from_json(tokens[tokens.index("--request") + 1])
    assert request.run_number == 5
    assert (request.telescope, request.site, request.model_version) == (
        _TELESCOPE,
        "South",
        "8.0.0",
    )
    assert request.instrument_seed == 3
    output = flasher_stage.output_file(5)
    assert tokens[tokens.index("--output") + 1] == str(output)
    assert output.name == "run000005.obdeect_flasher.pst"


def test_prepare_streams_to_downstream_command(flasher_stage):
    (line,) = flasher_stage.prepare(1, output=StreamTo(("obdeect-stream-to-simtel -",)))
    command, downstream = line.split(" | ")
    assert "--output" not in shlex.split(command)
    assert downstream == "obdeect-stream-to-simtel -"


def test_prepare_errors(flasher_stage):
    with pytest.raises(ValueError, match="does not read an input"):
        flasher_stage.prepare(1, input_file="in.pst")
    with pytest.raises(ValueError, match="pipes into one downstream command, got 2"):
        flasher_stage.prepare(1, output=StreamTo(("a", "b")))


def test_illuminator_prepare_builds_point_source_command(light_source_context):
    inputs = _inputs(
        light_source_context,
        light_source=_ILLUMINATOR,
        wavelength=355.0 * u.nm,
        executable="obdeect",
    )
    (stage,) = IlluminatorSourceStage.instances(inputs)
    tokens = shlex.split(stage.prepare(2)[0])
    assert tokens[0] == "obdeect"
    assert tokens[1:4] == ["sources", "run", "point-source"]
    telescope = next(token for token in tokens if token.startswith("--telescope="))
    assert len(telescope.removeprefix("--telescope=").split(",")) == 4


class _FakeDownstream:
    """Downstream stage consuming a product and streaming."""

    consumes = PHOTONS_CAMERA
    produces = "fake_product"
    streams = True
    name = "fake_downstream"
    file_list = None

    @classmethod
    def instances(cls, inputs, label=None):
        return [cls()]

    def prepare(self, run_number, input_file=None, output=None):
        return [f"fake-downstream {input_file}"]

    def environment(self):
        return {}


def test_chain_with_fake_downstream_stage(monkeypatch, light_source_context):
    monkeypatch.setitem(stages.registry(), "fake_downstream", _FakeDownstream)
    chain = SimulationChain(("obdeect_flasher", "fake_downstream"))
    assert chain.source == stages.LIGHT_SOURCE
    runner = ChainRunner(chain, _inputs(light_source_context, light_source=_FLASHER))
    script = runner.stages[0][0].work_directory / "run.sh"
    runner.prepare_run(1, script)
    lines = script.read_text(encoding="utf-8").splitlines()
    assert "simtools.simulation_software.flasher_stream" in lines[-1]
    assert lines[-1].endswith(" | fake-downstream -")


def test_flasher_worker_receives_resolved_model_source(light_source_context):
    source = {"type": "git", "repository": "https://example.test/models.git", "commit": "a" * 40}
    light_source_context.model_reader.source_config = source
    context = light_source_context.replace(
        args={**light_source_context.args, "overwrite_model_parameters": {}}
    )
    (stage,) = FlasherSourceStage.instances(_inputs(context, light_source=_FLASHER))
    tokens = shlex.split(stage.prepare(1)[0])
    environment = next(token for token in tokens if token.startswith("SIMTOOLS_FLASHER_CONTEXT="))
    payload = json.loads(Path(environment.split("=", 1)[1]).read_text(encoding="utf-8"))
    assert payload["model_source"] == source
    assert payload["overwrite_model_parameters"] == {}


def test_flasher_worker_without_model_source_has_no_context_file(flasher_stage):
    tokens = shlex.split(flasher_stage.prepare(1)[0])
    assert not any(token.startswith("SIMTOOLS_FLASHER_CONTEXT=") for token in tokens)


def test_chain_rejects_mismatching_products():
    with pytest.raises(ValueError, match="consumes None"):
        SimulationChain(("obdeect_illuminator", "obdeect_flasher"))


def _calibration_inputs(light_simulation):
    return StageInputs(
        array_models=(),
        simulation_parameters=(),
        shower_configurations=(),
        args={},
        context=light_simulation.context,
        calibration=light_simulation,
    )


def test_light_emission_stage_registered():
    assert stages.stages_software(["light_emission"]) == {"sim_telarray"}
    assert LightEmissionStage.consumes is None
    assert LightEmissionStage.produces == LIGHT_EMISSION_PHOTONS
    assert LightEmissionStage.streams is False
    assert stages.applied_factors_of("light_emission", {}) == frozenset()


def test_light_emission_stage_lines_are_those_of_the_run_command(light_simulation):
    (stage,) = LightEmissionStage.instances(_calibration_inputs(light_simulation))
    lines = stage.prepare(3)
    run_command = light_simulation.make_run_command()
    assert [f"{line}\n\n" for line in lines] == run_command[2:4]
    assert stage.output_file(3) == light_simulation.runner_service.get_file_name("iact_output")
    assert stage.environment() == {}
    assert stage.get_resources(runtime=2.0) == {"runtime": 2.0}


def test_light_emission_stage_needs_light_emission_simulation(run_context):
    inputs = StageInputs(
        array_models=(), simulation_parameters=(), shower_configurations=(), args={}
    )
    with pytest.raises(ValueError, match="needs a light-emission simulation"):
        LightEmissionStage.instances(inputs)


def test_light_emission_stage_cannot_stream_or_read(light_simulation):
    (stage,) = LightEmissionStage.instances(_calibration_inputs(light_simulation))
    with pytest.raises(ValueError, match="reads no input"):
        stage.prepare(1, input_file="photons.iact")
    with pytest.raises(ValueError, match="reads no input"):
        stage.prepare(1, output=StreamTo(("downstream",)))
