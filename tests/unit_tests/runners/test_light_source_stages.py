"""Light-source and light-emission stages (model-free parts)."""

from pathlib import Path

import pytest

from simtools.runners import stages
from simtools.runners.chain_spec import SimulationChain
from simtools.runners.light_source_stages import LightSourceStage
from simtools.runners.stages import StageInputs, StreamTo, get_stage_class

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


_FLASHER = "LSFN-design"


@pytest.fixture
def light_source_context(run_context):
    """Run context of the unit-test model, with the instrument seed and simulation seed."""
    return run_context.replace(args={"simulation_seed": [3, 21]})


def _inputs(context, **args):
    base = {
        "site": "North",
        "model_version": "8.0.0",
        "telescope": "LSTN-01",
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
        telescopes=["LSTN-01", "LSTN-02"],
    )
    with pytest.raises(ValueError, match="exactly one telescope"):
        FlasherSourceStage.instances(inputs)
    inputs = _inputs(light_source_context, light_source=_FLASHER, telescope=None, telescopes=None)
    with pytest.raises(ValueError, match="exactly one telescope"):
        FlasherSourceStage.instances(inputs)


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
