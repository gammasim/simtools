"""Build calibration run scripts from explicitly ordered simulation stages."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from eventio import SimTelFile

from simtools.job_execution import execution
from simtools.runners.chain_runner import ChainRunner
from simtools.runners.chain_spec import parse_chain
from simtools.runners.stages import (
    AIR_SHOWER_SOURCE,
    LIGHT_SOURCE,
    StageInputs,
    get_stage_class,
    registry,
    stage_role,
)
from simtools.runtime import software_catalog
from simtools.sim_events.file_info import validate_camera_output
from simtools.simtel import output_validation as simtel_output_validation
from simtools.utils.run_seeds import RunSeeds

#: Telescope ID of the one telescope of a light-source output.
LIGHT_SOURCE_OUTPUT_TELESCOPE_ID = 1


@dataclass(frozen=True)
class LightArray:
    """Models of the one telescope of a light-emission simulation (as an array model)."""

    telescope_models: dict
    site_model: object
    model_version: str
    site: str
    sim_telarray_seed: object

    @property
    def run_seeds(self):
        """Return the simulator-neutral run seeds."""
        return RunSeeds.from_configuration(self.sim_telarray_seed)


@dataclass(frozen=True)
class LightPointing:
    """Pointing of the telescope of a light-emission simulation (degrees)."""

    zenith_angle: float
    azimuth_angle: float


def check_light_chain(chain):
    """
    Check that a chain is a chain of a calibration light source.

    Parameters
    ----------
    chain : SimulationChain
        Chain to check.

    Raises
    ------
    ValueError
        If the chain does not start with a light-source stage or has an air-shower stage.
    """
    if chain.source != LIGHT_SOURCE or chain.with_role("source", AIR_SHOWER_SOURCE):
        first = chain.stages[0]
        light = sorted(
            name
            for name, stage in registry().items()
            if stage_role(stage, "source") == LIGHT_SOURCE
        )
        raise ValueError(
            f"A chain of a calibration light source starts with a light-source stage ({light}) "
            f"and has no air-shower stage; got {list(chain.stages)} (first stage {first!r} "
            f"consumes {get_stage_class(first).consumes!r})."
        )


def _seed_object(seeds):
    """Return the seeds (instrument, simulation) as the seed object of an array model."""
    instrument, simulation = seeds
    return SimpleNamespace(
        seed_string=f"{instrument},{simulation}",
        instrument_seed=instrument,
        simulation_seed=simulation,
    )


def stage_inputs(calibration, chain):
    """
    Return the stage inputs of a light-emission simulation.

    Parameters
    ----------
    calibration : SimulatorLightEmission
        Light-emission simulation of one telescope and one light source.
    chain : SimulationChain
        Simulation chain.

    Returns
    -------
    StageInputs
        Inputs of the stages; the telescope of the simulation is the only array element.
    """
    config = dict(calibration.light_emission_config)
    config["telescope"] = calibration.telescope
    config["light_source"] = config.get("light_source") or calibration.calibration_model.name
    array = LightArray(
        telescope_models={calibration.telescope: calibration.telescope_model},
        site_model=calibration.site_model,
        model_version=calibration.telescope_model.model_version,
        site=calibration.site_model.site,
        sim_telarray_seed=_seed_object(calibration.simulation_seeds()),
    )
    theta, phi = calibration.telescope_pointing()
    return StageInputs(
        array_models=(array,),
        simulation_parameters=(LightPointing(float(theta), float(phi)),),
        shower_configurations=(),
        args=config,
        context=calibration.context,
        chain=chain,
        calibration=calibration,
    )


def build_chain_runner(calibration, items, label=None):
    """
    Return the chain runner of a light-emission simulation.

    Parameters
    ----------
    calibration : SimulatorLightEmission
        Light-emission simulation of one telescope and one light source.
    items : list of str
        Stages of the chain, each ``STAGE`` or ``STAGE:KEY=VALUE,...``.
    label : str, optional
        Label of the stages.

    Returns
    -------
    ChainRunner
        Chain runner.
    """
    chain = parse_chain(items)
    check_light_chain(chain)
    return ChainRunner(chain, stage_inputs(calibration, chain), label=label or calibration.label)


def write_chain_script(calibration, items, script_file):
    """
    Write the run script of the stages of a chain for a light-emission simulation.

    Parameters
    ----------
    calibration : SimulatorLightEmission
        Light-emission simulation of one telescope and one light source.
    items : list of str
        Stages of the chain, each ``STAGE`` or ``STAGE:KEY=VALUE,...``.
    script_file : str or Path
        Script to write.

    Returns
    -------
    ChainRunner
        Chain runner (file lists of the stages).
    """
    runner = build_chain_runner(calibration, items)
    runner.prepare_run(
        run_number=calibration.light_emission_config.get("run_number") or 1,
        sub_script=script_file,
    )
    return runner


def chain_items(calibration):
    """Return the stages of the chain of a light-emission simulation (default: catalog default)."""
    items = calibration.light_emission_config.get("simulation_software")
    items = [items] if isinstance(items, str) else list(items or ())
    return items or list(software_catalog.default_chain(LIGHT_SOURCE))


def run_script_file(calibration):
    """
    Return the path of the run script, after checking that the output does not exist.

    Raises
    ------
    FileExistsError
        If the output file of the simulation chain exists.
    """
    stage, output_type = software_catalog.output_stage_and_type(chain_items(calibration))
    output_file = calibration.runner_service.get_file_name(file_type=output_type)
    if output_file.exists():
        raise FileExistsError(f"{stage} output file exists, cancelling simulation: {output_file}")
    return calibration.submission_files.get_file_name(file_type="sub_script")


def prepare_run(calibration):
    """Write the run script of the chain of a light-emission simulation and return its path."""
    script_file = run_script_file(calibration)
    write_chain_script(calibration, chain_items(calibration), script_file)
    return script_file


def simulate(calibration):
    """Write the run script of a light-emission simulation and run it."""
    execution.run_command(
        prepare_run(calibration),
        stdout=calibration.submission_files.get_file_name("sub_out"),
        stderr=calibration.submission_files.get_file_name("sub_err"),
    )


def _validate_light_source_camera_output(output):
    """Validate EventIO integrity and the light-source telescope ID mapping."""
    validate_camera_output([output])
    with SimTelFile(output, skip_non_triggered=False) as camera_output:
        telescope_ids = {int(telescope_id) for telescope_id in camera_output.header["tel_id"]}
    if telescope_ids != {LIGHT_SOURCE_OUTPUT_TELESCOPE_ID}:
        raise ValueError(
            f"Invalid obdeect camera output {output}: telescope IDs "
            f"{sorted(telescope_ids)} do not match configured IDs "
            f"[{LIGHT_SOURCE_OUTPUT_TELESCOPE_ID}]"
        )


def validate_simulations(calibration):
    """
    Validate that the simulations were successful.

    A chain that ends in sim_telarray is validated by its output and logs. Other chains end in
    their own stage: its output file must exist and not be empty.
    """
    items = tuple(chain_items(calibration))
    last_stage = items[-1].partition(":")[0].strip()
    service = calibration.runner_service
    if items == software_catalog.default_chain(LIGHT_SOURCE) or last_stage == "sim_telarray":
        simtel_output_validation.validate_sim_telarray(
            data_files=Path(service.get_file_name(file_type="sim_telarray_output")),
            log_files=Path(service.get_file_name(file_type="sim_telarray_log")),
            array_models=None,
        )
        return
    _, output_type = software_catalog.output_stage_and_type(items)
    output = Path(service.get_file_name(file_type=output_type))
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError(f"Chain {list(items)} produced no output file {output}.")
    if last_stage == "obdeect_camera":
        _validate_light_source_camera_output(output)
