"""Build calibration run scripts from explicitly ordered simulation stages."""

import gzip
import logging
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from eventio import SimTelFile

from simtools.chain.chain_runner import ChainRunner
from simtools.chain.chain_spec import parse_chain
from simtools.chain.stages import (
    AIR_SHOWER_SOURCE,
    LIGHT_SOURCE,
    StageInputs,
    get_stage_class,
    registry,
    stage_role,
)
from simtools.job_execution import execution
from simtools.runtime import software_catalog
from simtools.sim_events.file_info import validate_camera_output
from simtools.simtel import output_validation as simtel_output_validation
from simtools.utils.run_seeds import RunSeeds

#: Telescope ID of the one telescope of a light-source output.
LIGHT_SOURCE_OUTPUT_TELESCOPE_ID = 1

_logger = logging.getLogger(__name__)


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
    use_curved_atmosphere: bool = False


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


def _is_sim_telarray_chain(items):
    """Return True if the chain is validated by its sim_telarray output and logs."""
    last_stage = items[-1].partition(":")[0].strip()
    return items == software_catalog.default_chain(LIGHT_SOURCE) or last_stage == "sim_telarray"


def reuse_or_clear_output(calibration):
    """
    Return whether a complete output of the chain of a run exists, so that the run is skipped.

    An existing output is validated like the output of a finished run (see
    :func:`validate_simulations`). A complete output is reused. An output that validation finds
    incomplete or corrupt, or whose gzipped log cannot be decompressed, is removed together with
    the sim_telarray log of the attempt, so that the run starts clean. Other I/O errors propagate
    and leave the files in place, so that a transient read or permission failure does not delete
    valid data. The output is identified
    by its file name only; its simulation settings are not compared.

    Parameters
    ----------
    calibration : SimulatorLightEmission
        Light-emission simulation of one telescope and one light source.

    Returns
    -------
    bool
        True if the run is complete and can be skipped; False if the run has to be simulated.
    """
    items = tuple(chain_items(calibration))
    stage, output_type = software_catalog.output_stage_and_type(items)
    output_file = Path(calibration.runner_service.get_file_name(file_type=output_type))
    if not output_file.exists():
        return False
    try:
        validate_simulations(calibration)
    except (EOFError, KeyError, ValueError, gzip.BadGzipFile, zlib.error) as exc:
        _logger.warning(
            f"Incomplete {stage} output, removing it and rerunning the simulation: "
            f"{output_file} ({exc})"
        )
        _remove_incomplete_output(calibration, items, output_file)
        return False
    _logger.info(f"Reusing complete {stage} output: {output_file}")
    return True


def _remove_incomplete_output(calibration, items, output_file):
    """Remove the output of an incomplete run and, for sim_telarray chains, its log."""
    output_file.unlink(missing_ok=True)
    if _is_sim_telarray_chain(items):
        log_file = calibration.runner_service.get_file_name(file_type="sim_telarray_log")
        Path(log_file).unlink(missing_ok=True)


def prepare_run(calibration):
    """Write the run script of the chain of a light-emission simulation and return its path."""
    script_file = calibration.submission_files.get_file_name(file_type="sub_script")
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

    A chain that ends in sim_telarray is validated by its log and by reading the run header,
    telescope descriptions and event stream of its output. Other chains end in their own stage:
    its output file must exist and not be empty.
    """
    items = tuple(chain_items(calibration))
    last_stage = items[-1].partition(":")[0].strip()
    service = calibration.runner_service
    if _is_sim_telarray_chain(items):
        data_file = Path(service.get_file_name(file_type="sim_telarray_output"))
        simtel_output_validation.validate_sim_telarray(
            data_files=data_file,
            log_files=Path(service.get_file_name(file_type="sim_telarray_log")),
            array_models=None,
        )
        validate_camera_output([data_file])
        return
    _, output_type = software_catalog.output_stage_and_type(items)
    output = Path(service.get_file_name(file_type=output_type))
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError(f"Chain {list(items)} produced no output file {output}.")
    if last_stage == "obdeect_camera":
        _validate_light_source_camera_output(output)
