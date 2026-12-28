#!/usr/bin/python3

"""Simulate flasher devices used e.g. for camera flat fielding."""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import nonnegative_quantity, scientific_int
from simtools.constants import SIMTEL_MAX_SEED
from simtools.io.output_paths import OutputPaths
from simtools.model.model_utils import get_array_elements_for_layout
from simtools.runners import light_emission_runner
from simtools.runners.simulator import Simulator
from simtools.runtime import software_catalog
from simtools.simtel.simulator_light_emission import SimulatorLightEmission
from simtools.utils import random as simtools_random
from simtools.utils import value_conversion

_LIGHT_SOURCE_GROUP = "light source"
_TARGET_GROUP = "target"
_MAX_PHOTOELECTRONS_MIN = 1_000
_MAX_PHOTOELECTRONS_MAX = 500_000_000


def _validate_max_photoelectrons(args_dict, _config_sources, parser):
    """Validate the sim_telarray photoelectron buffer limit."""
    max_photoelectrons = args_dict.get("max_photoelectrons")
    if max_photoelectrons is not None and not (
        _MAX_PHOTOELECTRONS_MIN <= max_photoelectrons < _MAX_PHOTOELECTRONS_MAX
    ):
        parser.error("--max_photoelectrons must be at least 1000 and less than 500000000.")
    if args_dict.get("run_mode") in ("direct_injection", "full_simulation") and not (
        args_dict.get("light_source") or args_dict.get("light_source_type")
    ):
        parser.error("A light source is required for pulsed flasher runs.")
    if (
        args_dict.get("run_mode") == "dc"
        and len(value_conversion.ensure_list(args_dict.get("number_of_events"))) != 1
    ):
        parser.error("DC runs require one number of events.")
    if args_dict.get("run_mode") == "dc":
        for option in (
            "light_source",
            "light_source_type",
            "flasher_photons",
            "max_photoelectrons",
        ):
            if args_dict.get(option) is not None:
                parser.error(
                    f"--{option} is not used for DC runs; "
                    "the telescope model selects the DC device."
                )
    elif args_dict.get("flasher_dc_pixel_rate") is not None:
        parser.error("--flasher_dc_pixel_rate requires --run_mode dc.")


def _validate_simulation_software(args_dict, _config_sources, parser):
    """Allow a simulation chain other than the default only in full-simulation mode."""
    chain = args_dict.get("simulation_software")
    if (
        args_dict.get("run_mode") == "direct_injection"
        and chain
        and tuple(chain) != software_catalog.default_chain(software_catalog.LIGHT_SOURCE)
    ):
        parser.error(
            "--simulation_software is available in run mode full_simulation only; "
            "direct_injection runs its own chain."
        )


def _validate_dc_rate(args_dict, parser):
    """Convert the optional DC rate to a finite nonnegative value in GHz."""
    value = args_dict.get("flasher_dc_pixel_rate")
    if value is None:
        return
    tokens = value_conversion.ensure_list(value)
    if not 1 <= len(tokens) <= 2:
        parser.error("--flasher_dc_pixel_rate expects a value and optional frequency unit.")
    try:
        rate = nonnegative_quantity("GHz")(" ".join(str(token) for token in tokens)).value
    except argparse.ArgumentTypeError as exc:
        parser.error(f"Invalid --flasher_dc_pixel_rate: {exc}")
    if not math.isfinite(rate):
        parser.error("--flasher_dc_pixel_rate must be finite.")
    args_dict["flasher_dc_pixel_rate"] = float(rate)


def _validate(args_dict, config_sources, parser):
    """Validate the arguments of the application."""
    _validate_max_photoelectrons(args_dict, config_sources, parser)
    _validate_dc_rate(args_dict, parser)
    _validate_simulation_software(args_dict, config_sources, parser)


_ARGUMENTS = (
    cli.ArgumentDefinition(
        "write_hdata",
        help="Write sim_telarray hdata histogram files.",
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "run_mode",
        help="Flasher simulation run mode",
        type=str,
        choices=["direct_injection", "full_simulation", "dc"],
        required=True,
    ),
    cli.ArgumentDefinition(
        "light_source",
        exclusive_group=_LIGHT_SOURCE_GROUP,
        exclusive_group_required=False,
        help="Flasher device associated with a specific telescope, i.e. MSFx-FlashCam",
        type=str,
    ),
    cli.ArgumentDefinition(
        "light_source_type",
        exclusive_group=_LIGHT_SOURCE_GROUP,
        exclusive_group_required=False,
        help="Type of the light source (e.g. flat_fielding)",
        type=str,
    ),
    cli.TELESCOPES(exclusive_group=_TARGET_GROUP, exclusive_group_required=True),
    cli.ARRAY_LAYOUT_NAME(exclusive_group=_TARGET_GROUP, exclusive_group_required=True),
    cli.ArgumentDefinition(
        "number_of_events",
        help="Number of flasher events to simulate",
        type=int,
        default=1,
        nargs="+",
    ),
    cli.ArgumentDefinition(
        "flasher_photons",
        help=(
            "Override flasher photon yield (one value for all telescopes). Accepts integers "
            "including scientific notation, e.g. 1e6."
        ),
        type=scientific_int,
        nargs="+",
    ),
    cli.ArgumentDefinition(
        "flasher_dc_pixel_rate",
        help="Nominal DC photoelectron rate (e.g. 3 GHz); unitless values use GHz.",
        type=str,
        nargs="+",
        default=None,
    ),
    cli.ArgumentDefinition(
        "nsb_scaling_factor", type=float, default=None, help="NSB scaling factor."
    ),
    cli.ArgumentDefinition("stars", type=str, default=None, help="Stars contributing to NSB."),
    cli.ArgumentDefinition(
        "max_workers",
        group="execution",
        help="Maximum parallel intensity runs (default: 1).",
        type=int,
        default=1,
    ),
    cli.ArgumentDefinition(
        "max_photoelectrons",
        group="sim_telarray configuration",
        help=(
            "Override sim_telarray's maximum photoelectrons per telescope event (1000-499999999)."
        ),
        type=int,
        default=None,
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        cli.RUN_NUMBER,
        cli.AZIMUTH_ANGLE,
        cli.ZENITH_ANGLE,
        *cli.SIM_TELARRAY_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.SIM_TELARRAY_PATH_ARGUMENTS,
        cli.SIMULATION_SOFTWARE(
            default=list(software_catalog.default_chain(software_catalog.LIGHT_SOURCE)),
            help=(
                "Stages of the full simulation in order, each as STAGE or STAGE:KEY=VALUE,... "
                "(e.g. obdeect_flasher obdeect_optics sim_telarray:bypass_optics=camera_entrance); "
                "converters between photon formats are inserted."
            ),
        ),
    ),
    post_parse=_validate,
    needs=("model", "sim_telarray", "corsika"),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    if app_context.args["run_mode"] == "dc":
        args = dict(app_context.args)
        args["run_mode"] = "pedestals_flasher_dc"
        args["simulation_software"] = list(
            software_catalog.default_chain(software_catalog.AIR_SHOWER_SOURCE)
        )
        args["number_of_events"] = value_conversion.ensure_list(args["number_of_events"])[0]
        simulator = Simulator(
            label=args.get("label"),
            model_reader=app_context.model_reader,
            context=app_context.replace(args=args),
        )
        simulator.simulate()
        simulator.validate_simulations()
        return

    tel_string = (
        f"telescope(s) {app_context.args['telescopes']}"
        if app_context.args.get("telescopes")
        else f"array layout {app_context.args['array_layout_name']}"
    )

    app_context.logger.info(
        f"Flasher simulation for {tel_string}"
        f" with light source {app_context.args['light_source']} "
        f" ({app_context.args['number_of_events']} events, "
        f"run mode: {app_context.args['run_mode']})"
    )

    if app_context.args["run_mode"] == "full_simulation":
        _run_full_simulation(app_context)
    elif app_context.args["run_mode"] == "direct_injection":
        Simulator.simulate_direct_injection_sequence(
            label=app_context.args.get("label"), context=app_context
        )
    else:
        raise ValueError(f"Unsupported run_mode: {app_context.args['run_mode']}")

    app_context.logger.info("Flasher simulation completed.")


def _run_full_simulation(context):
    """Run the configured full-simulation light-source chain."""
    telescopes = (
        get_array_elements_for_layout(
            context.args["array_layout_name"],
            model_reader=context.model_reader,
            context=context,
        )
        if context.args.get("array_layout_name") is not None
        else value_conversion.ensure_list(context.args["telescopes"])
    )
    script_writer = light_emission_runner.script_writer_for_chain(
        context.args.get("simulation_software")
    )
    runs = _full_simulation_runs(context)
    if len(runs) == 1:
        for telescope in telescopes:
            simulation = SimulatorLightEmission(
                light_emission_config=context.args,
                telescope=telescope,
                label=context.args.get("label"),
                model_reader=context.model_reader,
                context=context,
            )
            _run_light_sources([simulation], script_writer, context.args.get("simulation_software"))
    else:
        groups = [
            [
                SimulatorLightEmission(
                    light_emission_config=run.args,
                    telescope=telescope,
                    label=run.args.get("label"),
                    model_reader=context.model_reader,
                    context=run,
                )
                for telescope in telescopes
            ]
            for run in runs
        ]
        with ThreadPoolExecutor(max_workers=min(context.args["max_workers"], len(runs))) as pool:
            futures = [
                pool.submit(
                    _run_light_sources,
                    group,
                    script_writer,
                    context.args.get("simulation_software"),
                )
                for group in groups
            ]
            for future in futures:
                future.result()


def _run_light_sources(simulations, script_writer, chain_items=None):
    """Run and validate the light-source chains for one intensity."""
    for simulation in simulations:
        simulation.simulate(script_writer=script_writer)
        simulation.validate_simulations(chain_items)


def _full_simulation_runs(context):
    """Prepare isolated level runs when parallel intensity execution is requested."""
    args = context.args
    workers = args.get("max_workers", 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("max_workers must be a positive integer for full_simulation.")
    photons = value_conversion.parse_typed_sequence(args.get("flasher_photons"), int)
    if workers <= 1 or len(photons) <= 1:
        return [context]
    events = value_conversion.parse_typed_sequence(args.get("number_of_events", 1), int)
    if len(events) == 1:
        events *= len(photons)
    if len(events) != len(photons):
        raise ValueError("Provide one event count or one per photon intensity.")
    base = Path(context.paths.output_path["default"])
    run_number = int(args.get("run_number", 1))
    seeds = args.get("simulation_seed")
    level_seeds = None
    if seeds:
        seeds = value_conversion.ensure_list(seeds)
        level_seeds = simtools_random.instance_seeds(seeds[-1], len(photons), SIMTEL_MAX_SEED)
    runs = []
    for index, (photons_at_level, events_at_level) in enumerate(zip(photons, events, strict=True)):
        number = run_number + index
        output = base / f"run{number:06d}"
        options = dict(args)
        options.update(
            run_number=number,
            flasher_photons=photons_at_level,
            number_of_events=events_at_level,
            output_path=str(output),
        )
        if level_seeds is not None:
            options["simulation_seed"] = [*seeds[:-1], level_seeds[index]]
        paths = OutputPaths(output, model_path=context.paths.model_path)
        runs.append(context.replace(args=MappingProxyType(options), paths=paths))
    return runs


if __name__ == "__main__":
    main()
