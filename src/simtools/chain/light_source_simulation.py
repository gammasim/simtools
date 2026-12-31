"""Simulate calibration light sources (flashers and illuminators) with a simulation chain."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

from simtools.chain import light_emission_runner
from simtools.chain.multi_illuminator_simulator import MultiIlluminatorSimulator
from simtools.chain.simulator import Simulator
from simtools.constants import SIMTEL_MAX_SEED
from simtools.io.output_paths import OutputPaths
from simtools.model.model_utils import get_array_elements_for_layout
from simtools.runtime import software_catalog
from simtools.simtel.simulator_light_emission import SimulatorLightEmission
from simtools.utils import random as simtools_random
from simtools.utils import value_conversion


def simulate_flasher(context):
    """
    Simulate flasher devices in the run mode of the arguments.

    Parameters
    ----------
    context : RunContext
        Application context (arguments ``run_mode``, ``telescopes`` or ``array_layout_name``,
        ``light_source``, ``number_of_events``, ``simulation_software``, ...).
    """
    if context.args["run_mode"] == "dc":
        _simulate_dc(context)
        return

    tel_string = (
        f"telescope(s) {context.args['telescopes']}"
        if context.args.get("telescopes")
        else f"array layout {context.args['array_layout_name']}"
    )
    context.logger.info(
        f"Flasher simulation for {tel_string}"
        f" with light source {context.args['light_source']} "
        f" ({context.args['number_of_events']} events, "
        f"run mode: {context.args['run_mode']})"
    )
    if context.args["run_mode"] == "full_simulation":
        _run_full_simulation(context)
    elif context.args["run_mode"] == "direct_injection":
        Simulator.simulate_direct_injection_sequence(
            label=context.args.get("label"), context=context
        )
    else:
        raise ValueError(f"Unsupported run_mode: {context.args['run_mode']}")
    context.logger.info("Flasher simulation completed.")


def _simulate_dc(context):
    """Simulate the DC flasher as pedestal events of the air-shower chain."""
    args = dict(context.args)
    args["run_mode"] = "pedestals_flasher_dc"
    args["simulation_software"] = list(
        software_catalog.default_chain(software_catalog.AIR_SHOWER_SOURCE)
    )
    args["number_of_events"] = value_conversion.ensure_list(args["number_of_events"])[0]
    simulator = Simulator(
        label=args.get("label"),
        model_reader=context.model_reader,
        context=context.replace(args=args),
    )
    simulator.simulate()
    simulator.validate_simulations()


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
            _run_light_sources([simulation])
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
            futures = [pool.submit(_run_light_sources, group) for group in groups]
            for future in futures:
                future.result()


def _run_light_sources(simulations):
    """Run and validate the light-source chains for one intensity."""
    for simulation in simulations:
        if light_emission_runner.reuse_or_clear_output(simulation):
            continue
        light_emission_runner.simulate(simulation)
        light_emission_runner.validate_simulations(simulation)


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


def simulate_illuminators(context):
    """
    Simulate illuminator-telescope pairs (one pair or all valid pairs of the visibility table).

    Parameters
    ----------
    context : RunContext
        Application context (arguments ``light_source``, ``telescope``, ``simulate_all``,
        ``wavelength``, ``max_workers``, ``backend``, ``simulation_software``, ...).
    """
    # Filters are optional with --simulate_all; single-pair mode requires both (post-parse).
    light_source = context.args.get("light_source")
    telescope = context.args.get("telescope")
    simulator = MultiIlluminatorSimulator(
        config=context.args,
        label=context.args.get("label"),
        max_workers=context.args.get("max_workers"),
        backend=context.args.get("backend", "local"),
        backend_config=context.args.get("backend_config"),
        model_reader=context.model_reader,
        context=context,
    )
    results = simulator.simulate(
        wavelengths=context.args.get("wavelength"),
        illuminators=[light_source] if light_source else None,
        telescopes=[telescope] if telescope else None,
    )

    failed_results = [result for result in results if not result["success"]]
    if failed_results:
        failures = "; ".join(
            f"{result['illuminator']} -> {result['telescope']}: {result['error']}"
            for result in failed_results
        )
        sys.exit(f"error: illuminator simulation failed: {failures}")

    if not results:
        visibility_count = simulator.visibility.n_valid_pairs
        light_source_filter = light_source or "all"
        telescope_filter = telescope or "all"
        sys.exit(
            "error: no illuminator-telescope pairs were scheduled for "
            f"light_source={light_source_filter}, telescope={telescope_filter}; "
            f"the visibility table contains {visibility_count} valid pairs."
        )
