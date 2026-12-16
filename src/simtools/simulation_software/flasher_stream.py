"""Trace flasher light through telescope obscurers and write camera-frame photon streams."""

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path

import astropy.units as u
import numpy as np

from simtools.io.output_paths import OutputPaths
from simtools.model import mirrors
from simtools.model.model_utils import read_overwrite_model_parameter_dict
from simtools.model.telescope_model import TelescopeModel
from simtools.model_repository.reader import (
    SimulationModelReader,
    create_model_reader_from_source_config,
    resolve_model_reader,
)
from simtools.ray_tracing.backends.interface import AngularTable2D, LightSourceRequest
from simtools.runtime.context import RunContext
from simtools.simulation.light_source_profiles import (
    angular_profile,
    beam_axis,
    pulse_profile,
    tabulated_profile,
    varied_photons_per_pulse,
)
from simtools.simulation_software.light_sources import flasher_request_from_json
from simtools.simulation_software.programs import STDIO

PRODUCER = "simtools-flasher"
TELESCOPE_ID = 1
MAX_ROWS = 1 << 16
_STREAM_COLUMNS = ("x", "y", "cx", "cy", "cz", "t", "w", "wavelength", "zem")


def _angular_profile(angular):
    """
    Return the angular profile of a flasher: (angles, intensities), or a two-dimensional table.

    A tabulated distribution uses its table; the shapes use the analytic profiles.
    """
    if angular.table is None:
        return angular_profile(angular.shape, angular.width_deg)
    if "angle_deg" in angular.table:
        return tabulated_profile(angular.table)
    return AngularTable2D(
        theta_x_deg=np.asarray(angular.table["theta_x_deg"], dtype=float),
        theta_y_deg=np.asarray(angular.table["theta_y_deg"], dtype=float),
        value=np.asarray(angular.table["value"], dtype=float),
    )


def light_source_request(request):
    """
    Return the ray-tracing light-source request of a ``FlasherRequest``.

    The flasher emits along its beam axis: the optical axis, tilted by the pointing offsets
    of the model (see :func:`simtools.simulation.light_source_profiles.beam_axis`). The
    telescope points to the zenith. The number of photons of each pulse fluctuates with the
    photon variance of the model, drawn from the simulation seed.
    """
    return LightSourceRequest(
        position_m=tuple(request.position_m),
        axis=beam_axis(request.pointing_offset_deg),
        angular_profile=_angular_profile(request.angular),
        pulse=pulse_profile(request.pulse.shape, request.pulse.width_ns, request.pulse.decay_ns),
        wavelength_nm=request.wavelength_nm,
        wavelength_fwhm_nm=request.wavelength_fwhm_nm,
        photons_per_pulse=varied_photons_per_pulse(
            request.photons_per_pulse, request.photon_variance, request.seed
        ),
        telescope_zenith=0.0,
        seeds=(request.instrument_seed, request.seed),
        inside_telescope=True,
        camera_radius_m=request.camera_radius_m,
    )


def stream_columns(block, emission_altitude_m):
    """
    Return the float32 stream columns of a block of photons at the camera plane.

    The emission altitude (``zem``) is the same for all photons of the flasher.
    """
    position, direction = block["position_m"], block["direction"]
    values = {
        "zem": np.full(len(position), emission_altitude_m),
        "x": position[:, 0],
        "y": position[:, 1],
        "cx": direction[:, 0],
        "cy": direction[:, 1],
        "cz": direction[:, 2],
        "t": block["time_ns"],
        "w": block["weight"],
        "wavelength": block["wavelength_nm"],
    }
    return {name: np.ascontiguousarray(values[name], dtype=np.float32) for name in _STREAM_COLUMNS}


def sample_photons(block, rng, dual_mirror=False):
    """
    Return the photons of a block that are detected, each with weight 1.

    The traced weights are in [0, 1] and the photon number is Poisson distributed (obdeect
    ``emitter_photons``). Keeping each photon with the probability of its weight gives the photons
    that cross the disk as unit photons, as sim_telarray processes them one by one.

    In the obdeect camera frame (the telescope frame translated along z) light travels towards
    the camera with cz > 0 for a single-mirror and cz < 0 for a dual-mirror telescope. Photons
    with the other sign move away from the camera and are dropped.

    Parameters
    ----------
    block : dict
        Traced photons of a block (per-photon arrays, including ``weight``).
    rng : numpy.random.Generator
        Random generator of the pulse.
    dual_mirror : bool
        Dual-mirror telescope.

    Returns
    -------
    dict
        The kept photons with unit weights.
    """
    weight = np.asarray(block["weight"], dtype=float)
    # photons moving away from the camera do not reach it: the camera rejects them
    cz = np.asarray(block["direction"])[:, 2]
    towards = cz < 0.0 if dual_mirror else cz > 0.0
    keep = (rng.random(weight.size) < weight) & towards
    sampled = {
        name: np.asarray(value)[keep]
        for name, value in block.items()
        if np.shape(value)[:1] == weight.shape
    }
    sampled["weight"] = np.ones(int(keep.sum()))
    return sampled


#: Shower-record values of a light source, as sim_telarray's fake CORSIKA writes them
#: (``corsika/fake_corsika.c``): a gamma primary (id 1) with a dummy energy of 1e-9 GeV, no core
#: offset and no time offset. The record makes the EventIO events telescope (data) events, as
#: for sim_telarray; it does not change the photons.
LIGHT_SOURCE_PRIMARY_ID = 1
LIGHT_SOURCE_ENERGY_GEV = 1e-9


def _write_pulse(
    writer, event_number, blocks, emission_altitude_m, rng, radius_m, zenith_rad, dual_mirror
):
    """Write one pulse as an event with one telescope; the detected photons have unit weight."""
    writer.write(
        "event",
        {
            "event_number": event_number,
            "primary_id": LIGHT_SOURCE_PRIMARY_ID,
            "energy_gev": LIGHT_SOURCE_ENERGY_GEV,
            "zenith_rad": zenith_rad,
            "azimuth_rad": 0.0,
            "first_interaction_m": emission_altitude_m,
            "core_x_m": np.array([0.0]),
            "core_y_m": np.array([0.0]),
            "time_offset_ns": np.array([0.0]),
        },
    )
    writer.write(
        "telescope",
        {
            "telescope_id": TELESCOPE_ID,
            "frame": 3,
            # the flasher is in the camera frame: the telescope is at the origin
            "x_m": 0.0,
            "y_m": 0.0,
            "z_m": 0.0,
            "r_m": radius_m,
        },
    )
    first_index = 0
    weight = 0.0
    for block in blocks:
        columns = stream_columns(sample_photons(block, rng, dual_mirror), emission_altitude_m)
        for start in range(0, len(columns["x"]), MAX_ROWS):
            chunk = {name: values[start : start + MAX_ROWS] for name, values in columns.items()}
            writer.write_photons(TELESCOPE_ID, "camera", first_index + start, chunk)
        first_index += len(columns["x"])
        weight += float(columns["w"].sum(dtype=np.float64))
    writer.write("telescope_end", {"telescope_id": TELESCOPE_ID, "photons": weight})
    writer.write("event_end", {})
    return first_index


def telescope_run_fields(telescope_model):
    """
    Return the telescope arrays of the run record (one telescope at the origin).

    The flasher photons are in the camera frame, so the telescope is at the origin (as in the
    default light-emission chain, ff-1m writes its telescope at the origin). Its radius is the
    telescope sphere radius of the model, as written to the CORSIKA telescope list.
    """
    radius = telescope_model.get_parameter_value_with_unit("telescope_sphere_radius")
    return {
        "telescope_x_m": [0.0],
        "telescope_y_m": [0.0],
        "telescope_z_m": [0.0],
        "telescope_r_m": [float(radius.to_value(u.m))],
    }


def write_flasher_stream(tracer, request, output):
    """
    Trace the light of a flasher and write the camera-frame photon stream.

    Parameters
    ----------
    tracer : ObdeectRayTracer
        Ray tracer of the telescope model.
    request : FlasherRequest
        Flasher request.
    output : str or Path
        Output file, or ``-`` for stdout.

    Returns
    -------
    int
        Number of photons written.
    """
    import obdeect.stream  # pylint: disable=import-outside-toplevel

    pulses = tracer.trace_light_source(light_source_request(request))
    altitude_m = (
        request.observation_level_m
        if request.emission_altitude_m is None
        else request.emission_altitude_m
    )
    # obdeect Writer takes a path, as its own stages do for output "-": stdout is /dev/stdout
    sink = "/dev/stdout" if str(output) == STDIO else str(output)
    total = 0
    zenith_rad = math.radians(light_source_request(request).telescope_zenith)
    radius_m = float(
        tracer.telescope_model.get_parameter_value_with_unit("telescope_sphere_radius").to_value(
            u.m
        )
    )
    dual_mirror = mirrors.is_dual_mirror(tracer.telescope_model)
    spectral_half_range = 6 * request.wavelength_fwhm_nm / (2 * math.sqrt(2 * math.log(2)))
    with obdeect.stream.Writer(sink, PRODUCER) as writer:
        writer.write(
            "run",
            {
                "run_number": request.run_number,
                "observation_level_m": request.observation_level_m,
                "wavelength_min_nm": request.wavelength_nm - spectral_half_range,
                "wavelength_max_nm": request.wavelength_nm + spectral_half_range,
                "n_telescopes": 1,
                "refraction_applied": 0,
                **telescope_run_fields(tracer.telescope_model),
            },
        )
        for event_number, blocks in enumerate(pulses, start=1):
            rng = np.random.default_rng(np.random.SeedSequence((request.seed, event_number)))
            total += _write_pulse(
                writer, event_number, blocks, altitude_m, rng, radius_m, zenith_rad, dual_mirror
            )
        writer.write("run_end", {})
    return total


def create_telescope_model(request, simulation_models_path=None, context=None):
    """Return the telescope model of a flasher request."""
    if simulation_models_path:
        reader = SimulationModelReader.from_files(simulation_models_path)
    else:
        reader = resolve_model_reader(None, context)
    overrides = (
        {}
        if context is None
        else {
            "overwrite_model_parameter_dict": read_overwrite_model_parameter_dict(context=context)
        }
    )
    return TelescopeModel(
        **overrides,
        site=request.site,
        telescope_name=request.telescope,
        model_version=request.model_version,
        model_reader=reader,
        context=context,
    )


def parse_args(argv=None):
    """Parse the command line of the flasher stream process."""
    parser = argparse.ArgumentParser(
        description="Write the camera-frame photon stream of a flasher (stdout or --output)."
    )
    parser.add_argument("--request", type=Path, required=True, help="JSON flasher request.")
    parser.add_argument("--output", default=STDIO, help="Photon-stream file, or '-' for stdout.")
    parser.add_argument(
        "--output-path", type=Path, default=None, help="Work directory for exported model files."
    )
    parser.add_argument(
        "--simulation-models-path",
        type=Path,
        default=None,
        help="Simulation models root (default: configured model source).",
    )
    return parser.parse_args(argv)


def main(argv=None, *, telescope_model_factory=create_telescope_model):
    """
    Run the flasher stream process.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments (default: ``sys.argv``).
    telescope_model_factory : callable
        Returns the telescope model of a ``FlasherRequest`` (keyword arguments
        ``simulation_models_path`` and ``context``).

    Returns
    -------
    int
        Exit status.
    """
    from simtools.ray_tracing.backends.obdeect import (  # pylint: disable=import-outside-toplevel
        ObdeectRayTracer,
    )

    args = parse_args(argv)
    work_path = args.output_path or Path(tempfile.gettempdir()) / "simtools-flasher-stream"
    context = RunContext.from_arguments(
        {"output_path": str(work_path)}, paths=OutputPaths(output_path=str(work_path))
    )
    context_file = os.environ.get("SIMTOOLS_FLASHER_CONTEXT")
    if context_file:
        payload = json.loads(Path(context_file).read_text(encoding="utf-8"))
        source = payload.get("model_source")
        reader = create_model_reader_from_source_config(source) if source else None
        if reader is not None:
            args.simulation_models_path = None
        context = context.replace(
            model_reader=reader,
            args={"overwrite_model_parameters": payload.get("overwrite_model_parameters", {})},
        )
    request = flasher_request_from_json(args.request)
    model = telescope_model_factory(
        request, simulation_models_path=args.simulation_models_path, context=context
    )
    total = write_flasher_stream(ObdeectRayTracer(model), request, args.output)
    logging.getLogger(__name__).info(f"Flasher stream: {total} photons")
    return 0


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    sys.exit(main())
