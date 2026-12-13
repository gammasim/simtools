#!/usr/bin/python3
r"""
Derive the relative photon map of the FlashCam DC flasher from obdeect ray tracing.

The Lambertian light of the DC flasher (365 nm) is traced pulse by pulse with obdeect to
the camera plane, the entrance plane of the light cones. Each photon is counted with its
obdeect weight, so the sum of weights per pixel estimates the mean number of photons. The
sums are normalised to the mean over existing pixels with photons (mean 1), and the error
of each pixel is ``sqrt(sum of squared weights) / mean``. The result is written as the
table of relative photons per pixel (``pixel_id``, ``relative_photons``) and the model
record ``light_source.emission.dc_illumination`` of the DC device, which references the
table and keeps the pixel rate of the model.

The pulses are traced in ``--max_workers`` parallel processes; the result does not depend
on the number of workers.

Photons are counted before the light cones. Quantum efficiency, light-cone angular
acceptance, electronics and shadowing by the camera body and structures are not included.

Example
-------
.. code-block:: console

    simtools-derive-flasher-dc-relative-photons \
        --telescope MSTx-FlashCam \
        --site North \
        --model_version 8.0.0 \
        --number_of_events 1000 \
        --max_workers 4 \
        --plot
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.application.definition import ApplicationDefinition
from simtools.camera.flasher_dc_photons import (
    plot_pixel_map,
    plot_radial_map,
    relative_photons,
)
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import scientific_int
from simtools.data_model.metadata_collector import MetadataCollector
from simtools.data_model.model_data_writer import ModelDataWriter
from simtools.model.calibration_model import DC_ILLUMINATION_PATH
from simtools.model.model_utils import initialize_simulation_models
from simtools.runners.flasher_dc_photons import count_flasher_photons

PARAMETER_NAME = DC_ILLUMINATION_PATH
TABLE_NAME = "flasher_dc_relative_photons_at_pixel"
_logger = logging.getLogger(__name__)
DC_CALIBRATION_DEVICE_TYPE = "flat_fielding_dc"
DEFAULT_PARAMETER_VERSION = "1.0.0"

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "light_source",
        type=str,
        default=None,
        help="Calibration device name (default: the telescope's DC device).",
    ),
    cli.ArgumentDefinition(
        "number_of_events",
        type=int,
        default=1000,
        help="Number of flasher pulses to trace.",
    ),
    cli.ArgumentDefinition(
        "flasher_photons",
        type=scientific_int,
        default=None,
        help="Photons emitted into 4 pi per pulse; defaults to the DC flasher model value.",
    ),
    cli.ArgumentDefinition(
        "instrument_seed",
        type=int,
        default=1,
        help="Seed of the random instrument realisation.",
    ),
    cli.ArgumentDefinition(
        "simulation_seed",
        type=int,
        default=1,
        help="Seed of the light tracing.",
    ),
    cli.ArgumentDefinition(
        "parameter_version",
        type=str,
        default=DEFAULT_PARAMETER_VERSION,
        help="Version of the model parameter written.",
    ),
    cli.ArgumentDefinition(
        "output_file",
        type=str,
        default=None,
        help="Output JSON file with the model record (default: PARAMETER-VERSION.json).",
    ),
    cli.ArgumentDefinition(
        "max_workers",
        type=int,
        default=1,
        help="Number of parallel worker processes over the flasher pulses (default: 1).",
    ),
    cli.ArgumentDefinition(
        "plot",
        action="store_true",
        default=False,
        help="Plot the camera map and its radial projection.",
    ),
)

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.TELESCOPE,
        cli.SITE,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
)


def main():
    """See CLI description."""
    context = APPLICATION.start()
    with tempfile.TemporaryDirectory() as model_directory:
        _write_relative_photons(context, model_directory)


def _write_relative_photons(context, model_directory):
    """Trace the flasher and write the parameter; model files go to model_directory."""
    args = context.args
    output_dir = Path(context.paths.get_output_directory())
    site, telescope, model_version = args["site"], args["telescope"], args["model_version"]
    telescope_model, site_model, calibration_model = initialize_simulation_models(
        label=args.get("label") or args["application_label"],
        model_version=model_version,
        site=site,
        telescope_name=telescope,
        calibration_device_name=args.get("light_source"),
        calibration_device_type=None if args.get("light_source") else DC_CALIBRATION_DEVICE_TYPE,
        model_directory=model_directory,
        context=context,
    )
    if calibration_model is None:
        raise ValueError(
            f"No calibration device found for telescope {telescope} "
            f"(light_source={args.get('light_source')}, type '{DC_CALIBRATION_DEVICE_TYPE}')."
        )
    config = {
        "telescope": telescope,
        "site": site,
        "model_version": model_version,
        "instrument_seed": args["instrument_seed"],
        "number_of_events": args["number_of_events"],
        "flasher_photons": args["flasher_photons"],
    }

    camera = telescope_model.camera
    counts = count_flasher_photons(
        telescope_model,
        calibration_model,
        site_model,
        config,
        camera.pixels,
        seed=args["simulation_seed"],
        max_workers=args["max_workers"],
    )
    existing = np.asarray(camera.pixels["pix_on"], dtype=bool)
    relative, error = relative_photons(counts, existing)
    _logger.info(
        f"Relative DC photons: {np.count_nonzero(relative)} pixels with photons, "
        f"maximum relative error {np.max(error):.4f}."
    )

    _write_dc_illumination(context, calibration_model, relative)
    if args["plot"]:
        plot_file = output_dir / Path(_record_file_name(args)).stem
        plot_pixel_map(relative, camera, plot_file)
        plot_radial_map(relative, camera, plot_file)


def _record_file_name(args):
    """Return the file name of the dc_illumination record."""
    return args["output_file"] or f"{PARAMETER_NAME}-{args['parameter_version']}.json"


def _write_dc_illumination(context, calibration_model, relative):
    """Write the relative photon table and the dc_illumination record of the DC device."""
    args = context.args
    output_path = context.paths.get_output_directory(sub_dir=PARAMETER_NAME)
    table_file = f"{TABLE_NAME}-{args['parameter_version']}.ecsv"
    ModelDataWriter.write_product_data(
        output_file=output_path / table_file,
        product_data=Table(
            {
                "pixel_id": np.arange(len(relative), dtype=np.int64),
                "relative_photons": np.asarray(relative, dtype=np.float64),
            }
        ),
        metadata=MetadataCollector(args_dict=args, context=context),
        context=context,
    )
    ModelDataWriter.write_model_record(
        parameter=PARAMETER_NAME,
        value={
            **calibration_model.value(PARAMETER_NAME),
            "relative_photons_at_pixel": {"table": table_file},
        },
        instrument=calibration_model.name,
        parameter_version=args["parameter_version"],
        output_file=Path(_record_file_name(args)),
        output_path=output_path,
        metadata_input_dict=args,
        context=context,
    )


if __name__ == "__main__":
    main()
