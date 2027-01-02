#!/usr/bin/python3
"""Plot gain-resolved pulse response from a simulated flasher intensity sequence.

With one file per intensity, the response of all pixels is written too
(``flasher_camera_summary.ecsv``: charge, pixel-to-pixel spread and trigger fraction per
intensity and gain; ``flasher_spe_spectrum.ecsv``: single-pe spectra at low intensities).
With ``--model_version`` and ``--site`` the ADC ceiling of the telescope model gives the
saturated fraction and the gain-switched charge.
"""

from simtools.application.definition import ApplicationDefinition
from simtools.application.model_reader import create_model_reader_from_configuration
from simtools.camera.flasher_camera_response import (
    measure_camera_response,
    model_saturation_adc,
    write_camera_response,
)
from simtools.configuration import arguments as cli
from simtools.model.model_utils import initialize_simulation_models
from simtools.simtel.pulse_response import flasher_responses, write_response

SIMTEL_FILES = "simtel_files"
ILLUMINATION = "illumination"
EVENTS_PER_LEVEL = "events_per_level"
PIXELS = "pixels"
PEDESTAL = "pedestal"
WIDTH_FRACTION = "width_fraction"
THRESHOLD_ADC = "threshold_adc"

_ARGUMENTS = (
    cli.ArgumentDefinition(
        SIMTEL_FILES,
        nargs="+",
        required=True,
        help="One file per intensity, or one ordered scan file",
    ),
    cli.ArgumentDefinition(
        ILLUMINATION,
        type=float,
        nargs="+",
        required=True,
        help="Requested photons per intensity step, in file/event order",
    ),
    cli.ArgumentDefinition(
        EVENTS_PER_LEVEL,
        type=int,
        nargs="+",
        required=True,
        help="Expected events per step; one count broadcasts to all steps",
    ),
    cli.ArgumentDefinition(
        PIXELS, type=int, nargs="+", default=[0], help="Pixel IDs to analyze independently"
    ),
    cli.ArgumentDefinition(
        PEDESTAL,
        type=float,
        help="Explicit per-sample pedestal for both gains; otherwise monitoring",
    ),
    cli.ArgumentDefinition(
        WIDTH_FRACTION, type=float, default=0.95, help="Fraction of pulse peak defining its width"
    ),
    cli.ArgumentDefinition(
        THRESHOLD_ADC,
        type=float,
        help="Absolute width threshold above pedestal, overriding the fraction",
    ),
)

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    needs=(),
    arguments=(
        *_ARGUMENTS,
        cli.TELESCOPE,
        cli.MODEL_VERSION,
        cli.SITE,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
)


def _saturation_adc(context):
    """Return the ADC ceiling of the HG and LG samples of the telescope model (None: no model)."""
    args = context.args
    if not (args.get("model_version") and args.get("site")):
        return None
    context = context.replace(model_reader=create_model_reader_from_configuration(args))
    model, _, _ = initialize_simulation_models(
        label=args.get("label") or args["application_label"],
        model_version=args["model_version"],
        site=args["site"],
        telescope_name=args["telescope"],
        context=context,
    )
    return model_saturation_adc(model)


def main():
    """See CLI description."""
    context = APPLICATION.start()
    args = context.args
    table, waves = flasher_responses(
        args[SIMTEL_FILES],
        args[ILLUMINATION],
        args[EVENTS_PER_LEVEL],
        args["telescope"],
        args[PIXELS],
        args[WIDTH_FRACTION],
        args.get(THRESHOLD_ADC),
        args.get(PEDESTAL),
    )
    output_directory = context.paths.get_output_directory()
    write_response(table, waves, output_directory, "flasher_response")
    if len(args[SIMTEL_FILES]) != len(args[ILLUMINATION]):
        context.logger.info("No camera response: it needs one file per intensity.")
        return
    summary, spectra = measure_camera_response(
        args[SIMTEL_FILES],
        args[ILLUMINATION],
        args[EVENTS_PER_LEVEL],
        args["telescope"],
        saturation_adc=_saturation_adc(context),
        pedestal=args.get(PEDESTAL),
    )
    write_camera_response(summary, spectra, output_directory)


if __name__ == "__main__":
    main()
