#!/usr/bin/python3
r"""Write image parameters of the triggered telescopes of a production.

Reads the job manifests of a ``simtools-simulate-prod`` production and the camera events of
each job (sim_telarray or obdeect chain), applies a tail-cut cleaning to the true
photo-electrons of each triggered telescope, and writes size, width, length, distance,
skewness, time gradient and trigger multiplicity to
``<output_path>/<telescope>/image_parameters.fits.zst``.

Command line example
--------------------

.. code-block:: console

    simtools-write-image-parameters \
        --production_path /data/gamma \
        --select configuration.primary=gamma \
        --telescopes LSTN-01 MSTN-01 \
        --output_path image_parameters
"""

from simtools.application.definition import ApplicationDefinition
from simtools.camera import image_parameters
from simtools.configuration import arguments as cli
from simtools.science_tests import gamma_images


def _post_parse(args_dict, config_sources, parser):
    """Require one input source, a job grid for completeness checks and an output path."""
    if bool(args_dict.get("production_path")) == bool(args_dict.get("input_files")):
        parser.error("Give either '--production_path' or '--input_files'.")
    if args_dict.get("input_files"):
        ignored = [
            f"--{name}"
            for name in ("select", "job_grid_file", "require_complete_runs")
            if args_dict.get(name)
        ]
        if ignored:
            parser.error(f"{', '.join(ignored)} require '--production_path', not '--input_files'.")
    if args_dict.get("require_complete_runs") and not args_dict.get("job_grid_file"):
        parser.error("'--require_complete_runs' requires '--job_grid_file'.")
    if config_sources.get("output_path") not in {"environment", "yaml", "cli"}:
        parser.error("'--output_path' is required.")


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(
            "production_path",
            help="Directory containing production job metadata manifests.",
            type=str,
        ),
        cli.ArgumentDefinition(
            "input_files",
            help="Camera-event files (run and pointing are read from their headers).",
            type=str,
            nargs="+",
        ),
        cli.SELECT,
        cli.PRODUCTION_JOB_GRID_FILE,
        cli.REQUIRE_COMPLETE_RUNS,
        cli.ArgumentDefinition(
            "telescopes",
            help="Array elements to analyse; all triggered telescopes by default.",
            type=str,
            nargs="+",
            default=[],
        ),
        cli.ArgumentDefinition(
            "picture_threshold",
            help="Tail-cut threshold of picture pixels (photo-electrons).",
            type=float,
            default=image_parameters.PICTURE_THRESHOLD,
        ),
        cli.ArgumentDefinition(
            "boundary_threshold",
            help="Tail-cut threshold of boundary pixels (photo-electrons).",
            type=float,
            default=image_parameters.BOUNDARY_THRESHOLD,
        ),
        cli.MAX_WORKERS(default=4),
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    post_parse=_post_parse,
    needs=("output",),
)


def main():
    """Write the image parameters of a production."""
    app_context = APPLICATION.start()
    gamma_images.write_image_parameters(app_context.args)


if __name__ == "__main__":
    main()
