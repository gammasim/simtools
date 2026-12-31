#!/usr/bin/python3

"""Record mirror reflectivity and telescope structure of a telescope model.

The mean mirror reflectivity over 300-550 nm (for MSTs also the difference to measurements),
the number of mirror facets, the mirror area, the camera-body cross section and the explicit
or parameterised structural shadowing are calculated from the model parameters. No
simulation software is run.

Run it for one telescope with:

.. code-block:: console

    simtools-validate-mirror-structure --site North --telescope MSTN-01 --model_version 8.0.0
"""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.model.telescope_model import TelescopeModel
from simtools.science_tests import mirror_structure

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE(required=True),
        cli.TELESCOPE(required=True),
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("model",),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()
    args = app_context.args
    tel_model = TelescopeModel(
        site=args["site"],
        telescope_name=args["telescope"],
        model_version=args["model_version"],
        label=args.get("label") or "validate_mirror_structure",
        model_reader=app_context.model_reader,
        context=app_context,
    )
    summary, curve = mirror_structure.evaluate(tel_model)
    mirror_structure.write_results(summary, curve, app_context.paths.get_output_directory())


if __name__ == "__main__":
    main()
