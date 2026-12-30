#!/usr/bin/python3
"""Write one science-test report per array element, site and computing.

Each report overlays, per test, the products of every flavour of the release, of the
baseline release and of measurements in one figure, with a table of key numbers and one
status per test. Reports are written to ``<release_dir>/reports/<entity>/README.md`` with
an overview in ``<release_dir>/reports/README.md``.

Example
-------

.. code-block:: console

    simtools-report-science-tests --release_dir simtools-tests/v0.41.0/science_tests
"""

import logging

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.science_tests.entity_reports import generate_reports

logger = logging.getLogger(__name__)

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(
            "release_dir", type=str, required=True, help="Release directory with release.yml."
        ),
        cli.ArgumentDefinition(
            "output_dir",
            type=str,
            default=None,
            help="Report directory (default: <release_dir>/reports).",
        ),
    ),
    needs=(),
)


def main():
    """Write the entity reports of a release."""
    args = APPLICATION.start().args
    try:
        index = generate_reports(args["release_dir"], args.get("output_dir"))
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    logger.info("Science-test reports: %s", index)


if __name__ == "__main__":
    main()
