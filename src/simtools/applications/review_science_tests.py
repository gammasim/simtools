#!/usr/bin/python3
"""Generate an offline review of science-test results."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.science_tests.review import generate_review

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(
            "release_dir", type=str, required=True, help="Release directory containing review.yml."
        ),
        cli.ArgumentDefinition(
            "output_dir", type=str, required=True, help="Directory for the generated review."
        ),
        cli.ArgumentDefinition(
            "flavour", type=str, help="Release flavour to review, if the release has flavours."
        ),
    ),
    needs=(),
)


def main():
    """Generate a review from a release and an explicit destination."""
    args = APPLICATION.start().args
    try:
        generate_review(args["release_dir"], args["output_dir"], args.get("flavour"))
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
