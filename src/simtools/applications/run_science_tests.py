#!/usr/bin/python3
"""Run the reusable release science-test catalogue."""

import logging
import subprocess

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import argument_helpers
from simtools.configuration import arguments as cli
from simtools.science_tests.campaign import run_release, setup_release
from simtools.science_tests.definitions import release_flavours

RELEASE_DIR = "release_dir"
CONTEXT_FILE = "context_file"
TEMPLATE_DIR = "template_dir"
BASELINE_VERSION = "baseline_version"

logger = logging.getLogger(__name__)


def _post_parse(args_dict, _config_sources, parser):
    """Keep validation-only commands free of log-file writes."""
    if RELEASE_DIR in args_dict and not (args_dict[RELEASE_DIR] or "").strip():
        parser.error("--release_dir requires a non-empty path.")
    if args_dict.get("resume_release") and (args_dict.get("setup") or args_dict.get("overwrite")):
        parser.error("--resume_release cannot be combined with --setup or --overwrite.")
    if args_dict.get("max_workers") is not None and args_dict["max_workers"] < 2:
        parser.error("--max_workers must be at least 2 for separate flasher intensity runs.")
    if args_dict.get("dry_run"):
        args_dict["disable_log_file"] = True


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        cli.ArgumentDefinition(
            RELEASE_DIR,
            type=str,
            required=True,
            help="Release directory containing release.yml and the site suites.",
        ),
        cli.ArgumentDefinition(
            CONTEXT_FILE,
            type=str,
            help=(
                "Context file with candidate, baseline, and production paths "
                "(default: <release_dir>/context.yml)."
            ),
        ),
        cli.ArgumentDefinition(
            TEMPLATE_DIR,
            type=str,
            help="Shared template directory (default: discovered above the release directory).",
        ),
        cli.ArgumentDefinition(
            BASELINE_VERSION, type=str, help="Baseline release label to write during --setup."
        ),
        cli.ArgumentDefinition(
            "site",
            action="extend",
            nargs="+",
            type=argument_helpers.site,
            help="Select one or more required sites; can be repeated.",
        ),
        cli.ArgumentDefinition(
            "test",
            action="extend",
            nargs="+",
            help=(
                "Select one or more tests to execute; can be repeated. Prerequisites must be "
                "selected explicitly unless using --resume_release."
            ),
        ),
        cli.ArgumentDefinition(
            "flavour",
            type=str,
            help="Run one release flavour (default: all flavours in declared order).",
        ),
        cli.ArgumentDefinition(
            "max_workers",
            type=int,
            help="Override parallel flasher intensity workers (minimum: 2).",
        ),
        cli.ArgumentDefinition(
            "run_label",
            type=str,
            help="Isolate an experimental run's data and reports under this label.",
        ),
        cli.ArgumentDefinition(
            "overwrite",
            action="store_true",
            help="Rebuild derived products, or archive and retry failed production after jobs end.",
        ),
        cli.ArgumentDefinition(
            "recover_production",
            action="store_true",
            help=(
                "Retry failed jobs of finished scheduler productions during collection; "
                "successful jobs are retained."
            ),
        ),
        cli.ArgumentDefinition(
            "resume_release",
            action="store_true",
            help=(
                "Resolve dependencies, check reviewed grids and baseline inputs, and wait for "
                "production. Submission requires --allow_production."
            ),
        ),
        cli.ArgumentDefinition("dry_run", action="store_true", help="Validate without writes."),
        cli.ArgumentDefinition(
            "allow_production",
            action="store_true",
            help="Allow selected or resumed production after grid review.",
        ),
        cli.ArgumentDefinition(
            "preflight",
            action="store_true",
            help="Recommended: check paths and worker container access before production.",
        ),
        cli.ArgumentDefinition(
            "setup",
            action="store_true",
            help="Create a new release directory from the shared setup templates and exit.",
        ),
    ),
    excluded_standard_arguments=("test",),
    post_parse=_post_parse,
    needs=(),
)


def main():
    """Parse the small release-runner interface and execute it."""
    args = APPLICATION.start().args
    try:
        _run(args)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr or f"exit status {exc.returncode}"
        raise SystemExit(f"Science-test command {exc.cmd[0]} failed: {detail}") from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


def _run(args):
    """Dispatch a validated setup or release request."""
    if args.get("setup"):
        setup_release(
            args[RELEASE_DIR],
            template_dir=args.get(TEMPLATE_DIR),
            context_file=args.get(CONTEXT_FILE),
            baseline_version=args.get(BASELINE_VERSION),
            simulation_models_git_revision=args.get("simulation_models_git_revision"),
        )
        return
    flavour = args.get("flavour")
    flavours = [flavour] if flavour else release_flavours(args[RELEASE_DIR]) or [None]
    failures = []
    for name in flavours:
        if name:
            logger.info("Release flavour: %s", name)
        try:
            run_release(
                args[RELEASE_DIR],
                context_file=args.get(CONTEXT_FILE),
                template_dir=args.get(TEMPLATE_DIR),
                sites=args.get("site"),
                tests=args.get("test"),
                dry_run=args.get("dry_run", False),
                allow_production=args.get("allow_production", False),
                preflight=args.get("preflight", False),
                overwrite=args.get("overwrite", False),
                recover_production=args.get("recover_production", False),
                application_args=args,
                flavour=name,
            )
        except RuntimeError as exc:
            failures.append(f"{name}: {exc}" if name else str(exc))
    if failures:
        raise RuntimeError("\n".join(failures))


if __name__ == "__main__":
    main()
