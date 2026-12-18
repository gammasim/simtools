"""Compare array and telescope configurations for every simulation production."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from integration_tests.array_config_comparison import _configuration_files, compare_configs

from simtools.model_repository.repository import ModelRepository
from simtools.simtel.simtel_config_writer import INCOMPATIBLE_SIMTEL_MARKER
from simtools.version import __version__, resolve_by_version

# Invoke the same entry point as the installed command, checking its source before use.
_GENERATE = """
import os
import sys
from pathlib import Path
from simtools.applications import generate_array_config

source = Path(os.environ["PYTHONPATH"]).resolve()
if not Path(generate_array_config.__file__).resolve().is_relative_to(source):
    raise RuntimeError(f"Expected application from {source}, got {generate_array_config.__file__}")
sys.exit(generate_array_config.main())
"""


def _cases(versions):
    """Select both Alpha layouts for every production, including patch versions."""
    if not versions:
        raise ValueError("No production versions found")
    cases = []
    for version in versions:
        for site in ("North", "South"):
            layouts = {"<7.0.0": "alpha", ">=7.0.0": f"CTAO-{site}-Alpha"}
            layout = resolve_by_version({"layout": {"by_version": layouts}}, version)["layout"]
            cases.append((version, site, layout))
    return cases


def _productions():
    """Check that the model reader covers the complete Git production tree."""
    repository = os.environ["SIMTOOLS_SIMULATION_MODELS_GIT_PATH"]
    revision = os.environ["SIMTOOLS_SIMULATION_MODELS_GIT_REVISION"]
    tree = subprocess.run(
        [
            "git",
            "-C",
            repository,
            "ls-tree",
            "-d",
            "--name-only",
            f"{revision}:simulation-models/productions",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    versions = ModelRepository.from_git(repository, revision).model_versions()
    if set(versions) != set(tree.stdout.splitlines()):
        raise ValueError("Model reader versions differ from the production directories")
    return versions


def _generate(checkout, destination, case, models=None):
    """Run in a fresh directory so a previous run cannot supply missing files.

    ``models`` is the Git repository of simulation models for this checkout; the environment
    default is used when it is not given.
    """
    version, site, layout = case
    models_env = {} if models is None else {"SIMTOOLS_SIMULATION_MODELS_GIT_PATH": str(models)}
    destination.mkdir(parents=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            _GENERATE,
            "--model_version",
            version,
            "--site",
            site,
            "--array_layout_name",
            layout,
            "--output_path",
            str(destination),
        ],
        # Keep release metadata identical even when setuptools_scm reads the two Git trees.
        env={
            **os.environ,
            **models_env,
            "PYTHONPATH": str(checkout.resolve() / "src"),
            "SETUPTOOLS_SCM_PRETEND_VERSION": __version__,
        },
        cwd=destination,
        check=True,
        capture_output=True,
        text=True,
    )


def _skip_reason(exc):
    """Return why the installed sim_telarray cannot generate this case, or None."""
    if INCOMPATIBLE_SIMTEL_MARKER not in (exc.stderr or ""):
        return None
    return exc.stderr.rsplit(INCOMPATIBLE_SIMTEL_MARKER, 1)[1].splitlines()[0].strip()


def _compare_case(args, case):
    """Keep failures local to one production and site for the final report."""
    version, site, _ = case
    print(f"Comparing {version} {site} on main and head", flush=True)
    root = args.output.resolve() / version / site
    # Each side reads the models in the format it expects.
    for side, checkout, models in (
        ("main", args.base, None),
        ("head", args.head, args.head_models),
    ):
        try:
            _generate(checkout, root / side, case, models)
        except subprocess.CalledProcessError as exc:
            reason = _skip_reason(exc)
            if reason:
                return "Skipped", [f"Not compared on {side}: {reason}"]
            print(exc.stderr, file=sys.stderr, flush=True)
            return "Failed", [f"Generation failed on {side} (exit {exc.returncode}). See job log."]
    try:
        differences = compare_configs(root / "main", root / "head")
    except ValueError as exc:
        return "Failed", [str(exc)]
    return ("Failed", differences) if differences else ("Identical", [])


def _validate_case(case):
    """Check that the head generates a complete configuration for one layout."""
    version, site, _ = case
    root = Path("../head-model-outputs").resolve() / version / site
    try:
        _generate(Path.cwd(), root, case)
        _configuration_files(root)
    except subprocess.CalledProcessError as exc:
        reason = _skip_reason(exc)
        if reason:
            return f"Skipped: {reason}"
        print(exc.stderr, file=sys.stderr, flush=True)
        return str(exc)
    except ValueError as exc:
        return str(exc)
    return None


def validate_head():
    """Validate all pull-request productions independently of the baseline comparison."""
    cases = _cases(_productions())
    with ThreadPoolExecutor(max_workers=min(4, os.process_cpu_count() or 1)) as workers:
        results = list(workers.map(_validate_case, cases))
    _report_validation(Path("array_report.md"), cases, results)


def _report_validation(path, cases, results):
    """Preserve comparison results and report every layout before failing the job."""
    with path.open("a", encoding="utf-8") as report:
        report.write("\n## Pull-request model validation\n\n")
        for (version, site, _), error in zip(cases, results, strict=True):
            status = "Passed" if error is None else error
            if error is not None and not error.startswith("Skipped"):
                status = f"Failed: {error}"
            report.write(f"- {version} {site}: {status}\n")
    if any(error is not None and not error.startswith("Skipped") for error in results):
        raise SystemExit("Pull-request model generation failed. See array_report.md.")


def main():
    """Write the complete case inventory and fail on any difference or missing output."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "head", "output", "report"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument(
        "--head-models",
        type=Path,
        default=None,
        help="Git repository of simulation models for --head (default: same as --base).",
    )
    args = parser.parse_args()
    cases = _cases(_productions())
    report = [
        "# Array configuration comparison",
        "",
        "| Production | Site | Result |",
        "|---|---|---|",
    ]
    details = []
    failures = 0
    # Each worker runs one generator subprocess at a time. Preserve manifest order in the report.
    with ThreadPoolExecutor(max_workers=min(4, os.process_cpu_count() or 1)) as workers:
        results = list(workers.map(partial(_compare_case, args), cases))
    for (version, site, layout), (status, differences) in zip(cases, results, strict=True):
        failures += status == "Failed"
        if differences:
            details.extend(["", f"## {version} {site} ({layout})", "", *differences])
        report.append(f"| {version} | {site} | {status} |")
    report.extend(["", f"{failures} of {len(cases)} cases failed.", *details])
    args.report.write_text("\n".join(report) + "\n", encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
