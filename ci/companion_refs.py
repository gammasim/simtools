#!/usr/bin/env python3
"""Select companion development branches for CI of the gammasim repositories.

For each companion repository the ref used by CI is, in this order:

1. the override variable ``COMPANION_<NAME>_REF``;
2. the branch with the same name as the current branch, if it exists in that repository,
   the pipeline is not a tag pipeline or a default-branch pipeline, and ``COMPANION_REFS``
   is not ``off``;
3. the default ref given by the caller (``None`` means no default).

Subcommands: ``resolve`` prints one ref, ``models-flavor`` prints the simulation-model
repository (production or development) that holds the companion ref, ``install`` runs one
``pip install`` call and ``report`` summarises the refs used by a pipeline.
"""

import argparse
import functools
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

# Repository URLs are read from the simtools dependency catalog (one level above ci/):
# repository key -> (section, field) in dependency_versions.yml.
CATALOG_FILE = Path(__file__).resolve().parents[1] / "dependency_versions.yml"
REPOSITORIES = {
    "simtools": ("simtools", "source-url"),
    "obdeect": ("obdeect", "source-url"),
    "simtools-tests": ("simtools-tests", "source-url"),
    "simulation-models": ("model-repository", "repository-url"),
    "simulation-models-dev": ("model-repository", "development-repository-url"),
    "parameter-setting": ("parameter-setting", "source-url"),
}
DEFAULT_BRANCHES = ("main", "master")
FLAVORS = ("production", "development")
UNDEFINED_DEFAULT = "-"
PLACEHOLDER_CLONE_ROOT = Path("<tmpdir>") / "obdeect"
REF_PATTERN = re.compile(r"[A-Za-z\d._/-]+")
LS_REMOTE_TIMEOUT = 60  # seconds
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


def load_yaml(path):
    """Return the parsed YAML file; installs PyYAML first if it is missing."""
    try:
        import yaml  # pylint: disable=import-outside-toplevel
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml"], check=True)
        import yaml  # pylint: disable=import-outside-toplevel
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


@functools.cache
def repository_urls(catalog_file=CATALOG_FILE):
    """Return the repository URL per key from the dependency catalog."""
    catalog = load_yaml(catalog_file)
    return {key: catalog[section][field] for key, (section, field) in REPOSITORIES.items()}


def env_name(key):
    """Return the variable name part for a repository key (simtools-tests -> SIMTOOLS_TESTS)."""
    return key.upper().replace("-", "_")


# Git branch-name rules (git check-ref-format --branch) for names restricted to REF_PATTERN.
REF_RULES = (
    (
        lambda value: REF_PATTERN.fullmatch(value) is None,
        "use letters, digits, '.', '_', '/' and '-' only",
    ),
    (lambda value: value.startswith("-"), "must not start with '-'"),
    (lambda value: ".." in value, "must not contain '..'"),
    (lambda value: value.endswith("."), "must not end with '.'"),
    (lambda value: "" in value.split("/"), "must not start or end with '/' or contain '//'"),
    (
        lambda value: any(part.startswith(".") for part in value.split("/")),
        "no path component may start with '.'",
    ),
    (
        lambda value: any(part.endswith(".lock") for part in value.split("/")),
        "no path component may end with '.lock'",
    ),
)


def _ref_format_error(value):
    """Return why value is not a valid git branch, tag or SHA name, or None if it is."""
    return next((message for broken, message in REF_RULES if broken(value)), None)


def validate_ref(value, description):
    """Return the value if it is a valid git branch, tag or SHA name, else raise ValueError."""
    error = _ref_format_error(value)
    if error:
        raise ValueError(f"Invalid {description} {value!r}: {error}")
    return value


def current_branch(environ=os.environ):
    """Return the name of the branch or merge request source branch of this pipeline."""
    for name in (
        "COMPANION_BRANCH",
        "CI_MERGE_REQUEST_SOURCE_BRANCH_NAME",
        "CI_COMMIT_BRANCH",
        "GITHUB_HEAD_REF",
    ):
        if environ.get(name):
            return environ[name]
    if environ.get("GITHUB_REF_TYPE") == "branch":
        return environ.get("GITHUB_REF_NAME", "")
    return ""


def companion_branch_allowed(branch, environ=os.environ):
    """Return True if companion branches may be used for this pipeline and branch."""
    if environ.get("COMPANION_REFS") == "off":
        return False
    if environ.get("CI_COMMIT_TAG") or environ.get("GITHUB_REF_TYPE") == "tag":
        return False
    default_branches = {*DEFAULT_BRANCHES, environ.get("CI_DEFAULT_BRANCH", "")}
    return branch not in default_branches


def branch_exists(url, branch):
    """Return True if the branch exists in the remote repository.

    Any failure other than a missing branch (exit code 2), including a timeout, prints a
    warning and returns False, so the caller falls back to the default ref. Git never prompts
    for credentials.
    """
    return _remote_refs(url, "--heads", f"refs/heads/{branch}") is not None


def _remote_refs(url, option, *patterns):
    command = ["git", "ls-remote", "--exit-code", option, url, *patterns]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=LS_REMOTE_TIMEOUT,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except subprocess.TimeoutExpired:
        print(
            f"warning: git ls-remote for {url} timed out after {LS_REMOTE_TIMEOUT} s",
            file=sys.stderr,
        )
        return None
    except OSError as exc:
        print(f"warning: cannot run git ls-remote for {url}: {exc}", file=sys.stderr)
        return None
    if result.returncode == 0:
        return result.stdout.splitlines()
    if result.returncode != 2:
        print(
            f"warning: git ls-remote failed for {url} (exit {result.returncode}), "
            f"Git error: {result.stderr.strip()}",
            file=sys.stderr,
        )
    return None


def resolve_ref(key, default, environ=os.environ):
    """Return (ref, reason) for a repository key; ref is None when no ref applies.

    The reason is "override", "companion branch" or "default".
    """
    url = repository_urls()[key]
    override = environ.get(f"COMPANION_{env_name(key)}_REF")
    if override:
        return validate_ref(override, f"override for {key}"), "override"
    branch = current_branch(environ)
    if branch and companion_branch_allowed(branch, environ):
        try:
            validate_ref(branch, "branch name")
        except ValueError as exc:
            print(f"warning: {exc}; companion branches not used", file=sys.stderr)
        else:
            if branch_exists(url, branch):
                return branch, "companion branch"
    if default is not None:
        validate_ref(default, f"default for {key}")
    return default, "default"


def command_resolve(args):
    """Print the ref for one repository on stdout and its reason on stderr."""
    ref, reason = resolve_ref(args.repo, args.default)
    print(f"{args.repo}: {reason}", file=sys.stderr)
    print(ref or "")
    return 0


def models_flavor(default):
    """Return the simulation-model repository flavor of the companion ref.

    "production" if simulation-models has an override or companion branch, else
    "development" if simulation-models-dev has one, else the default flavor.
    """
    if resolve_ref("simulation-models", None)[0] is not None:
        return "production"
    if resolve_ref("simulation-models-dev", None)[0] is not None:
        return "development"
    return default


def command_models_flavor(args):
    """Print the simulation-model repository flavor on stdout."""
    print(models_flavor(args.default))
    return 0


def run_command(command, dry_run):
    """Print a command and run it unless dry_run is set."""
    print(shlex.join(command))
    if not dry_run:
        subprocess.run(command, check=True)


def simtools_requirements(args):
    """Return the pip arguments that select simtools (from a path or from git)."""
    extras = f"[{args.extras}]" if args.extras else ""
    if args.simtools_source:
        requirement = f"{args.simtools_source}{extras}"
        return ["-e", requirement] if args.editable else [requirement]
    ref, _ = resolve_ref("simtools", args.simtools_default)
    url = repository_urls()["simtools"]
    return [f"gammasimtools{extras} @ git+{url}@{ref}"]


def clone_obdeect(root, ref, dry_run):
    """Clone obdeect with full history and check out the ref (branch or SHA)."""
    url = repository_urls()["obdeect"]
    run_command(["git", "clone", "--filter=blob:none", url, str(root)], dry_run)
    run_command(["git", "-C", str(root), "checkout", ref], dry_run)


def obdeect_paths(root):
    """Return the src/* component directories (sorted) followed by the clone root."""
    components = sorted(path for path in (root / "src").glob("*") if path.is_dir())
    return [str(path) for path in components] + [str(root)]


def install_packages(args, obdeect_ref, root):
    """Clone obdeect (if a ref is given) and run one pip install for the selected packages."""
    requirements = []
    if obdeect_ref is not None:
        clone_obdeect(root, obdeect_ref, args.dry_run)
        requirements += obdeect_paths(root)
        if args.dry_run:
            print("# src/*/ components of obdeect are added after the clone", file=sys.stderr)
    if not args.obdeect_only:
        requirements += simtools_requirements(args)
    command = [sys.executable, "-m", "pip", "install", *requirements]
    command += shlex.split(args.pip_args)
    run_command(command, args.dry_run)
    return 0


def command_install(args):
    """Install simtools and, if an obdeect ref resolves, obdeect in one pip call."""
    if args.editable and not args.simtools_source:
        raise ValueError("--editable requires --simtools-source")
    obdeect_ref, _ = resolve_ref("obdeect", None)
    print(f"obdeect: {obdeect_ref or UNDEFINED_DEFAULT}", file=sys.stderr)
    if obdeect_ref is None and args.obdeect_only:
        print("No obdeect ref resolved; nothing to install.")
        return 0
    if obdeect_ref is None or args.dry_run:
        return install_packages(args, obdeect_ref, PLACEHOLDER_CLONE_ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        return install_packages(args, obdeect_ref, Path(tmp) / "obdeect")


def parse_defaults(items):
    """Parse KEY=REF items into a dict; REF '-' means no default."""
    defaults = {}
    for item in items:
        key, _, ref = item.partition("=")
        if key not in REPOSITORIES or not ref:
            raise ValueError(f"Invalid --defaults entry {item!r}: use KEY=REF with a known KEY")
        defaults[key] = None if ref == UNDEFINED_DEFAULT else ref
    return defaults


def _is_development_ref(key, ref, reason):
    if reason == "companion branch":
        return True
    if reason != "override" or SHA_PATTERN.fullmatch(ref):
        return False

    # Exempt only confirmed tags with no matching branch.
    tag = f"refs/tags/{ref}"
    lines = _remote_refs(repository_urls()[key], "--refs", f"refs/heads/{ref}", tag)
    return not lines or [line.partition("\t")[2] for line in lines] != [tag]


def env_lines(rows):
    """Return COMPANION_<NAME>_REF=<ref> lines for the resolved refs."""
    return "".join(
        f"COMPANION_{env_name(key)}_REF={ref}\n" for key, ref, _ in rows if ref is not None
    )


def append_github_outputs(rows):
    """Append refs to $GITHUB_ENV and a markdown table to $GITHUB_STEP_SUMMARY if set."""
    env_file = os.environ.get("GITHUB_ENV")
    if env_file:
        with open(env_file, "a", encoding="utf-8") as file:
            file.write(env_lines(rows))
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        lines = ["| Repository | Ref | Source |", "|---|---|---|"]
        lines += [f"| {key} | {ref or UNDEFINED_DEFAULT} | {reason} |" for key, ref, reason in rows]
        with open(summary_file, "a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")


def format_warning(message):
    """Return the warning text, as a GitHub Actions annotation when running in GitHub."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return f"::warning::{message}"
    return f"warning: {message}"


def command_report(args):
    """Print the refs of all repositories, write them out, and warn about development refs."""
    defaults = parse_defaults(args.defaults)
    rows = []
    for key in args.repos:
        ref, reason = resolve_ref(key, defaults.get(key))
        rows.append((key, ref, reason))
        print(f"{key}: {ref or UNDEFINED_DEFAULT} ({reason})")
    if args.env_file:
        Path(args.env_file).write_text(env_lines(rows), encoding="utf-8")
    append_github_outputs(rows)
    development = [
        (key, ref, reason)
        for key, ref, reason in rows
        if ref is not None and _is_development_ref(key, ref, reason)
    ]
    for key, ref, reason in development:
        print(
            format_warning(f"{key} uses development ref '{ref}' ({reason})"),
            file=sys.stderr,
        )
    return 1 if args.strict and development else 0


def build_parser():
    """Return the argument parser with the four subcommands."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolve = subparsers.add_parser("resolve", help="print the ref of one repository")
    resolve.add_argument("repo", choices=sorted(REPOSITORIES))
    resolve.add_argument("--default", default=None, help="ref used when no companion applies")
    resolve.set_defaults(handler=command_resolve)

    flavor = subparsers.add_parser(
        "models-flavor", help="print the simulation-model repository of the companion ref"
    )
    flavor.add_argument(
        "--default",
        choices=FLAVORS,
        default="production",
        help="flavor used when no companion applies",
    )
    flavor.set_defaults(handler=command_models_flavor)

    install = subparsers.add_parser("install", help="pip install simtools and obdeect")
    install.add_argument("--simtools-default", default="main", help="simtools ref if no companion")
    install.add_argument("--simtools-source", help="install simtools from this local path")
    install.add_argument("--editable", action="store_true", help="editable install (local path)")
    install.add_argument("--extras", help="comma-separated extras, e.g. tests")
    install.add_argument("--obdeect-only", action="store_true", help="install only obdeect")
    install.add_argument("--dry-run", action="store_true", help="print commands, run none")
    install.add_argument("--pip-args", default="", help="extra arguments for pip install")
    install.set_defaults(handler=command_install)

    report = subparsers.add_parser("report", help="report the refs used by this pipeline")
    report.add_argument(
        "--repos", nargs="+", default=sorted(REPOSITORIES), choices=sorted(REPOSITORIES)
    )
    report.add_argument(
        "--defaults",
        nargs="*",
        default=[],
        metavar="KEY=REF",
        help="default ref per repository, '-' for none",
    )
    report.add_argument("--env-file", help="write COMPANION_<NAME>_REF lines to this file")
    report.add_argument(
        "--strict", action="store_true", help="exit 1 if a development ref is in use"
    )
    report.set_defaults(handler=command_report)
    return parser


def main(argv=None):
    """Run the subcommand and return the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
