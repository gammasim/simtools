#!/usr/bin/env python3
"""Check that Python packages pinned in the dependency catalog are used consistently.

A section of ``dependency_versions.yml`` with a ``version`` key (for example
``obdeect: {version: 0.18.0}``) pins the Python package of the same name. The catalog is the
single source of these versions. Subcommands:

- ``check-pyproject``: ``pyproject.toml`` must require exactly each pinned version (``==``).
- ``check-installed``: each pinned package must be installed in its pinned version, unless it
  was installed from a source directory or a VCS URL (PEP 610 ``direct_url.json``), as the CI
  companion installation (``ci/companion_refs.py install``) does.
"""

import argparse
import importlib.util
import json
import sys
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CATALOG_FILE = REPOSITORY_ROOT / "dependency_versions.yml"
PYPROJECT_FILE = REPOSITORY_ROOT / "pyproject.toml"
COMPANION_REFS_FILE = Path(__file__).resolve().with_name("companion_refs.py")


def _companion_refs():
    """Return the companion_refs module loaded from its path (ci/ is not a package)."""
    spec = importlib.util.spec_from_file_location("companion_refs", COMPANION_REFS_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pinned_versions(catalog_file=CATALOG_FILE):
    """Return {package: Version} for each catalog section with a version key."""
    catalog = _companion_refs().load_yaml(catalog_file)
    pins = {
        name: Version(str(section["version"]))
        for name, section in catalog.items()
        if isinstance(section, dict) and "version" in section
    }
    if not pins:
        raise ValueError(f"{catalog_file} pins no package (no section with a version key).")
    return pins


def pyproject_requirements(pyproject_file=PYPROJECT_FILE):
    """Return {name: [Requirement, ...]} for the project dependencies of pyproject.toml."""
    with open(pyproject_file, "rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]
    requirements = {}
    for entry in dependencies:
        requirement = Requirement(entry)
        requirements.setdefault(requirement.name, []).append(requirement)
    return requirements


def pyproject_error(package, requirements, expected):
    """Return why the requirements do not pin the expected version, or None if they do."""
    if len(requirements) != 1:
        return (
            f"pyproject.toml must list {package} exactly once in project.dependencies "
            f"(found {len(requirements)}); dependency_versions.yml pins {package} {expected}."
        )
    specifiers = list(requirements[0].specifier)
    if (
        len(specifiers) == 1
        and specifiers[0].operator == "=="
        and Version(specifiers[0].version) == expected
    ):
        return None
    return (
        f"pyproject.toml requires '{requirements[0]}', but dependency_versions.yml pins "
        f"{package} {expected}. Set the requirement to '{package}=={expected}' or change "
        f"{package}.version in dependency_versions.yml."
    )


def installed_error(package, installed, expected):
    """Return why the installed version differs from the expected one, or None if it matches."""
    if installed is None:
        return f"{package} is not installed; dependency_versions.yml pins {package} {expected}."
    if Version(installed) == expected:
        return None
    return (
        f"Installed {package} {installed} differs from {package} {expected} pinned in "
        f"dependency_versions.yml. Install '{package}=={expected}', or set a companion ref "
        "(ci/README.md) to test against a development branch."
    )


def installed_version(package):
    """Return the installed version of a package, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def source_url(package):
    """Return the URL a package was installed from if it is a directory or VCS, else None."""
    try:
        text = metadata.distribution(package).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    direct_url = json.loads(text)
    if "dir_info" in direct_url or "vcs_info" in direct_url:
        return direct_url["url"]
    return None


def _report(errors):
    """Print the errors and return the exit code."""
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if errors else 0


def command_check_pyproject(args):
    """Return 0 if pyproject.toml pins every catalog version, else print errors and return 1."""
    requirements = pyproject_requirements(args.pyproject)
    errors = [
        pyproject_error(package, requirements.get(package, []), expected)
        for package, expected in pinned_versions(args.catalog).items()
    ]
    return _report([error for error in errors if error])


def command_check_installed(args):
    """Return 0 if each pinned package is installed in its version or from source."""
    errors = []
    for package, expected in pinned_versions(args.catalog).items():
        installed = installed_version(package)
        url = source_url(package) if installed is not None else None
        if url is not None:
            print(f"{package} {installed} installed from source {url}; {expected} not enforced.")
            continue
        error = installed_error(package, installed, expected)
        if error:
            errors.append(error)
        else:
            print(f"{package} {installed} matches dependency_versions.yml.")
    return _report(errors)


def build_parser():
    """Return the argument parser with the two subcommands."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--catalog", type=Path, default=CATALOG_FILE, help="dependency catalog")
    subparsers = parser.add_subparsers(dest="command", required=True)
    pyproject = subparsers.add_parser("check-pyproject", help="check the pyproject.toml pins")
    pyproject.add_argument("--pyproject", type=Path, default=PYPROJECT_FILE)
    pyproject.set_defaults(handler=command_check_pyproject)
    installed = subparsers.add_parser("check-installed", help="check the installed versions")
    installed.set_defaults(handler=command_check_installed)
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
