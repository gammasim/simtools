"""Check that the external software and data of a simulation chain are installed."""

import importlib.util
import logging

from simtools.runtime import context as run_context
from simtools.runtime import corsika_interaction_tables, software_catalog
from simtools.utils.geometry import source_zenith_angle

_logger = logging.getLogger(__name__)


def validate_simulation_dependencies(software, context=None):
    """Validate external software and data required by a simulation.

    Parameters
    ----------
    software : iterable of str
        Software needed by the stages of the simulation chain (names of the software catalog,
        ``resources/simulation_software.yml``; its ``dependency`` selects the check).

    Raises
    ------
    ValueError
        If the software is unknown, the CORSIKA interaction-table manifest is
        invalid, or a required dependency is unavailable.
    """
    context = context or run_context.RunContext.from_environment()
    required = frozenset({software} if isinstance(software, str) else software)
    unknown = required - set(software_catalog.software_names())
    if unknown:
        raise ValueError(f"Unknown simulation software: {', '.join(sorted(unknown))}")

    errors = []
    for name in sorted(required):
        entry = software_catalog.software(name)
        _DEPENDENCY_CHECKS[entry["dependency"]](errors, name, entry, context)
    if errors:
        raise ValueError("Simulation dependencies are unavailable:\n- " + "\n- ".join(errors))


def _python_package(package):
    """Return the location of a Python package; raise ValueError if it is not installed."""
    specification = importlib.util.find_spec(package)
    if specification is None:
        raise ValueError(f"the {package} package is not installed")
    return specification.origin or next(iter(specification.submodule_search_locations))


def _check_python_package(errors, name, entry, _context):
    """Check a software installed as a Python package (catalog ``package``)."""
    _collect_dependency_error(errors, name, lambda: _python_package(entry["package"]))


def _check_sim_telarray(errors, name, _entry, context):
    """Check the sim_telarray executable."""
    _collect_dependency_error(errors, name, lambda: context.software.sim_telarray_exe)


def _check_corsika(errors, _name, _entry, context):
    """Check the CORSIKA executable of the atmosphere geometry and the interaction tables."""
    geometry = "curved" if _uses_curved_atmosphere(context) else "flat"
    _collect_dependency_error(
        errors, f"CORSIKA ({geometry})", lambda: _corsika_executable(geometry, context)
    )
    try:
        table_path = context.software.corsika_interaction_table_path
        errors.extend(
            corsika_interaction_tables.validate_corsika_interaction_tables(table_path, context)
        )
    except (FileNotFoundError, PermissionError, TypeError, ValueError) as exc:
        errors.append(f"CORSIKA interaction tables: {exc}")


#: Installation checks by the ``dependency`` of a software catalog entry.
_DEPENDENCY_CHECKS = {
    "python_package": _check_python_package,
    "sim_telarray": _check_sim_telarray,
    "corsika": _check_corsika,
}


def _collect_dependency_error(errors, name, getter):
    """Append a dependency access error to a shared validation result."""
    try:
        if getter() is None:
            raise FileNotFoundError("not configured")
    except (FileNotFoundError, PermissionError, TypeError, ValueError) as exc:
        errors.append(f"{name}: {exc}")


def _uses_curved_atmosphere(context=None):
    """Return whether the primary zenith (pointing and source offset) selects curved CORSIKA."""
    try:
        context = context or run_context.RunContext.from_environment()
        args = context.args
        return source_zenith_angle(args, default_zenith=None) >= args[
            "curved_atmosphere_min_zenith_angle"
        ].to_value("deg")
    except AttributeError, KeyError, TypeError:
        return False


def _corsika_executable(geometry, context=None):
    """Return the configured CORSIKA executable for an atmosphere geometry."""
    context = context or run_context.RunContext.from_environment()
    variants = getattr(context.software, "corsika_build_variants", None)
    if variants is not None:
        requested = (
            context.software.he_interaction.lower(),
            context.software.le_interaction.lower(),
            geometry.lower(),
        )
        for variant in variants:
            available = (
                variant.he_hadronic_model,
                variant.le_hadronic_model,
                variant.atmosphere_geometry,
            )
            if available == requested:
                return context.software.corsika_path / variant.executable
        available_text = ", ".join(
            sorted(
                f"{variant.he_hadronic_model}/{variant.le_hadronic_model}/"
                f"{variant.atmosphere_geometry}"
                for variant in variants
            )
        )
        raise ValueError(
            "Unsupported CORSIKA build variant "
            f"{requested[0]}/{requested[1]}/{requested[2]}. Available variants: {available_text}"
        )
    if geometry == "curved":
        return getattr(context.software, "corsika_exe_curved", None)
    return context.software.corsika_exe
