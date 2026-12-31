"""Compare provenance axes between a baseline and a candidate science-test run.

Each run is described by a mapping with the keys listed in ``AXES``. A missing key or a
``None`` value is unknown. An unknown value on either side counts as differing, so an
unverifiable axis can never be mistaken for an unchanged one.
"""

from simtools.runtime.provenance import SOFTWARE_VERSIONS

# Release fields for provenance axes; the software chain is resolved separately.
RELEASE_FIELDS = {
    "simtools": "simtools_version",
    "simulation_software": None,
    "models_revision": "simulation_models_git_revision",
    "model_version": "model_version",
    "interaction_model": "interaction_model",
}
# Versions of the simulation software, read from the runtime image of each release.
SOFTWARE_AXES = tuple(SOFTWARE_VERSIONS)
AXES = (*RELEASE_FIELDS, *SOFTWARE_AXES)


def _value(provenance, axis):
    """Return the axis value as a comparable object, or ``None`` when unknown."""
    value = provenance.get(axis)
    return list(value) if isinstance(value, tuple) else value


def _compare(baseline, candidate):
    """Return the sorted ``(differing, unknown)`` axis lists of two provenance mappings."""
    unknown = sorted(
        axis for axis in AXES if _value(baseline, axis) is None or _value(candidate, axis) is None
    )
    differing = sorted(
        axis
        for axis in AXES
        if axis in unknown or _value(baseline, axis) != _value(candidate, axis)
    )
    return differing, unknown


def unknown_axes(baseline, candidate):
    """Return the sorted axes whose value is unknown on either side.

    Parameters
    ----------
    baseline : dict
        Baseline provenance keyed by axis name.
    candidate : dict
        Candidate provenance keyed by axis name.

    Returns
    -------
    list of str
        Sorted axis names with an unknown value in ``baseline`` or ``candidate``.
    """
    return _compare(baseline, candidate)[1]


def differing_axes(baseline, candidate):
    """Return the sorted axes whose values differ between baseline and candidate.

    Lists are compared as ordered lists, so a reordered chain counts as a difference.
    Unknown axes are included as well.

    Parameters
    ----------
    baseline : dict
        Baseline provenance keyed by axis name.
    candidate : dict
        Candidate provenance keyed by axis name.

    Returns
    -------
    list of str
        Sorted axis names that differ or are unknown.
    """
    return _compare(baseline, candidate)[0]


def declared_axes(declared_axis):
    """Return the sorted declared axes as a list.

    Parameters
    ----------
    declared_axis : str, list, tuple or None
        One axis name, a list or tuple of axis names, or ``None`` for no declared axis.

    Returns
    -------
    list of str
        Sorted, de-duplicated declared axes; empty when ``declared_axis`` is ``None``.

    Raises
    ------
    ValueError
        If an entry is not one of ``AXES`` or the value has an unsupported type.
    """
    if declared_axis is None:
        return []
    if isinstance(declared_axis, str):
        entries = [declared_axis]
    elif isinstance(declared_axis, (list, tuple)):
        entries = list(declared_axis)
    else:
        raise ValueError(
            f"Declared axes must be an axis name or a list of names: {declared_axis!r}"
        )
    for axis in entries:
        if axis not in AXES:
            raise ValueError(f"Unknown provenance axis '{axis}'; expected one of {AXES}.")
    return sorted(set(entries))


def check_single_axis(baseline, candidate, declared_axis):
    """Check that the differing axes between two runs are exactly the declared axes.

    Parameters
    ----------
    baseline : dict
        Baseline provenance keyed by axis name.
    candidate : dict
        Candidate provenance keyed by axis name.
    declared_axis : str, list, tuple or None
        The axis or axes the test is designed to vary. A string is a one-element list.
        ``None`` means the runs must be identical.

    Returns
    -------
    dict
        ``ok`` (bool), ``differing`` and ``unknown`` (sorted axis lists) and a
        human-readable ``message``. ``ok`` is true only when the differing axes equal the
        declared axes exactly and neither side has unknown values.

    Raises
    ------
    ValueError
        If a declared axis is not one of ``AXES``.
    """
    expected = declared_axes(declared_axis)
    differing, unknown = _compare(baseline, candidate)
    ok = differing == expected and not unknown

    if ok:
        message = (
            "No provenance axis differs, as declared."
            if not expected
            else f"Only the declared axes {expected} differ."
        )
    else:
        problems = [
            f"declared axis '{axis}' did not change" for axis in expected if axis not in differing
        ]
        problems += [
            f"undeclared axis '{axis}' differs" + (" (unknown value)" if axis in unknown else "")
            for axis in differing
            if axis not in expected
        ]
        problems += [
            f"declared axis '{axis}' has an unknown value" for axis in unknown if axis in expected
        ]
        message = "; ".join(problems)
    return {
        "ok": ok,
        "differing": differing,
        "unknown": unknown,
        "message": message,
    }
