"""Resolve the reference and acceptance policy of each science test.

A release can declare a comparison mode for each test under ``comparisons``:

- ``regression``: compare with a previous release (the release baseline by default).
- ``cross_chain``: compare with a dedicated reference release named under ``references``.
- ``absolute``: apply an acceptance rule that needs no reference products.
- ``reference_only``: record products for later releases. A test that can only run as a
  comparison is not executed and reports that no reference exists.

Tests without a declared mode use the release baseline and the status of their acceptance rule.
"""

from dataclasses import replace
from pathlib import Path

from simtools.science_tests import definitions as defs
from simtools.science_tests.acceptance import REASON_KEY, STATUS_KEY, UNDERPOWERED

MODE_KEY = "mode"
REFERENCE_KEY = "reference"
ACCEPTANCE_KEY = "acceptance"
REGRESSION = "regression"
CROSS_CHAIN = "cross_chain"
ABSOLUTE = "absolute"
REFERENCE_ONLY = "reference_only"
ADVISORY = "advisory"
NO_REFERENCE = "no_reference"
REFERENCE_CREATED = "reference_created"
_COMPARISONS_KEY = "comparisons"
_REFERENCES_KEY = "references"
_BASELINE_KEY = "baseline"
_BASELINE_IMAGE_PATH = "__SCIENCE_BASELINE_IMAGE_PATH__"
_REFERENCE_MODES = (REGRESSION, CROSS_CHAIN)


def validate_comparisons(bundle):
    """Require a consistent mode and reference for each declared or required comparison.

    Does nothing for a release without ``comparisons``.

    Parameters
    ----------
    bundle : simtools.science_tests.definitions.ReleaseDefinition
        Release definitions.
    """
    comparisons = bundle.release.get(_COMPARISONS_KEY)
    if comparisons is None:
        return
    errors = []
    for test_id, policy in comparisons.items():
        if test_id not in bundle.catalogue:
            errors.append(f"{test_id}: not in the test catalogue.")
            continue
        error = _policy_error(bundle.release, policy, defs.test_definition(bundle, test_id))
        if error:
            errors.append(f"{test_id}: {error}")
    required = {test_id for suite in bundle.suites.values() for test_id in suite["required_tests"]}
    errors.extend(
        f"{test_id}: required comparison without a declared mode."
        for test_id in sorted(required - comparisons.keys())
        if defs.test_definition(bundle, test_id)["uses_baseline"]
    )
    if errors:
        raise ValueError("Invalid science-test comparisons:\n- " + "\n- ".join(errors))


def _policy_error(release, policy, definition):
    """Return the inconsistency between a policy, its release and its test, or None."""
    mode, reference = policy[MODE_KEY], policy.get(REFERENCE_KEY)
    if mode in _REFERENCE_MODES:
        return _reference_error(release, mode, reference, definition)
    if reference:
        return f"mode {mode} does not use a reference."
    if mode == ABSOLUTE and definition["uses_baseline"]:
        return "mode absolute requires a workflow without baseline products."
    if mode == ABSOLUTE and not definition["rule"].get("metrics"):
        return "mode absolute requires an acceptance rule with metrics."
    return None


def _reference_error(release, mode, reference, definition):
    """Return why a mode cannot compare with its reference, or None."""
    if not definition["uses_baseline"]:
        return f"mode {mode} requires a workflow that reads baseline products."
    if reference and reference not in release.get(_REFERENCES_KEY, {}):
        return f"unknown reference {reference!r}."
    if mode == CROSS_CHAIN and not reference:
        return "mode cross_chain requires a reference."
    if not reference and not release.get(_BASELINE_KEY):
        return "mode regression requires a reference or a release baseline."
    return None


def reference_bundles(bundle):
    """Return the release definitions with each named reference as baseline.

    Parameters
    ----------
    bundle : simtools.science_tests.definitions.ReleaseDefinition
        Release definitions.

    Returns
    -------
    dict
        Release definitions by reference name.
    """
    return {name: _with_reference(bundle, name) for name in bundle.release.get(_REFERENCES_KEY, {})}


def test_bundle(bundle, test_id):
    """Return the release definitions with the reference of one test as baseline.

    Parameters
    ----------
    bundle : simtools.science_tests.definitions.ReleaseDefinition
        Release definitions.
    test_id : str
        Test name.

    Returns
    -------
    simtools.science_tests.definitions.ReleaseDefinition
        Definitions whose baseline label and path select the declared reference. Tests that
        use no reference have no baseline.
    """
    policy = bundle.release.get(_COMPARISONS_KEY, {}).get(test_id, {})
    if policy.get(REFERENCE_KEY):
        return _with_reference(bundle, policy[REFERENCE_KEY])
    if policy.get(MODE_KEY) in (ABSOLUTE, REFERENCE_ONLY):
        return _with_baseline(
            bundle,
            {key: value for key, value in bundle.release.items() if key != _BASELINE_KEY},
            {defs.BASELINE_PATH: None},
        )
    return bundle


def _with_reference(bundle, name):
    """Select a sibling flavour, or a reference release stored beside the release baseline."""
    reference = bundle.release[_REFERENCES_KEY][name]
    flavour = reference.get("flavour")
    if flavour:
        label = f"{bundle.release['release_label']}-{flavour}"
        root = bundle.context.get(defs.CANDIDATE_PATH)
        path = root and str(Path(root) / flavour)
    else:
        label = reference["release"]
        baseline_path = bundle.context.get(defs.BASELINE_PATH)
        path = baseline_path and str(Path(baseline_path).parent / label)
    selected = _with_baseline(
        bundle,
        bundle.release
        | {_BASELINE_KEY: label, defs.DECLARED_AXIS_KEY: reference[defs.DECLARED_AXIS_KEY]},
        {defs.BASELINE_PATH: path},
    )
    selected.reference_flavour = flavour
    return selected


def _with_baseline(bundle, release, context):
    """Copy release definitions with another baseline and without the image of the old one."""
    selected = replace(
        bundle, release=release, context=bundle.context | {_BASELINE_IMAGE_PATH: None} | context
    )
    selected.workflow_release_dir = bundle.workflow_release_dir
    return selected


def lacks_reference(definition):
    """Return whether a comparison is declared to have no reference.

    Parameters
    ----------
    definition : dict
        Test definition with ``comparison`` and ``uses_baseline``.

    Returns
    -------
    bool
        True for a ``reference_only`` test whose workflow reads baseline products.
    """
    return bool(
        definition["uses_baseline"] and definition["comparison"].get(MODE_KEY) == REFERENCE_ONLY
    )


def apply_policy(evaluated, policy):
    """Return an evaluated test result with the status set by its comparison policy.

    Execution states such as incomplete or pending are kept, so a missing product never
    becomes an accepted result.

    Parameters
    ----------
    evaluated : dict
        Result with ``status`` and an optional reason.
    policy : dict
        Comparison policy; empty for a test without a declared mode.

    Returns
    -------
    dict
        Updated copy of the result.
    """
    status = evaluated[STATUS_KEY]
    advisory = policy.get(ACCEPTANCE_KEY) == ADVISORY
    creates_reference = policy.get(MODE_KEY) == REFERENCE_ONLY
    if creates_reference and (status == "pass" or (status == "warn" and advisory)):
        return (
            {REASON_KEY: "Reference products recorded."}
            | evaluated
            | {STATUS_KEY: REFERENCE_CREATED}
        )
    if advisory and status in ("fail", "warn", UNDERPOWERED):
        return evaluated | {
            STATUS_KEY: ADVISORY,
            REASON_KEY: f"Review required: {evaluated.get(REASON_KEY, status)}",
        }
    return evaluated
