"""Associate selected review pages with current products and runner decisions."""

from pathlib import Path

from simtools.science_tests import definitions as defs
from simtools.science_tests.execution import selected_telescopes
from simtools.science_tests.review_results import (
    current_report,
    observations,
    products,
    reference_label,
    row,
)
from simtools.visualization.review_records import ReviewSection, ReviewSide

_FLASHER = "flasher_response.scan"
_BIAS = "derive.bias_curves"
_OBSERVATIONS = {
    "flasher_response": _FLASHER,
    "bias_curves": _BIAS,
    "flasher_dc": "flasher_dc.scan",
}
_TOPICS = {
    "telescope": {"bias_curves", "nsb_equivalence", "flasher_response", "flasher_dc"},
    "site": {"equivalence", "atmospheres"},
    "layout": {"trigger_histograms"},
    "computing": {"compute_resources"},
}


def pages(bundle, selection):
    """Yield page paths, titles, and individual scopes without grouping statistics."""
    sites = selection["site_keys"]
    for key in ("telescopes", "calibration_devices"):
        for name in selection[key]:
            members = selection.get("associations", {}).get(name, [name])
            scopes = [
                ("telescope", member, site)
                for member in members
                for site in sites
                if member in bundle.suites[site].get("camera_telescopes", [])
            ]
            folder = "telescopes" if key == "telescopes" else "calibration"
            yield Path(folder, name), name, scopes
    for site, label in zip(sites, selection["sites"], strict=True):
        yield Path("sites", label), label, [("site", label, site)]
    for item in selection["layouts"]:
        name = item["name"]
        yield Path("layouts", item["site"], name), name, [("layout", name, item["site_key"])]
    if selection["computing_resources"]:
        yield (
            Path("computing"),
            "Computing resources",
            [("computing", "Computing resources", site) for site in sites],
        )


def _tests(suite, kind, calibration):
    """Show one section per configured comparison, or a standalone measurement."""
    topics = {"flasher_response", "flasher_dc"} if calibration else _TOPICS[kind]
    tests = {
        test: test.split(".")[-1]
        for test in suite["required_tests"]
        if test.startswith("compare.") and test.split(".")[-1] in topics
    }
    for topic, source in _OBSERVATIONS.items():
        if topic in topics and topic not in tests.values() and source in suite["required_tests"]:
            tests[source] = topic
    return tests


def _side(snapshots, label, scope, source, layout):
    if not label:
        return ReviewSide("", False), None
    _, entity, site = scope
    paths, run_id, reason = observations(snapshots[label], site, source, entity, layout)
    return ReviewSide(label, bool(paths), paths, run_id), reason


def _section(bundle, snapshots, scope, test, topic):
    """Keep the site runner status distinct from a telescope's product coverage."""
    kind, name, site = scope
    suite = bundle.suites[site]
    layout = name if kind == "layout" else None
    label = bundle.release["release_label"]
    record = row(snapshots[label][1], site, test)
    policy = bundle.release.get("comparisons", {}).get(test, {})
    source = _OBSERVATIONS.get(topic, test)
    mode = policy.get("mode", "regression" if test.startswith("compare.") else "reference_only")
    reference = reference_label(bundle, test) if mode in ("regression", "cross_chain") else None
    candidate, missing = _side(snapshots, label, scope, source, layout)
    other = ReviewSide(reference or "", False)
    reasons = []
    if source != test:
        comparison = products(current_report(bundle.release_dir, record), test, name)
        candidate = ReviewSide(
            label, candidate.available, candidate.source_paths + comparison, candidate.run_id
        )
    if reference and topic in _OBSERVATIONS:
        other, reason = _side(snapshots, reference, scope, source, layout)
        if reason:
            reasons.append(f"{reference}: {reason}")
    if missing:
        reasons.append(f"{label}: {missing}")
    return ReviewSection(
        kind,
        name,
        suite.get("site_label", site),
        test,
        candidate,
        other,
        mode,
        policy.get("acceptance", "catalogue"),
        record.get("status", "not_run"),
        layout,
        " ".join(reasons) or None,
        _limits(bundle, test),
    )


def sections(bundle, snapshots, page, scopes, examples=None):
    """Restrict each section to the declared scope, including flasher exclusions."""
    for scope in scopes:
        kind, name, site = scope
        suite = bundle.suites[site]
        for test, topic in _tests(suite, kind, page.parts[0] == "calibration").items():
            source = _OBSERVATIONS.get(topic, test)
            if topic == "flasher_dc" and name != _dc_telescope(bundle):
                continue
            if kind == "telescope" and name not in selected_telescopes(suite, source):
                yield (
                    topic,
                    ReviewSection(
                        kind,
                        name,
                        suite.get("site_label", site),
                        test,
                        ReviewSide(bundle.release["release_label"], False),
                        ReviewSide("", False),
                        "not applicable",
                        "excluded",
                        "N/A",
                        runner_reason="Outside the configured telescope selection.",
                    ),
                )
                continue
            current = _section(bundle, snapshots, scope, test, topic)
            yield topic, current
            example = _archived(current, snapshots, site, source, examples or {})
            if example:
                yield topic, example


def _archived(current, snapshots, site, source, examples):
    """Offer explicitly requested historical measurements in isolation only."""
    label = examples.get(source)
    if not label or current.candidate.available or current.reference.available:
        return None
    if label not in {current.candidate.name, current.reference.name}:
        raise ValueError(f"{label} is not a configured source for {source}.")
    bundle = snapshots[label][0]
    if bundle is None or site not in bundle.suites:
        return None
    directory = bundle.release_dir / "reports" / site / source
    paths = products(directory, source, current.entity_name)
    if not paths:
        return None
    return ReviewSection(
        current.entity_kind,
        current.entity_name,
        current.site,
        source,
        ReviewSide(label, True, paths),
        ReviewSide("", False),
        "archived example",
        "excluded from qualification",
        "Archived",
    )


def _dc_telescope(bundle):
    workflow = defs.resolve_workflow(bundle, bundle.catalogue["flasher_dc.scan"]["workflow"])
    return next(
        (
            app["configuration"].get("telescope")
            for app in defs.load_yaml(workflow)["applications"]
            if app["application"] == "simtools-analyze-flasher-dc"
        ),
        None,
    )


def _limits(bundle, test):
    """Show declared maxima for this scope without evaluating them again."""
    rule = bundle.catalogue.get(test, {}).get("acceptance_rule")
    labels = []
    for metric in bundle.rules.get(rule, {}).get("metrics", []):
        select = metric.get("select", {})
        if select.get("scope") == "whole_array":
            name = f"{select['plot']} ({select['metric']}, {metric['key']})"
        elif metric["key"].endswith("_relative_difference"):
            name = metric["key"].split(".")[-1].replace("_", " ")
        else:
            continue
        if "maximum" in metric:
            labels.append(f"{name} <= {metric['maximum']}")
    return tuple(labels)
