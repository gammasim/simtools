"""Generate offline science-test reviews from the runner's published results."""

import hashlib
import json
import logging
import shutil
from pathlib import Path
from uuid import uuid4

from simtools.science_tests import definitions
from simtools.science_tests.review_results import load_snapshots
from simtools.science_tests.review_sections import pages, sections
from simtools.science_tests.review_selection import load_selection
from simtools.visualization.review_bias import render as _bias
from simtools.visualization.review_flasher import render as _flasher
from simtools.visualization.review_gamma import render as _gamma
from simtools.visualization.review_gamma import render_atmosphere
from simtools.visualization.review_records import ReviewRenderResult
from simtools.visualization.review_resources import render as _resources

_INDEX = "README.md"
_MANIFEST = ".science-review.json"
_TOPICS = {
    "bias_curves": ("Bias curves", _bias),
    "nsb_equivalence": ("Night-sky background rates", _gamma),
    "flasher_dc": ("DC flasher illumination", _flasher),
    "flasher_response": ("Flasher response", _flasher),
    "equivalence": ("Gamma trigger probabilities and counts", _gamma),
    "trigger_histograms": ("Trigger distributions", _gamma),
    "compute_resources": ("Computing resources", _resources),
    "atmospheres": ("Atmosphere", render_atmosphere),
}


def _cell(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.5g}"
    return " ".join(str(value).split()).replace("|", r"\|")


def _render(section, topic, destination):
    """Keep missing products visible without generating blank plots."""
    title, renderer = _TOPICS[topic]
    if not (section.candidate.source_paths or section.reference.source_paths):
        return ReviewRenderResult(destination, title, section.runner_reason or "No plot available.")
    try:
        return renderer(section, destination)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        logging.getLogger(__name__).warning("Cannot plot %s: %s", section.test_id, exc)
        return ReviewRenderResult(
            destination, title, "Cannot plot these products. Check the input format and units."
        )


def _details(section, result, page):
    """Write plot-first sections with optional numerical evidence and provenance."""
    sides = [section.candidate, section.reference]
    releases = " vs ".join(side.name for side in sides if side.name)
    mode = section.mode.replace("_", " ")
    lines = [
        f"**{releases}** &middot; {mode} &middot; {section.qualification_role}",
    ]
    if not result.figures:
        lines.append(result.finding)
    if section.runner_reason and section.runner_reason not in result.finding:
        lines.append(section.runner_reason)
    for fig in result.figures:
        path = fig.path.relative_to(page)
        if not fig.path.is_file() or fig.path.suffix != ".png":
            raise ValueError(f"Missing review PNG: {path}")
        lines.extend([f"![{fig.alt_text}]({path.as_posix()})", fig.caption])
    if section.limits:
        lines.append("Configured limits: " + ", ".join(section.limits) + ".")
    if result.values:
        table = ["| Measurement | Value |", "| --- | ---: |"]
        for item in result.values:
            table.append(f"| {_cell(item.name)} | {_cell(item.value)} {_cell(item.unit or '')} |")
        lines.append(
            "<details>\n<summary>Measurements</summary>\n\n" + "\n".join(table) + "\n\n</details>"
        )
    lines.extend(result.source_notes)
    sources = [f"{side.name} run `{side.run_id}`" for side in sides if side.run_id]
    provenance = " &middot; ".join([f"`{section.test_id}`", *sources])
    lines.append(f"<details>\n<summary>Source</summary>\n\n{provenance}\n\n</details>")
    return lines


def _write_page(directory, title, entries, model):
    directory.mkdir(parents=True)
    back = "../" * len(directory.relative_to(model["root"]).parts) + _INDEX
    lines = [
        f"[Science review]({back}) / {model['label']} / Model {model['version']}",
        f"# {title}",
    ]
    plots = 0
    highlights = []
    statuses = []
    for topic, section in entries:
        slug = f"{section.site}-{section.entity_name}-{section.test_id}".replace(" ", "-")
        destination = directory / "figures" / slug
        result = _render(section, topic, destination)
        plots += len(result.figures)
        archived = section.runner_status == "Archived"
        if result.figures and len(highlights) < 3:
            label = f"Archived / {section.site}" if archived else section.site
            highlights.append(f"- **{label} / {_TOPICS[topic][0]}**: {result.finding}")
        if not archived:
            statuses.append(section.runner_status.replace("_", " "))
        lines.append(_heading(section, title, topic))
        lines.extend(_details(section, result, directory))
    if highlights:
        lines.insert(2, "\n".join(highlights))
    if not statuses:
        lines.append("No applicable measurements are configured for this selection.")
    lines.append(f"[Back to the release overview]({back})")
    (directory / _INDEX).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return ", ".join(dict.fromkeys(statuses)) or "No tests", plots


def _attention(records):
    """Put failed or incomplete tests ahead of the navigation table."""
    issues = [
        f"- **{_cell(item['status'])}** / {_cell(item.get('site'))} / `{_cell(item.get('test'))}`"
        for item in records
        if item.get("status") in {"fail", "incomplete", "underpowered", "pending", "warn"}
    ]
    if not issues:
        return []
    if len(issues) > 6:
        issues = [*issues[:6], f"- {len(issues) - 6} more affected tests."]
    return ["## Needs attention", "\n".join(issues)]


def _write_review(bundle, selection, root):
    label = bundle.release["release_label"]
    snapshots = load_snapshots(bundle)
    _, summary, reason = snapshots[label]
    verdict = "Unavailable"
    if summary is not None:
        verdict = "Qualified" if summary["qualified"] else "Not qualified"
    version = bundle.release.get("model_version", "unspecified")
    lines = [f"# Science review &middot; {label}", f"**{verdict}** &middot; Model {version}"]
    if reason:
        lines.append(reason)
    if summary:
        lines.extend(_attention(summary["results"]))
    lines.append("The verdict covers all required tests. Each row lists site-level results.")
    if selection.get("archived_examples"):
        lines.append(
            "Plots labelled **archived** show earlier measurements only. "
            "They do not count towards qualification."
        )
    table = ["| Review | Site test statuses | Plots |", "| --- | --- | ---: |"]
    for page, title, scopes in pages(bundle, selection):
        entries = sections(bundle, snapshots, page, scopes, selection.get("archived_examples"))
        status, plots = _write_page(
            root / page, title, entries, {"label": label, "version": version, "root": root}
        )
        table.append(f"| [{title}]({page.as_posix()}/{_INDEX}) | {_cell(status)} | {plots} |")
    lines.append("\n".join(table))
    (root / _INDEX).write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def _inventory(root):
    """Detect unrelated files and edits before replacing a generated directory."""
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Refusing to replace symlink: {path}")
        if path.is_file() and path != root / _MANIFEST:
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def _publish(stage, output):
    """Keep the previous complete tree until all new files have been written."""
    (stage / _MANIFEST).write_text(json.dumps(_inventory(stage), indent=2) + "\n", encoding="utf-8")
    if not output.exists():
        stage.rename(output)
        return
    manifest = output / _MANIFEST
    if any(output.iterdir()) and (
        not manifest.is_file()
        or _inventory(output) != json.loads(manifest.read_text(encoding="utf-8"))
    ):
        raise ValueError(f"Review directory contains unmanaged files or edits: {output}")
    previous = stage.with_suffix(".previous")
    output.rename(previous)
    try:
        stage.rename(output)
    except OSError:
        previous.rename(output)
        raise
    shutil.rmtree(previous)


def generate_review(release_dir, output_dir):
    """Generate an offline Markdown tree, never changing production or runner outputs."""
    bundle = definitions.load_release(release_dir)
    selection = load_selection(bundle, bundle.release_dir / "review.yml")
    if not str(output_dir).strip():
        raise ValueError("An output directory is required.")
    output = Path(output_dir).absolute()
    if output.is_symlink() or output.resolve().is_relative_to(bundle.release_dir / "reports"):
        raise ValueError("Choose a separate review directory outside the raw reports.")
    stage = output.parent / f".science-review-{uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        _write_review(bundle, selection, stage)
        _publish(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return output / _INDEX


def _heading(section, title, topic):
    if section.runner_status == "Archived":
        return "### Archived example"
    scope = section.site
    if section.entity_kind == "telescope" and section.entity_name != title:
        scope += f" / {section.entity_name}"
    status = _cell(section.runner_status).replace("_", " ")
    return f"## {_TOPICS[topic][0]} &middot; {scope}\n\n**Site test status** &middot; {status}"
