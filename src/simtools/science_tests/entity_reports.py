"""Write one science-test report per entity from all flavours of a release and its baseline.

An entity is an array element (``LSTN-01``), a site (``OBS-North``), ``calibration`` (the
calibration devices of all telescopes) or ``computing``. Each
entity has one page, ``reports/<entity>/README.md``, with one section per test: a figure
overlaying every source (each flavour of the release, the baseline release, measurements),
a table of key numbers, and the runner checks with one status per test.
"""

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from simtools.io import science_products
from simtools.runtime.provenance import IMAGE_KEY, SOFTWARE_VERSIONS
from simtools.science_tests import definitions as defs
from simtools.science_tests import illuminator
from simtools.science_tests.execution import selected_telescopes
from simtools.science_tests.mirror_structure import CURVE_PATTERN, SUMMARY_PATTERN
from simtools.science_tests.reports import SUMMARY_FILE
from simtools.visualization import plot_calibration_devices as calibration_plots
from simtools.visualization import plot_entity_reports as plots
from simtools.visualization import plot_illuminator
from simtools.visualization import plot_image_parameters as image_plots

logger = logging.getLogger(__name__)

INDEX = "README.md"
MANIFEST = ".generated.json"
ROOT_VARIABLE = "SIMTOOLS_SCIENCE_TESTS_ROOT"
_COMPARISON_FILE = "science-comparison.json"
_ERROR = re.compile(r"\b\w+Error: (?:(?!\s{2})[^\n])*")
_DETAIL_LENGTH = 300
_SOFTWARE = {"simtools": "simtools"} | {
    name: label for name, (label, _) in SOFTWARE_VERSIONS.items()
}
_TELESCOPE, _SITE, _COMPUTING = "telescope", "site", "computing"
_CALIBRATION = "calibration"
_CALIBRATION_TEST = "calibration_devices"
_CALIBRATION_PRODUCTS = "*/calibration_devices/*/"

# Runner status -> report status; SEVERITY orders report statuses from most to least severe.
STATUS = {
    "fail": "fail",
    "incomplete": "incomplete",
    "advisory": "review",
    "warn": "review",
    "underpowered": "review",
    "pending": "not run",
    "not_run": "not run",
    "no_reference": "no reference",
    "pass": "pass",
    "reference_created": "recorded",
}
LEGEND = (
    ("fail", "Ran; a result is outside a required limit."),
    ("incomplete", "Started, but products are missing or a step failed."),
    ("review", "Ran; outside an advisory limit, or too few events for a verdict."),
    ("not run", "Not executed yet (for example, waits for a scheduled production)."),
    ("pass", "Ran; results within the acceptance limits."),
    ("no reference", "Ran; the reference has no products to compare with."),
    ("recorded", "Ran; products recorded, the test has no comparison."),
)

SEVERITY = tuple(status for status, _ in LEGEND)


@dataclass(frozen=True)
class Topic:
    """One test shown on entity pages: its runner tests, products and figure."""

    key: str
    title: str
    kind: str
    tests: tuple[str, ...]
    description: str
    location: str = ""
    patterns: tuple[str, ...] = ()
    plot: object = None
    chain_independent: bool = False
    page: str = ""


@dataclass(frozen=True)
class Source:
    """Products, runner outputs and suites of one release flavour (or of the baseline)."""

    label: str
    products: Path
    runner: Path
    summary: dict | None = None
    suites: dict = field(default_factory=dict)
    release: str = ""


TOPICS = (
    Topic(
        "optics",
        "Optics",
        _TELESCOPE,
        ("optics", "compare.optics"),
        "D80 and effective area from ray tracing at 20 deg zenith, off-axis towards east "
        "(solid) and north (dashed). D68, photon arrival time at the camera entrance and "
        "incidence angle on the focal surface where recorded.",
        "products:{site}/optics/{entity}/results",
        ("ray_tracing_*.ecsv", "optics_extras_*.ecsv"),
        plots.plot_optics_with_extras,
    ),
    Topic(
        "psf",
        "Cumulative PSF",
        _TELESCOPE,
        ("psf.cumulative",),
        "On-axis cumulative point-spread function compared with the measured curve.",
        "products:{site}/psf_cumulative/{entity}",
        ("*cumulative_psf.ecsv", "*cumulative_PSF.png"),
        plots.plot_cumulative_psf,
    ),
    Topic(
        "throughput",
        "Telescope throughput",
        _TELESCOPE,
        ("telescope_throughput", "compare.telescope_throughput"),
        "On-axis efficiency of mirrors, shadowing, window and photodetectors for the "
        "Cherenkov spectrum of showers. Calculated by simtools from the model parameters, "
        "without a simulation chain; run once per release.",
        "products:{site}/telescope_throughput/{entity}",
        ("telescope_throughput_summary_*.yml", "*_shower.ecsv"),
        plots.plot_throughput,
        chain_independent=True,
    ),
    Topic(
        "mirror_structure",
        "Mirrors and structure",
        _TELESCOPE,
        ("mirror_structure", "compare.mirror_structure"),
        "Mirror reflectivity (mean over 300-550 nm), facets, mirror area and shadowing of the "
        "model; values of model inputs, run once per release. Measured MST reflectivities "
        "are of two facet types whose site is not confirmed.",
        "products:{site}/mirror_structure/{entity}",
        (SUMMARY_PATTERN, CURVE_PATTERN),
        plots.plot_mirror_structure,
        chain_independent=True,
    ),
    Topic(
        "transmission",
        "Telescope transmission",
        _TELESCOPE,
        ("transmission", "compare.transmission"),
        "Telescope transmission against off-axis angle (model parameter "
        "telescope_transmission): sim_telarray formula and obdeect ray tracing.",
        "products:{site}/transmission/{entity}",
        ("telescope_transmission.ecsv",),
        plots.plot_telescope_transmission,
    ),
    Topic(
        "pedestals",
        "Pedestals",
        _TELESCOPE,
        ("pedestals", "compare.pedestals"),
        "Pixel pedestal level and noise from pedestal events with the site's dark NSB. "
        "sim_telarray only: simtools-simulate-pedestals has no obdeect chain yet.",
        "products:{site}/pedestals/{entity}",
        ("pedestal_summary.ecsv",),
        plots.plot_pedestals,
    ),
    Topic(
        "flasher_response",
        "Flasher response",
        _TELESCOPE,
        ("flasher_response.scan", "compare.flasher_response"),
        "Mean charge and pulse timing (mean waveform) of pixel 0 against flasher intensity, "
        "high and low gain.",
        "runner:{site}/flasher_response.scan/{entity}",
        ("flasher_response_summary.ecsv",),
        plots.plot_flasher_response,
    ),
    Topic(
        "flasher_camera",
        "Camera response from the flasher scan",
        _TELESCOPE,
        ("flasher_response.scan", "compare.flasher_response"),
        "All pixels: trigger fraction, charge in low and switched gain, pixel-to-pixel spread, "
        "saturated fraction and resolution against flasher intensity. Charges are of "
        "triggered events only.",
        "runner:{site}/flasher_response.scan/{entity}",
        (science_products.FLASHER_CAMERA_SUMMARY,),
        plots.plot_flasher_camera,
    ),
    Topic(
        "flasher_single_pe",
        "Single photoelectrons",
        _TELESCOPE,
        ("flasher_response.single_pe",),
        "Pixel charges at about 0.1 photoelectrons per pixel, every event read out. "
        "sim_telarray only: obdeect writes triggered events only.",
        "runner:{site}/flasher_response.single_pe/{entity}",
        (science_products.FLASHER_CAMERA_SUMMARY, science_products.FLASHER_SPE_SPECTRUM),
        plots.plot_single_pe,
    ),
    Topic(
        "illuminator",
        "Illuminator",
        _TELESCOPE,
        ("illuminator", "compare.illuminator"),
        "Camera image of a distant illuminator. The obdeect flavour uses obdeect for the light "
        "source, atmosphere and optics, and sim_telarray for the camera.",
        "products:{site}/illuminator/{entity}",
        (illuminator.SUMMARY_FILE, illuminator.PIXEL_FILE),
        plot_illuminator.plot_report,
    ),
    Topic(
        "flasher_dc",
        "DC flasher illumination",
        _TELESCOPE,
        ("flasher_dc.scan",),
        "Pixel rates under continuous flat-field illumination.",
    ),
    Topic(
        "bias_curves",
        "Bias curves",
        _TELESCOPE,
        ("derive.bias_curves", "compare.bias_curves"),
        "Trigger rates from NSB and protons against the discriminator threshold.",
        "runner:{site}/derive.bias_curves/{entity}",
        ("bias_curve.ecsv",),
        plots.plot_bias_curves,
    ),
    Topic(
        "image_parameters",
        "Image parameters",
        _TELESCOPE,
        ("derive.image_parameters", "compare.image_parameters"),
        "Size, width, length and trigger multiplicity of the gamma-ray images of the "
        "production, from true photo-electrons (no night-sky background) after tail-cut "
        "cleaning.",
        "products:{site}/derived/image_parameters/{entity}",
        ("image_parameters.hdf5",),
        image_plots.plot_image_parameters,
    ),
    Topic(
        "nsb",
        "Night-sky background rates",
        _TELESCOPE,
        ("compare.nsb_equivalence",),
        "Pixel NSB rates of the gamma production.",
    ),
    Topic(
        "atmospheres",
        "Atmosphere",
        _SITE,
        ("compare.atmospheres",),
        "Atmospheric profiles and transmission of the site models; independent of the "
        "simulation chain.",
        "runner:{site}/compare.atmospheres",
        ("atmosphere_summary.json", "atmosphere_variants.ecsv"),
        plots.atmosphere_numbers,
        chain_independent=True,
        page="environment",
    ),
    Topic(
        "site_checks",
        "Site checks",
        _SITE,
        ("site.checks",),
        "Height convention, UTM reference points, extinction and dark-sky NSB of the site "
        "model. Recorded values; limits are advisory.",
        "runner:{site}/site.checks",
        ("site_checks.json",),
        plots.plot_site_checks,
        chain_independent=True,
        page="environment",
    ),
    Topic(
        "atmospheric_transmission",
        "Atmospheric transmission",
        _SITE,
        ("transmission", "compare.transmission"),
        "Transmission to the telescope platforms against wavelength, emission altitude and "
        "zenith angle: sim_telarray interpolation (calculated by simtools) and obdeect. "
        "sim_telarray applies the plane-parallel airmass also to CURVED input.",
        "products:{site}/transmission",
        ("*/atmospheric_transmission.ecsv",),
        plots.plot_atmospheric_transmission,
        page="environment",
    ),
    Topic(
        "gamma",
        "Gamma showers",
        _SITE,
        ("derive.trigger_histograms", "compare.trigger_histograms", "compare.equivalence"),
        "Trigger distributions and trigger probabilities of gamma showers for the site's "
        "array layout.",
        page="showers",
    ),
    Topic(
        "flasher_illumination",
        "Flasher illumination",
        _CALIBRATION,
        (_CALIBRATION_TEST,),
        "Camera illumination by the flat-fielding flasher of each telescope, calculated from "
        "the model parameters (flat camera, no pixel response), and the fraction of the light "
        "blocked by the telescope (obdeect optical model). Recorded without a verdict.",
        "products:",
        (
            f"{_CALIBRATION_PRODUCTS}calibration_device.yml",
            f"{_CALIBRATION_PRODUCTS}flasher_illumination.ecsv",
        ),
        calibration_plots.plot_flasher_illumination,
        chain_independent=True,
    ),
    Topic(
        "flasher_pulse",
        "Flasher pulse shape",
        _CALIBRATION,
        (_CALIBRATION_TEST,),
        "Emission time profile of each flasher, as the light-emission programs interpret the "
        "model parameter. Recorded without a verdict.",
        "products:",
        (
            f"{_CALIBRATION_PRODUCTS}calibration_device.yml",
            f"{_CALIBRATION_PRODUCTS}flasher_pulse_shape.ecsv",
        ),
        calibration_plots.plot_flasher_pulse,
        chain_independent=True,
    ),
    Topic(
        "compute_resources",
        "Computing resources",
        _COMPUTING,
        ("compare.compute_resources",),
        "CPU time, memory and output size of the productions.",
    ),
)


def report_status(runner_status):
    """Return the report status of a runner status."""
    return STATUS.get(runner_status, str(runner_status).replace("_", " "))


def worst(statuses):
    """Return the most severe report status; ``None`` for no statuses."""
    return next((status for status in SEVERITY if status in statuses), None)


def default_output_dir(release_dir):
    """Return the report directory of a release: ``<release_dir>/reports``."""
    return Path(release_dir).resolve() / defs.REPORTS_DIRECTORY


def load_sources(release_dir):
    """Return the sources of a release: each flavour, then each flavour of the baseline.

    Parameters
    ----------
    release_dir : str or pathlib.Path
        Release directory with ``release.yml``.

    Returns
    -------
    tuple
        Release definitions of the first flavour, and the sources in display order.
    """
    flavours = defs.release_flavours(release_dir) or [None]
    bundles = [defs.load_release(release_dir, flavour=flavour) for flavour in flavours]
    sources = [_source(bundle) for bundle in bundles]
    baselines = {}
    for bundle in bundles:
        baseline = _baseline_source(bundle, flavours)
        if baseline is not None:
            baselines.setdefault(baseline.products, baseline)
    return bundles[0], sources + list(baselines.values())


def _source(bundle):
    label = bundle.release["release_label"]
    runner = defs.runner_path(bundle, bundle.flavour)
    return Source(
        f"{label} {bundle.flavour or ''}".strip(),
        defs.candidate_path(bundle),
        runner,
        _read_summary(runner),
        bundle.suites,
        label,
    )


def _baseline_source(bundle, flavours):
    """Return the baseline source of one flavour, from its own release and context.

    A baseline with flavour directories gives the directory of the same flavour (none if it
    lacks one); a baseline without flavour directories gives its root.
    """
    label = bundle.release.get("baseline")
    runner = defs.baseline_runner_path(bundle)
    if not label or runner is None:
        return None
    path = runner.parent
    if path != Path(bundle.context[defs.BASELINE_PATH]):
        label = f"{label} {bundle.flavour}"
    elif any(flavour and (path / flavour).is_dir() for flavour in flavours):
        return None
    return Source(label, path, runner, _read_summary(runner))


def _read_summary(runner):
    path = runner / f"{SUMMARY_FILE}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None


def entities(bundle):
    """Return the entities of a release as (kind, name, site key) in page order."""
    telescopes, sites = [], []
    for site, suite in bundle.suites.items():
        telescopes.extend((_TELESCOPE, name, site) for name in suite.get("camera_telescopes", []))
        sites.append((_SITE, f"OBS-{suite.get('site_label', site.title())}", site))
    calibration = [
        (_CALIBRATION, _CALIBRATION, None)
        for suite in bundle.suites.values()
        if _CALIBRATION_TEST in suite.get("required_tests", [])
    ]
    return [*telescopes, *sites, *calibration[:1], (_COMPUTING, "computing", None)]


def _topics(kind):
    return [topic for topic in TOPICS if topic.kind == kind]


def _applies(topic, source, site, name, kind):
    """Return the runner tests of a topic that a source runs for this entity."""
    suite = source.suites.get(site, {})
    return [
        test
        for test in topic.tests
        if test in suite.get("required_tests", [])
        and (kind != _TELESCOPE or name in selected_telescopes(suite, test))
    ]


def _products(topic, source, site, name):
    """Return the products of a topic for one source and entity."""
    if not topic.location:
        return ()
    where, relative = topic.location.split(":", 1)
    root = source.products if where == "products" else source.runner
    directory = relative.format(site=site, entity=name).rstrip("/")
    paths = []
    for pattern in topic.patterns:
        # The wildcard of a directory is expanded by the glob, not by a path join.
        paths.extend(sorted(root.glob(f"{directory}/{pattern}" if directory else pattern)))
    return tuple(path for path in paths if path.is_file() and not path.name.endswith(".meta.yml"))


def _section_data(topic, sources, site, name, kind):
    """Select the checks and plot inputs together so they cover the same flavours."""
    checks, inputs = [], {}
    for source in sources:
        label = source.release if topic.chain_independent and source.release else source.label
        rows = [
            _check(source, label, test, each, name, kind)
            for each in ((site,) if site else source.suites)
            for test in _applies(topic, source, each, name, kind)
        ]
        if rows or not source.suites:
            inputs[label] = _products(topic, source, site, name)
        checks.extend(rows)
    return checks, inputs


def _check(source, label, test, site, name, kind):
    record = _row(source.summary, site, test)
    status = report_status(record.get("status", "not_run"))
    detail = _detail(record.get("error") or record.get("reason") or "")
    if kind == _TELESCOPE and status in ("fail", "review", "pass"):
        metrics = _entity_detail(source, site, test, name)
        detail = " ".join(filter(None, (detail, metrics)))
    return {
        "source": label,
        "test": f"{test} ({site})" if kind in (_COMPUTING, _CALIBRATION) else test,
        "comparison": _comparison(record),
        "status": status,
        "detail": detail,
    }


def _detail(text):
    """Shorten a runner message to its final error and hide the science-test root."""
    errors = _ERROR.findall(text)
    if errors:
        text = errors[-1]
    root = os.environ.get(ROOT_VARIABLE)
    if root:
        text = text.replace(root.rstrip("/"), f"${ROOT_VARIABLE}")
    return text if len(text) <= _DETAIL_LENGTH else text[: _DETAIL_LENGTH - 3] + "..."


def _row(summary, site, test):
    for record in (summary or {}).get("results", []):
        if record.get("site") == site and record.get("test") == test:
            return record
    return {}


def _comparison(record):
    mode = record.get("comparison", {}).get("mode")
    if not mode:
        return ""
    baseline = record.get("baseline")
    return f"{mode} vs {baseline}" if baseline else mode


def _entity_detail(source, site, test, name):
    """Describe telescope metrics without overriding the runner's acceptance verdict."""
    path = source.runner / site / test / _COMPARISON_FILE
    try:
        comparison = json.loads(path.read_text(encoding="utf-8"))["comparisons"][name]
    except OSError, ValueError, KeyError, TypeError:
        return ""
    changes = comparison.get("changes")
    if isinstance(changes, dict) and changes:
        flagged = [key for key, change in changes.items() if change.get("advisory")]
        if not flagged:
            return f"Within advisory tolerances ({len(changes)})."
        return f"{len(flagged)} of {len(changes)} values beyond tolerance: " + "; ".join(flagged)
    return ", ".join(
        f"{key} = {value:.3g}"
        for key, value in comparison.items()
        if isinstance(value, (int, float))
    )


def _section(topic, sources, entity, directory):
    """Return the Markdown of one test section and its status."""
    kind, name, site = entity
    checks, inputs = _section_data(topic, sources, site, name, kind)
    if not checks:
        return None, None
    status = worst([check["status"] for check in checks])
    lines = [
        f"## {topic.title}",
        f"**Status: {status}**",
        topic.description,
    ]
    lines.extend(_figure(topic, inputs, directory))
    lines.append(_table(["Source", "Check", "Comparison", "Status", "Detail"], _check_rows(checks)))
    return "\n\n".join(lines), status


def _figure(topic, inputs, directory):
    """Plot a topic; embed per-source images when the products hold no plot data."""
    if topic.plot is None:
        return []
    figure, numbers = topic.plot(inputs, directory / f"{topic.key}.png")
    lines = []
    if figure is not None:
        lines.append(f"![{topic.title}]({figure.name})")
    else:
        lines.extend(_images(topic, inputs, directory))
    if numbers:
        columns = list(dict.fromkeys(key for row in numbers for key in row))
        rows = [[_cell(row.get(column)) for column in columns] for row in numbers]
        lines.append(_table(columns, rows))
    missing = [label for label, paths in inputs.items() if not paths]
    if missing:
        lines.append("No products: " + ", ".join(missing) + ".")
    return lines


def _images(topic, inputs, directory):
    """Copy the product images of each source, as the products hold no plot data."""
    lines = []
    for index, (label, paths) in enumerate(inputs.items()):
        for path in (path for path in paths if path.suffix == ".png"):
            target = directory / f"{topic.key}-{index}.png"
            shutil.copyfile(path, target)
            lines.append(f"{label}:\n\n![{topic.title}, {label}]({target.name})")
    return lines


def _check_rows(checks):
    return [
        [
            check["source"],
            f"`{check['test']}`",
            check["comparison"],
            check["status"],
            _cell(check["detail"]),
        ]
        for check in checks
    ]


def _cell(value):
    if value is None:
        return "-"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(columns, rows):
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _write_entity(entity, sources, output, header):
    """Write the pages of one entity; return its status and the status of each topic.

    Topics with a ``page`` go to ``<entity>/<page>/README.md``, the others to the entity page,
    which lists the status of all topics.
    """
    kind, name, site = entity
    directory = output / name
    pages, statuses, rows = {}, {}, []
    for topic in _topics(kind):
        page_directory = directory / topic.page
        page_directory.mkdir(parents=True, exist_ok=True)
        text, status = _section(topic, sources, entity, page_directory)
        if text:
            pages.setdefault(topic.page, []).append(text)
            statuses[topic.key] = status
            rows.append([_topic_link(topic), status])
        elif topic.page and topic.page not in pages and not any(page_directory.iterdir()):
            page_directory.rmdir()
    status = worst(list(statuses.values())) or "no tests"
    suites = next((source.suites for source in sources if source.suites), {})
    label = suites.get(site, {}).get("site_label", site)
    where = f"{header} &middot; site {label}" if site else header
    software = software_table(sources)
    lines = [
        f"[All reports](../{INDEX}) &middot; {where}",
        f"# {name}",
        software,
        f"**Status: {status}** (most severe test status)",
        _table(["Test", "Status"], rows),
        *pages.pop("", []),
    ]
    (directory / INDEX).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    for page, sections in pages.items():
        lines = [
            f"[{name}](../{INDEX}) &middot; [All reports](../../{INDEX}) &middot; {where}",
            f"# {name}: {page}",
            software,
            *sections,
        ]
        (directory / page / INDEX).write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return status, statuses


def _topic_link(topic):
    """Return a Markdown link to a topic section, on the entity page or its subpage."""
    target = f"{topic.page}/{INDEX}" if topic.page else ""
    return f"[{topic.title}]({target}#{_anchor(topic.title)})"


def software_table(sources):
    """Return the table of the software versions each source ran with.

    The versions are those the runner recorded in the release summary from the dependency
    manifest of the image: simtools and each package of
    ``simtools.runtime.provenance.SOFTWARE_VERSIONS``.
    """
    rows = []
    for source in sources:
        software = (source.summary or {}).get("software") or {}
        rows.append(
            [source.label]
            + [_cell(software.get(key)) for key in _SOFTWARE]
            + [f"`{software[IMAGE_KEY]}`" if software.get(IMAGE_KEY) else "-"]
        )
    return _table(["Source", *_SOFTWARE.values(), "Image"], rows)


def _anchor(title):
    return title.lower().replace(" ", "-")


def _display_path(path):
    """Show a product path relative to the science-test root, without machine paths."""
    root = os.environ.get(ROOT_VARIABLE)
    if root and Path(path).is_relative_to(root):
        return f"${ROOT_VARIABLE}/{Path(path).relative_to(root).as_posix()}"
    return Path(path).name


def _index(bundle, sources, results, header):
    """Return the overview page: one table per entity kind, sources and legend."""
    label = bundle.release["release_label"]
    lines = [f"# Science tests &middot; {label}", header, software_table(sources)]
    for kind, title in (
        (_TELESCOPE, "Array elements"),
        (_SITE, "Sites"),
        (_CALIBRATION, "Calibration devices"),
        (_COMPUTING, "Other"),
    ):
        topics = _topics(kind)
        rows = [
            [f"[{name}]({name}/{INDEX})", f"**{status}**"]
            + [statuses.get(topic.key, "-") for topic in topics]
            for (each_kind, name, _), (status, statuses) in results.items()
            if each_kind == kind
        ]
        if rows:
            columns = ["Entity", "Status", *[t.title for t in topics]]
            lines.extend([f"## {title}", _table(columns, rows)])
    lines.append("## Sources")
    lines.append(
        _table(
            ["Source", "Products", "Runner outputs"],
            [
                [s.label, f"`{_display_path(s.products)}`", f"`{_display_path(s.runner)}`"]
                for s in sources
            ],
        )
    )
    lines.append("## Statuses")
    lines.append(_table(["Status", "Meaning"], [list(item) for item in LEGEND]))
    lines.append(
        "A test's status is the first status of its checks in the order of this table; an "
        "entity's status is the first status of its tests. A test with one passing and one "
        "missing reference is a pass. Dashes mark tests that do not apply."
    )
    lines.append("## Tests")
    lines.append(
        _table(
            ["Test", "Entity", "Runner tests", "What is shown"],
            [
                [t.title, t.kind, ", ".join(f"`{x}`" for x in t.tests), t.description]
                for t in TOPICS
            ],
        )
    )
    return "\n\n".join(lines) + "\n"


def _report_path(output, relative):
    """Reject paths that escape the report directory or follow symlinks."""
    path = output / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError(f"Unsafe report path: {relative}")
    return path


def _publish(output, staging):
    """Replace only generated files, after validating all paths and checking for collisions."""
    manifest = _report_path(output, MANIFEST)
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
    if not isinstance(previous, list) or not all(isinstance(item, str) for item in previous):
        raise ValueError(f"Expected a list of report paths in {manifest}")
    old = {_report_path(output, entry) for entry in previous}
    files = sorted(path.relative_to(staging) for path in staging.rglob("*") if path.is_file())
    for relative in files:
        target = _report_path(output, relative)
        if target.exists() and target not in old:
            raise FileExistsError(f"Unmanaged file at report destination: {target}")
    _remove_stale(output, old - {output / relative for relative in files})
    for relative in files:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        (staging / relative).replace(target)
    manifest.write_text(
        json.dumps([str(path) for path in files], indent=1) + "\n", encoding="utf-8"
    )


def _remove_stale(output, stale):
    """Remove obsolete pages and their empty directories."""
    for path in stale:
        if path.is_file():
            path.unlink()
    for parent in sorted({path.parent for path in stale}, reverse=True):
        if parent != output and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()


def generate_reports(release_dir, output_dir=None):
    """Write the entity reports of a release.

    Parameters
    ----------
    release_dir : str or pathlib.Path
        Release directory with ``release.yml``.
    output_dir : str or pathlib.Path or None
        Report directory; ``<release_dir>/reports`` by default.

    Returns
    -------
    pathlib.Path
        Overview page.
    """
    bundle, sources = load_sources(release_dir)
    output = Path(output_dir or default_output_dir(release_dir)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    header = (
        f"Model {bundle.release.get('model_version', 'unspecified')} &middot; sources: "
        + ", ".join(source.label for source in sources)
    )
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        results = {}
        for entity in entities(bundle):
            logger.info("Writing report of %s", entity[1])
            _report_path(staging, entity[1])
            results[entity] = _write_entity(entity, sources, staging, header)
        (staging / INDEX).write_text(_index(bundle, sources, results, header), encoding="utf-8")
        _publish(output, staging)
    return output / INDEX
