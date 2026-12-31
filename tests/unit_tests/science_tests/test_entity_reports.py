"""Tests for the entity reports: status mapping, runner details, pages and manifest cleanup."""

import json
import types
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import definitions as defs
from simtools.science_tests import entity_reports as reports
from simtools.science_tests.entity_reports import Source, Topic

SUITES = {
    "north": {
        "site_label": "North",
        "required_tests": ["optics", "compare.optics"],
        "camera_telescopes": ["LSTN-01"],
    }
}


def _write_optics(path, offsets, scale=1.0):
    """Write a ray-tracing table with the on-axis point and points along x and y."""
    points = [(0.0, 0.0)] + [(offset, 0.0) for offset in offsets]
    points += [(0.0, offset) for offset in offsets]
    off_x = np.array([point[0] for point in points])
    off_y = np.array([point[1] for point in points])
    angle = np.hypot(off_x, off_y)
    table = Table(
        {
            "off_x": off_x,
            "off_y": off_y,
            "off axis angle": angle,
            "psf_cm": scale * (10.0 + 2.0 * angle),
            "eff_area": 100.0 - 10.0 * angle,
            "eff_flen": 1000.0 + angle,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(path, format="ascii.ecsv", overwrite=True)
    return path


def _write_comparison(runner, site, test, payload):
    path = runner / site / test / "science-comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("runner_status", "expected"),
    [
        ("fail", "fail"),
        ("incomplete", "incomplete"),
        ("advisory", "review"),
        ("warn", "review"),
        ("underpowered", "review"),
        ("pending", "not run"),
        ("not_run", "not run"),
        ("no_reference", "no reference"),
        ("pass", "pass"),
        ("reference_created", "recorded"),
    ],
)
def test_report_status_maps_runner_statuses(runner_status, expected):
    assert reports.report_status(runner_status) == expected


def test_report_status_passes_unknown_status_through():
    assert reports.report_status("odd_state") == "odd state"


def test_worst_returns_most_severe_status():
    assert reports.worst(["pass", "review", "not run"]) == "review"
    assert reports.worst(["recorded", "no reference", "pass"]) == "pass"
    assert reports.worst(["fail", "incomplete"]) == "fail"


def test_worst_without_known_statuses_is_none():
    assert reports.worst([]) is None
    assert reports.worst(["unknown"]) is None


def test_default_output_dir_is_reports_below_release(tmp_test_directory):
    release = Path(tmp_test_directory) / "release"
    assert reports.default_output_dir(release) == release.resolve() / defs.REPORTS_DIRECTORY


def test_detail_keeps_last_error_of_traceback():
    text = (
        "Traceback (most recent call last):\n  File x.py\n"
        "ValueError: first problem  RuntimeError: second problem"
    )
    assert reports._detail(text) == "RuntimeError: second problem"


def test_detail_without_error_keeps_text():
    assert reports._detail("plain message") == "plain message"
    assert reports._detail("") == ""


def test_detail_hides_science_test_root(monkeypatch):
    monkeypatch.setenv(reports.ROOT_VARIABLE, "/data/science/")
    text = "FileNotFoundError: /data/science/release/release.yml"
    assert reports._detail(text) == (
        f"FileNotFoundError: ${reports.ROOT_VARIABLE}/release/release.yml"
    )


def test_detail_truncates_long_text(monkeypatch):
    monkeypatch.delenv(reports.ROOT_VARIABLE, raising=False)
    result = reports._detail("x" * 350)
    assert len(result) == 300
    assert result.endswith("...")
    assert result.startswith("xxx")


def test_comparison_describes_mode_and_baseline():
    assert reports._comparison({}) == ""
    assert reports._comparison({"comparison": {"mode": "equivalence"}}) == "equivalence"
    record = {"comparison": {"mode": "equivalence"}, "baseline": "v0.40.0"}
    assert reports._comparison(record) == "equivalence vs v0.40.0"


def test_row_finds_record_of_site_and_test():
    summary = {"results": [{"site": "north", "test": "optics", "status": "pass"}]}
    assert reports._row(summary, "north", "optics") == summary["results"][0]
    assert reports._row(summary, "south", "optics") == {}
    assert reports._row(None, "north", "optics") == {}


@pytest.fixture
def comparison_source(tmp_test_directory):
    """Return a source whose runner directory holds the comparison file of LSTN-01."""

    def make(payload=None):
        runner = Path(tmp_test_directory) / "runner"
        if payload is not None:
            _write_comparison(runner, "north", "compare.optics", payload)
        return Source("release", Path(tmp_test_directory) / "products", runner)

    return make


def test_entity_result_narrows_review_to_flagged_values(comparison_source):
    payload = {
        "comparisons": {
            "LSTN-01": {
                "changes": {
                    "d80": {"advisory": True},
                    "area": {"advisory": False},
                    "psf": {"advisory": False},
                }
            }
        }
    }
    source = comparison_source(payload)
    result = reports._entity_result(source, "north", "compare.optics", "LSTN-01", "review", "")
    assert result == ("review", "1 of 3 values beyond tolerance: d80")


def test_entity_result_passes_when_no_value_is_flagged(comparison_source):
    payload = {
        "comparisons": {
            "LSTN-01": {"changes": {"d80": {"advisory": False}, "area": {"advisory": False}}}
        }
    }
    source = comparison_source(payload)
    result = reports._entity_result(source, "north", "compare.optics", "LSTN-01", "review", "old")
    assert result == ("pass", "2 values within tolerance.")


def test_entity_result_uses_numeric_fields_as_detail(comparison_source):
    payload = {"comparisons": {"LSTN-01": {"ratio": 1.2345, "n": 3, "label": "x"}}}
    source = comparison_source(payload)
    result = reports._entity_result(source, "north", "compare.optics", "LSTN-01", "fail", "")
    assert result == ("fail", "ratio = 1.23, n = 3")


@pytest.mark.parametrize("payload", [None, {"comparisons": {"LSTN-02": {"ratio": 1.0}}}])
def test_entity_result_keeps_status_without_entity_comparison(comparison_source, payload):
    source = comparison_source(payload)
    result = reports._entity_result(
        source, "north", "compare.optics", "LSTN-01", "review", "unchanged"
    )
    assert result == ("review", "unchanged")


def test_products_lists_files_of_products_and_runner(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    source = Source("release", tmp / "products", tmp / "runner")
    custom = Topic(
        "custom",
        "Custom",
        "telescope",
        ("custom",),
        "Custom test.",
        "products:{site}/derive/{entity}",
        ("*",),
    )
    directory = tmp / "products" / "north" / "derive" / "LSTN-01"
    directory.mkdir(parents=True)
    for name in ("b.ecsv", "a.png", "a.meta.yml"):
        (directory / name).write_text("x", encoding="utf-8")
    (directory / "subdir").mkdir()
    products = reports._products(custom, source, "north", "LSTN-01")
    assert [path.name for path in products] == ["a.png", "b.ecsv"]

    runner_topic = next(topic for topic in reports.TOPICS if topic.key == "flasher_response")
    runner_dir = tmp / "runner" / "north" / "flasher_response.scan" / "LSTN-01"
    runner_dir.mkdir(parents=True)
    (runner_dir / "flasher_response_summary.ecsv").write_text("x", encoding="utf-8")
    products = reports._products(runner_topic, source, "north", "LSTN-01")
    assert [path.name for path in products] == ["flasher_response_summary.ecsv"]


def test_products_of_topic_without_location_is_empty(tmp_test_directory):
    source = Source("release", Path(tmp_test_directory), Path(tmp_test_directory))
    topic = next(topic for topic in reports.TOPICS if topic.key == "flasher_dc")
    assert reports._products(topic, source, "north", "LSTN-01") == ()


def test_entities_lists_telescopes_sites_then_computing():
    bundle = types.SimpleNamespace(
        suites={
            "north": {"site_label": "North", "camera_telescopes": ["LSTN-01", "LSTN-02"]},
            "south": {"camera_telescopes": ["LSTS-01"]},
        }
    )
    assert reports.entities(bundle) == [
        ("telescope", "LSTN-01", "north"),
        ("telescope", "LSTN-02", "north"),
        ("telescope", "LSTS-01", "south"),
        ("site", "OBS-North", "north"),
        ("site", "OBS-South", "south"),
        ("computing", "computing", None),
    ]


def test_clean_removes_only_files_listed_in_manifest(tmp_test_directory):
    output = Path(tmp_test_directory) / "reports"
    listed = ["LSTN-01/README.md", "LSTN-01/optics.png", "LSTN-02/README.md"]
    for relative in [*listed, "LSTN-01/user-notes.txt", "notes.txt"]:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    (output / reports.MANIFEST).write_text(json.dumps(listed), encoding="utf-8")

    reports._clean(output)

    assert not (output / "LSTN-01" / "README.md").exists()
    assert not (output / "LSTN-01" / "optics.png").exists()
    assert not (output / "LSTN-02").exists()
    assert (output / "LSTN-01" / "user-notes.txt").is_file()
    assert (output / "notes.txt").is_file()


def test_clean_without_manifest_keeps_files(tmp_test_directory):
    output = Path(tmp_test_directory) / "reports"
    output.mkdir()
    (output / "README.md").write_text("x", encoding="utf-8")
    reports._clean(output)
    assert (output / "README.md").is_file()


def test_read_summary_returns_dict_or_none(tmp_test_directory):
    runner = Path(tmp_test_directory) / "runner"
    assert reports._read_summary(runner) is None
    runner.mkdir()
    path = runner / f"{reports.SUMMARY_FILE}.json"
    path.write_text("{not json", encoding="utf-8")
    assert reports._read_summary(runner) is None
    path.write_text(json.dumps({"results": []}), encoding="utf-8")
    assert reports._read_summary(runner) == {"results": []}


def test_baseline_sources_per_flavour_or_root(tmp_test_directory):
    base = Path(tmp_test_directory) / "baseline"
    (base / "alpha").mkdir(parents=True)
    per_flavour = reports._baseline_sources("v0", base, ["alpha", "beta"])
    assert [source.label for source in per_flavour] == ["v0 alpha"]
    assert per_flavour[0].products == base / "alpha"
    assert per_flavour[0].runner == base / "alpha" / defs.RUNNER_DIRECTORY

    root = Path(tmp_test_directory) / "root-baseline"
    (root / defs.RUNNER_DIRECTORY).mkdir(parents=True)
    (root / defs.RUNNER_DIRECTORY / f"{reports.SUMMARY_FILE}.json").write_text(
        json.dumps({"results": []}), encoding="utf-8"
    )
    single = reports._baseline_sources("v0", root, ["alpha"])
    assert [source.label for source in single] == ["v0"]
    assert single[0].summary == {"results": []}


def test_section_plots_sources_with_checks_and_images(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    summary = {
        "results": [
            {
                "site": "north",
                "test": "compare.atmospheres",
                "status": "pass",
                "comparison": {"mode": "equivalence"},
                "error": "ValueError: a|b",
            }
        ]
    }
    suites = {"north": {"site_label": "North", "required_tests": ["compare.atmospheres"]}}
    runner = tmp / "runner"
    (runner / "north" / "compare.atmospheres").mkdir(parents=True)
    (runner / "north" / "compare.atmospheres" / "atmosphere_summary.json").write_text(
        json.dumps(
            {
                "atmospheres": [
                    {
                        "label": "north-20",
                        "profile_version": "1.0.0",
                        "transmission_version": "2.0.0",
                        "observation_level_km": 2.15,
                        "transmission_difference": {"max_absolute_difference": 0.01},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (runner / "north" / "compare.atmospheres" / "transmission.png").write_bytes(b"png")
    release = Source("release", tmp / "none", runner, summary, suites)
    baseline = Source("baseline", tmp / "none", runner, summary, suites)
    # A flavour that does not run the test is neither plotted nor listed as missing.
    other = Source("other", tmp / "none", runner, None, {"north": {"required_tests": []}})
    topic = Topic(
        "atm",
        "Atmosphere",
        "site",
        ("compare.atmospheres",),
        "Atmosphere test.",
        "runner:{site}/compare.atmospheres",
        ("*.json", "*.png"),
        reports.plots.atmosphere_numbers,
    )
    directory = tmp / "out"
    directory.mkdir()
    text, status = reports._section(
        topic, [release, baseline, other], ("site", "OBS-North", "north"), directory
    )

    assert status == "pass"
    assert "## Atmosphere" in text
    assert "**Status: pass**" in text
    assert "release:\n\n![Atmosphere, release](atm-0.png)" in text
    assert (directory / "atm-0.png").read_bytes() == b"png"
    assert "other" not in text
    assert "north-20" in text
    assert "| release | `compare.atmospheres` | equivalence | pass | ValueError: a\\|b |" in text


def test_section_reports_missing_products_and_no_checks(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    summary = {"results": [{"site": "north", "test": "compare.atmospheres", "status": "pass"}]}
    suites = {"north": {"required_tests": ["compare.atmospheres"]}}
    present = Source("release", tmp / "none", tmp / "runner", summary, suites)
    absent = Source("baseline", tmp / "none", tmp / "runner", None, suites)
    topic = Topic(
        "atm",
        "Atmosphere",
        "site",
        ("compare.atmospheres",),
        "Atmosphere test.",
        "runner:{site}/compare.atmospheres",
        ("*.json",),
        reports.plots.atmosphere_numbers,
    )
    text, status = reports._section(topic, [present, absent], ("site", "OBS-North", "north"), tmp)
    # The baseline has no summary, so its check is "not run" and drives the section status.
    assert status == "not run"
    assert "No products: release, baseline." in text

    unused = Topic("none", "None", "site", ("nope",), "No test.")
    assert reports._section(unused, [present], ("site", "OBS-North", "north"), tmp) == (
        None,
        None,
    )


def test_write_entity_without_sources(tmp_test_directory):
    status, statuses = reports._write_entity(
        ("telescope", "LSTN-01", "north"), [], Path(tmp_test_directory), "header"
    )
    assert (status, statuses) == ("no tests", {})
    page = (Path(tmp_test_directory) / "LSTN-01" / "README.md").read_text(encoding="utf-8")
    assert "site north" in page


def test_load_sources_lists_flavours_then_baseline(campaign):
    path = campaign["release_dir"] / defs.RELEASE_FILE
    release = defs.load_yaml(path)
    release["flavours"] = {"sim_telarray": {}, "obdeect": {}}
    path.write_text(json.dumps(release), encoding="utf-8")
    bundle, sources = reports.load_sources(campaign["release_dir"])
    assert bundle.flavour == "sim_telarray"
    assert [source.label for source in sources] == ["v2 sim_telarray", "v2 obdeect", "v1"]
    candidate = Path(bundle.context[defs.CANDIDATE_PATH])
    assert sources[1].products == candidate / "obdeect"
    assert sources[1].runner == candidate / "obdeect" / defs.RUNNER_DIRECTORY
    assert sources[2].runner == Path(bundle.context[defs.BASELINE_PATH]) / defs.RUNNER_DIRECTORY
    assert sources[2].summary is None


def test_load_sources_uses_baseline_flavour_directories(campaign):
    path = campaign["release_dir"] / defs.RELEASE_FILE
    release = defs.load_yaml(path)
    release["flavours"] = {"sim_telarray": {}}
    path.write_text(json.dumps(release), encoding="utf-8")
    bundle = defs.load_release(campaign["release_dir"], flavour="sim_telarray")
    baseline = Path(bundle.context[defs.BASELINE_PATH])
    (baseline / "sim_telarray").mkdir(parents=True)
    _, sources = reports.load_sources(campaign["release_dir"])
    assert sources[-1].label == "v1 sim_telarray"
    assert sources[-1].products == baseline / "sim_telarray"


def _release_summary(baseline_status):
    return {
        "results": [
            {
                "site": "north",
                "test": "optics",
                "status": "pass",
                "comparison": {"mode": "equivalence"},
            },
            {
                "site": "north",
                "test": "compare.optics",
                "status": "pass",
                "comparison": {"mode": "equivalence"},
                "baseline": "v0",
            },
        ]
    }, {
        "results": [
            {"site": "north", "test": "optics", "status": "pass"},
            {
                "site": "north",
                "test": "compare.optics",
                "status": baseline_status,
                "comparison": {"mode": "equivalence"},
                "baseline": "v0",
            },
        ]
    }


def test_generate_reports_writes_pages_index_and_manifest(tmp_test_directory, monkeypatch):
    tmp = Path(tmp_test_directory)
    release_dir = tmp / "release"
    bundle = types.SimpleNamespace(
        release={"release_label": "v1", "model_version": "6.0.0"}, suites=SUITES
    )
    release_summary, baseline_summary = _release_summary("advisory")
    _write_optics(
        tmp / "products-v1" / "north" / "optics" / "LSTN-01" / "results" / "ray_tracing_v1.ecsv",
        [1.0, 2.0],
    )
    _write_optics(
        tmp / "products-v0" / "north" / "optics" / "LSTN-01" / "results" / "ray_tracing_v0.ecsv",
        [1.0, 2.0],
    )
    _write_comparison(
        tmp / "runner-v0",
        "north",
        "compare.optics",
        {
            "comparisons": {
                "LSTN-01": {"changes": {"d80": {"advisory": True}, "eff": {"advisory": False}}}
            }
        },
    )
    sources = [
        Source("v1", tmp / "products-v1", tmp / "runner-v1", release_summary, SUITES),
        Source("v0", tmp / "products-v0", tmp / "runner-v0", baseline_summary, SUITES),
    ]
    monkeypatch.setattr(reports, "load_sources", lambda release_dir: (bundle, sources))

    index = reports.generate_reports(release_dir)

    output = release_dir / defs.REPORTS_DIRECTORY
    assert index == output.resolve() / "README.md"
    page = (output / "LSTN-01" / "README.md").read_text(encoding="utf-8")
    assert "# LSTN-01" in page
    assert "## Optics" in page
    assert "**Status: review**" in page
    assert "![Optics](optics.png)" in page
    assert (output / "LSTN-01" / "optics.png").is_file()
    assert (
        "| v0 | `compare.optics` | equivalence vs v0 | review | 1 of 2 values beyond tolerance: d80 |"
        in page
    )
    assert "| v1 | `compare.optics` | equivalence vs v0 | pass |" in page

    overview = (output / "README.md").read_text(encoding="utf-8")
    assert "[LSTN-01](LSTN-01/README.md)" in overview
    assert "[OBS-North](OBS-North/README.md)" in overview
    assert "## Statuses" in overview
    assert "## Array elements" in overview

    manifest = json.loads((output / reports.MANIFEST).read_text(encoding="utf-8"))
    assert {"README.md", "LSTN-01/README.md", "LSTN-01/optics.png"} <= set(manifest)
    assert reports.MANIFEST not in manifest


def test_generate_reports_again_removes_listed_stale_files_only(tmp_test_directory, monkeypatch):
    tmp = Path(tmp_test_directory)
    release_dir = tmp / "release"
    output = release_dir / defs.REPORTS_DIRECTORY
    bundle = types.SimpleNamespace(
        release={"release_label": "v1", "model_version": "6.0.0"}, suites=SUITES
    )
    source = Source("v1", tmp / "none", tmp / "runner", None, SUITES)
    monkeypatch.setattr(reports, "load_sources", lambda release_dir: (bundle, [source]))
    reports.generate_reports(release_dir)

    stale = output / "LSTN-01" / "stale.png"
    stale.write_bytes(b"old")
    user_file = output / "LSTN-01" / "user-notes.txt"
    user_file.write_text("keep", encoding="utf-8")
    manifest_path = output / reports.MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.append("LSTN-01/stale.png")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    reports.generate_reports(release_dir)

    assert not stale.exists()
    assert user_file.read_text(encoding="utf-8") == "keep"
    assert (output / "LSTN-01" / "README.md").is_file()


def test_chain_independent_topic_shows_release_label_of_flavour_that_runs_it(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    test = "telescope_throughput"
    summary = {"results": [{"site": "north", "test": test, "status": "pass"}]}
    runs = {"north": {"required_tests": [test], "camera_telescopes": ["LSTN-01"]}}
    skips = {"north": {"required_tests": [], "camera_telescopes": ["LSTN-01"]}}
    products = tmp / "products" / "north" / "throughput" / "LSTN-01"
    products.mkdir(parents=True)
    (products / "summary.yml").write_text("tel_eff: {value: 0.25}\n", encoding="utf-8")
    first = Source("v2 chain_a", tmp / "products", tmp / "runner", summary, runs, "v2")
    second = Source("v2 chain_b", tmp / "none", tmp / "runner", None, skips, "v2")
    baseline = Source("v1", tmp / "none", tmp / "runner")
    topic = Topic(
        "throughput",
        "Throughput",
        "telescope",
        (test,),
        "Throughput test.",
        "products:{site}/throughput/{entity}",
        ("*.yml",),
        reports.plots.plot_throughput,
        chain_independent=True,
    )
    text, status = reports._section(
        topic, [first, second, baseline], ("telescope", "LSTN-01", "north"), tmp
    )
    assert status == "pass"
    assert "| v2 | 0.25 |" in text
    assert "chain_a" not in text
    assert "No products: v1." in text


def test_software_table_lists_recorded_versions():
    software = {
        "container_image": "image.sif",
        "simtools": "0.41.0",
        "corsika": "v78050",
        "sim_telarray": "v2025",
        "obdeect": None,
    }
    table = reports.software_table(
        [
            Source("v2", Path("p"), Path("r"), {"software": software}),
            Source("v1", Path("p"), Path("r")),
        ]
    )
    assert "| Source | simtools | CORSIKA | sim_telarray | obdeect | Image |" in table
    assert "| v2 | 0.41.0 | v78050 | v2025 | - | `image.sif` |" in table
    assert "| v1 | - | - | - | - | - |" in table


def test_write_entity_puts_paged_topics_on_subpages(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    tests = ["compare.atmospheres", "derive.trigger_histograms"]
    summary = {"results": [{"site": "north", "test": test, "status": "pass"} for test in tests]}
    suites = {"north": {"site_label": "North", "required_tests": tests}}
    source = Source("v2", tmp / "none", tmp / "runner", summary, suites, "v2")

    status, statuses = reports._write_entity(
        ("site", "OBS-North", "north"), [source], tmp / "out", "header"
    )

    assert status == "pass"
    assert set(statuses) == {"atmospheres", "gamma"}
    entity = tmp / "out" / "OBS-North"
    page = (entity / "README.md").read_text(encoding="utf-8")
    assert "[Atmosphere](environment/README.md#atmosphere) | pass" in page
    assert "[Gamma showers](showers/README.md#gamma-showers) | pass" in page
    assert "## Atmosphere" not in page
    environment = (entity / "environment" / "README.md").read_text(encoding="utf-8")
    assert environment.startswith(
        "[OBS-North](../README.md) &middot; [All reports](../../README.md)"
    )
    assert "# OBS-North: environment" in environment
    assert "## Atmosphere" in environment
    assert "## Gamma showers" in (entity / "showers" / "README.md").read_text(encoding="utf-8")
