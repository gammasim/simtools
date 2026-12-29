"""Offline publication checks using an isolated, synthetic two-site campaign."""

import json
import re
from pathlib import Path

import pytest
import yaml
from astropy.table import Table

from simtools.science_tests import definitions as defs
from simtools.science_tests import reports, review


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture
def pilot(bundle):
    """Provide one current bias table and no reference release."""
    root = bundle.release_dir
    test = "derive.bias_curves"
    template = bundle.template_dir
    _write(template / "run_time.yml", {})
    _write(template / "catalogue.yml", {"tests": {test: bundle.catalogue["derive"]}})
    for site in bundle.suites:
        _write(
            template / "sites" / f"{site}.yml",
            {
                "site": site,
                "site_label": site.title(),
                "required_tests": [test],
                "camera_telescopes": ["MSTN-01"],
                "array_layout_name": f"CTAO-{site}",
            },
        )
    selection = {
        "sites": ["North"],
        "telescopes": ["MSTN-01"],
        "computing_resources": True,
        "calibration_devices": ["ILLN-01"],
        "layouts": [{"name": "CTAO-north", "site": "North"}],
    }
    _write(root / "review.yml", selection)
    current = defs.load_release(root)
    report = Path("reports", "north", test)
    directory = root / report / "MSTN-01"
    directory.mkdir(parents=True)
    Table(
        {"threshold": [20, 30], "NSB rate (Hz)": [700, 100], "Proton rate (Hz)": [200, 150]}
    ).write(directory / "bias_curve.ecsv", format="ascii.ecsv")
    result = {
        "test": test,
        "id": test + ".north",
        "site": "north",
        "status": "pass",
        "report": report.as_posix(),
        "run_id": "run-1",
    }
    summary = reports.release_summary(
        current, [result], False, defs.campaign_signature(current, {})
    )
    (root / "reports" / "release-summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root, root.parent / "review"


def test_rebuild_is_repeatable_and_drops_stale_figures(pilot):
    root, output = pilot
    inputs = review._inventory(root)
    index = review.generate_review(root, output)
    assert "Not qualified" in index.read_text()
    assert len(list(output.rglob("*.png"))) == 1
    for page in output.rglob("README.md"):
        for link in re.findall(r"\]\((.*?)\)", page.read_text()):
            assert (page.parent / link).is_file()
    first = review._inventory(output)
    review.generate_review(root, output)
    assert first == review._inventory(output)
    assert review._inventory(root) == inputs
    (root / "reports" / "release-summary.json").unlink()
    review.generate_review(root, output)
    assert "Unavailable" in index.read_text()
    assert not list(output.rglob("*.png"))


def test_rebuild_preserves_manual_edits_and_rejects_raw_destination(pilot):
    root, output = pilot
    output.mkdir()
    page = output / "README.md"
    page.write_text("manual")
    with pytest.raises(ValueError, match="unmanaged"):
        review.generate_review(root, output)
    assert page.read_text() == "manual"
    with pytest.raises(ValueError, match="separate review"):
        review.generate_review(root, root / "reports")
    assert not list(output.parent.glob(".science-review-*"))


def test_cell_distinguishes_zero_and_missing():
    assert review._cell(None) == "Unavailable"
    assert review._cell(0.0) == "0"
    assert review._cell("a|b\nc") == r"a\|b c"


def test_archived_observation_cannot_restore_verdict(pilot):
    root, output = pilot
    config_path = root / "review.yml"
    config = yaml.safe_load(config_path.read_text())
    config["archived_examples"] = {"derive.bias_curves": "v2"}
    _write(config_path, config)
    (root / "reports" / "release-summary.json").unlink()
    index = review.generate_review(root, output)
    page = (output / "telescopes" / "MSTN-01" / "README.md").read_text()
    assert "Unavailable" in index.read_text()
    assert "excluded from qualification" in page
    assert "Archived" in page
    assert len(list(output.rglob("*.png"))) == 1
    assert "run-1" not in page
    before = review._inventory(output)
    config["archived_examples"] = {"derive.bias_curves": "v9"}
    _write(config_path, config)
    with pytest.raises(ValueError, match="not a configured source"):
        review.generate_review(root, output)
    assert before == review._inventory(output)


def test_review_rejects_conflicting_device_association(pilot):
    root, output = pilot
    config_path = root / "review.yml"
    config = yaml.safe_load(config_path.read_text())
    config["associations"] = {"ILLN-01": ["MSTS-02"]}
    _write(config_path, config)
    with pytest.raises(ValueError, match="Invalid review association"):
        review.generate_review(root, output)
    config_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing science review"):
        review.generate_review(root, output)
