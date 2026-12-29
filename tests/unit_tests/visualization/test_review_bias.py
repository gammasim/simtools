"""Tests for review bias-curve plots."""

import json
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.table import Table

from simtools.visualization import review_bias
from simtools.visualization.review_records import ReviewSection, ReviewSide


def _section(candidate, reference=()):
    return ReviewSection(
        entity_kind="telescope",
        entity_name="MSTN-01",
        site="North",
        test_id="bias_curves",
        candidate=ReviewSide("candidate", bool(candidate), tuple(candidate)),
        reference=ReviewSide("reference", bool(reference), tuple(reference)),
        mode="regression",
        qualification_role="required",
        runner_status="pass",
    )


def _write_curve(path, thresholds, unit=u.mV, proton=True, uncertainty=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = Table()
    table["threshold"] = thresholds * unit if unit else thresholds
    table["NSB rate (Hz)"] = np.asarray(thresholds, dtype=float) * 2
    if uncertainty:
        table["NSB error (Hz)"] = np.ones(len(thresholds))
    if proton:
        table["Proton rate (Hz)"] = np.asarray(thresholds, dtype=float) * 3
        if uncertainty:
            table["Proton error (Hz)"] = np.ones(len(thresholds)) * 0.5
    table.write(path, format="ascii.ecsv")
    return path


def test_plot_keeps_only_exact_shared_threshold_ratios(mocker, tmp_test_directory):
    root = Path(tmp_test_directory)
    candidate = _write_curve(root / "candidate" / "bias_curve.ecsv", [10, 20, 30])
    reference = _write_curve(root / "reference" / "bias_curve.ecsv", [10, 25, 30])

    open_figures = []
    mocker.patch.object(review_bias.plt, "close", side_effect=open_figures.append)
    result = review_bias.render(_section([candidate], [reference]), root / "figures")

    assert result.figures[0].path.is_file()
    assert result.figures[0].path.is_absolute()
    assert "statistical verdict" in result.finding
    ratio_line = open_figures[0].axes[1].lines[0]
    assert list(ratio_line.get_xdata()) == [10, 30]
    assert "Threshold coverage" in result.finding


def test_single_source_omits_ratio_panel_and_reports_missing_proton(tmp_test_directory):
    root = Path(tmp_test_directory)
    candidate = _write_curve(root / "bias_curve.ecsv", [10, 20], proton=False)

    result = review_bias.render(_section([candidate]), root / "figures")

    assert len(result.figures) == 1
    assert result.figures[0].path.exists()
    assert "Unavailable rate series" in " ".join(result.source_notes)


def test_missing_uncertainty_is_reported(tmp_test_directory):
    root = Path(tmp_test_directory)
    candidate = _write_curve(root / "bias_curve.ecsv", [10, 20], uncertainty=False)

    result = review_bias.render(_section([candidate]), root / "figures")

    assert "Uncertainty columns unavailable" in " ".join(result.source_notes)


def test_zero_reference_rate_is_not_in_ratio(tmp_test_directory, mocker):
    root = Path(tmp_test_directory)
    candidate = _write_curve(root / "candidate" / "bias_curve.ecsv", [10, 20])
    reference = _write_curve(root / "reference" / "bias_curve.ecsv", [10, 20])
    table = Table.read(reference, format="ascii.ecsv")
    table["NSB rate (Hz)"] = [0.0, 40.0] * u.Hz
    table.write(reference, format="ascii.ecsv", overwrite=True)
    open_figures = []
    mocker.patch.object(review_bias.plt, "close", side_effect=open_figures.append)

    review_bias.render(_section([candidate], [reference]), root / "figures")

    assert list(open_figures[0].axes[1].lines[0].get_xdata()) == [20]


def test_incompatible_threshold_units_are_rejected(tmp_test_directory):
    root = Path(tmp_test_directory)
    candidate = _write_curve(root / "candidate" / "bias_curve.ecsv", [10, 20])
    reference = _write_curve(root / "reference" / "bias_curve.ecsv", [10, 20], unit=None)
    threshold = root / "reference" / "discriminator_threshold" / "1.json"
    threshold.parent.mkdir()
    threshold.write_text(json.dumps({"unit": "count", "value": 10}), encoding="utf-8")

    with pytest.raises(ValueError, match="threshold units do not match"):
        review_bias.render(_section([candidate], [reference, threshold]), root / "figures")
