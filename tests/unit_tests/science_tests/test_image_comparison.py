import json
import logging
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table, vstack

from simtools.io import fits_stream_writer, science_products
from simtools.science_tests import comparison_io, image_comparison
from simtools.visualization.visualize import pdf_report

NAME = "zenith=20 deg"


def _table(scale=1.0, events=50, first_event=0, zenith=20.0, energy=1.0, azimuth=180.0, seed=7):
    rng = np.random.default_rng(1)
    shower = np.random.default_rng(seed).uniform(size=(3, 2000))[:, np.arange(events) + first_event]
    table = Table()
    table["run"] = np.ones(events, dtype=int)
    table["event_id"] = np.arange(events) + first_event
    table["zenith"] = np.full(events, zenith)
    table["azimuth"] = np.full(events, azimuth)
    table["energy"] = np.full(events, energy)
    table["h_first_int"] = 1e4 + 2e4 * shower[0]
    table["xcore"] = 600 * shower[1] - 300
    table["ycore"] = 600 * shower[2] - 300
    table["multiplicity"] = np.ones(events, dtype=int)
    for name in image_comparison.PARAMETERS:
        table[name] = rng.uniform(1.0, 2.0, events) * scale
    return table


def _write(directory, table):
    path = Path(directory) / "LSTN-01" / science_products.IMAGE_PARAMETERS_FILE
    path.parent.mkdir(parents=True)
    table.meta["EXTNAME"] = science_products.IMAGE_PARAMETERS_PATH
    fits_stream_writer.write_table_chunks(
        [table], path, metadata_documents={science_products.IMAGE_PARAMETERS_METADATA: {}}
    )
    return str(directory)


def _compare(tmp_test_directory, reference, candidate):
    root = Path(tmp_test_directory)
    args = {
        "baseline_path": _write(root / "a", reference),
        "candidate_path": _write(root / "b", candidate),
        "baseline_label": "a",
        "candidate_label": "b",
        "telescopes": [],
    }
    result = {"comparisons": {}, "diagnostics": []}
    with pdf_report(root / "report.pdf") as pdf_pages:
        complete = image_comparison.compare(args, {}, result, pdf_pages)
    json.dumps(result)
    return complete, result


def test_identical_productions_agree(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _table(), _table())

    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert complete
    assert not any(change["advisory"] for change in changes.values())
    assert changes[f"size ({NAME})"]["paired"]
    assert changes[f"multiplicity ({NAME})"]["tolerance"] is None
    assert changes[f"distributions ({NAME})"]["rejected"] == []


def test_scaled_candidate_is_flagged(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _table(), _table(scale=1.05, first_event=1000))

    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert complete
    assert changes[f"size ({NAME})"]["relative"] == pytest.approx(0.05)
    assert changes[f"size ({NAME})"]["advisory"]
    assert not changes[f"size ({NAME})"]["paired"]
    assert not changes[f"distance ({NAME})"]["advisory"]


def _without_size():
    table = _table()
    table.remove_column("size")
    return table


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        (_table(zenith=40.0), "missing in"),
        (_table(events=1), "fewer than two images"),
        (_table()[:0], "contain no images"),
        (_without_size(), "lack column(s): size"),
    ],
)
def test_incomplete_comparisons(tmp_test_directory, candidate, message):
    complete, result = _compare(tmp_test_directory, _table(), candidate)

    assert not complete
    assert message in result["diagnostics"][-1]


def test_single_common_event_gives_unpaired_comparison(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _table(), _table(first_event=49))

    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert complete
    assert not changes[f"size ({NAME})"]["paired"]


def test_empty_baseline_is_incomplete(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _table()[:0], _table()[:0])

    assert not complete
    assert len(result["comparisons"]["LSTN-01"]["diagnostics"]) == 2


def test_missing_baseline_is_no_reference(tmp_test_directory):
    args = {"baseline_path": str(Path(tmp_test_directory) / "none"), "candidate_path": "b"}
    result = {"comparisons": {}, "diagnostics": []}
    with pdf_report(Path(tmp_test_directory) / "report.pdf") as pdf_pages:
        assert not image_comparison.compare(args, {}, result, pdf_pages)

    assert result["status"] == comparison_io.NO_REFERENCE


def test_matched_rows_requires_the_same_showers():
    reference = _table()

    assert image_comparison.matched_rows(reference, _table(energy=2.0)) is None
    assert image_comparison.matched_rows(reference, _table(first_event=100)) is None
    assert image_comparison.matched_rows(reference, _table(first_event=40))[0].size == 10


def test_matched_rows_requires_identical_showers_of_fixed_energy():
    reference = _table()

    assert image_comparison.matched_rows(reference, _table(seed=8)) is None
    assert image_comparison.matched_rows(reference, _table())[0].size == 50
    assert image_comparison.matched_rows(reference, _table().copy()[:0]) is None
    no_core = _table()
    no_core.remove_column("xcore")
    assert image_comparison.matched_rows(reference, no_core) is None


def test_matched_rows_separates_azimuth_configurations():
    both = vstack([_table(azimuth=0.0), _table(azimuth=180.0, seed=9)])

    pairs = image_comparison.matched_rows(both, both)

    assert pairs[0].size == 100
    assert (both["azimuth"][pairs[0]] == both["azimuth"][pairs[1]]).all()
    assert image_comparison.matched_rows(both, _table(azimuth=0.0)) is not None
    assert image_comparison.matched_rows(both, _table(azimuth=90.0)) is None


def test_matched_rows_rejects_repeated_keys(caplog):
    repeated = vstack([_table(), _table()])

    with caplog.at_level(logging.WARNING):
        assert image_comparison.matched_rows(repeated, _table()) is None
        assert image_comparison.matched_rows(_table(), repeated) is None

    assert "repeated" in caplog.text


def test_independent_showers_are_not_paired(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _table(), _table(seed=8))

    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert complete
    assert not changes[f"size ({NAME})"]["paired"]


def test_mean_change_of_zero_reference():
    change = image_comparison.mean_change(np.zeros(3), np.ones(3), None)

    assert change["relative"] is None
    assert image_comparison._judge(change, "size", 20.0, 0.01)["advisory"]


def test_mean_change_keeps_unmatched_images_in_means():
    reference = np.array([1.0, 2.0, 3.0, 10.0])
    candidate = np.array([2.0, 3.0, 4.0, 20.0])
    change = image_comparison.mean_change(reference, candidate, (np.arange(3), np.arange(3)))

    assert change["paired"]
    assert np.isclose(change["baseline"], 4.0)
    assert np.isclose(change["candidate"], 7.25)
    assert change["count"] == 4
    assert np.isclose(change["standard_error"], 0.0)


def test_mean_change_falls_back_to_independent_error():
    reference = np.array([1.0, 2.0, 3.0])
    candidate = np.array([2.0, 3.0, 5.0])
    change = image_comparison.mean_change(reference, candidate, (np.array([0]), np.array([0])))

    assert not change["paired"]
    assert change["standard_error"] > 0


def test_holm_rejected():
    assert image_comparison.holm_rejected({"a": 1e-9, "b": 0.0004, "c": 0.5}, 0.001) == ["a", "b"]
    assert image_comparison.holm_rejected({"a": 0.5, "b": 0.0004}, 0.001) == ["b"]
