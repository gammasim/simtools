"""Tests for the immutable records passed between review readers and renderers."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from simtools.visualization.review_records import ReviewSection, ReviewSide, ReviewValue


@pytest.fixture
def matched_pair(tmp_test_directory):
    """A telescope section with both candidate and reference products."""
    root = Path(tmp_test_directory)
    return ReviewSection(
        entity_kind="telescope",
        entity_name="MSTN-01",
        site="North",
        layout="North-4LST-15MST",
        test_id="gamma",
        candidate=ReviewSide("v0.41.0", True, (root / "candidate.json",), "run-c"),
        reference=ReviewSide("v0.40.0", True, (root / "reference.json",), "run-r"),
        mode="regression",
        qualification_role="required",
        runner_status="pass",
    )


@pytest.fixture
def missing_side(matched_pair):
    """A section whose reference is explicitly unavailable."""
    return replace(
        matched_pair,
        reference=ReviewSide("v0.40.0", False),
        runner_status="missing",
        runner_reason="reference product unavailable",
    )


@pytest.fixture
def two_references(matched_pair):
    """Two independent sections for one test and candidate."""
    return (
        matched_pair,
        replace(
            matched_pair,
            reference=ReviewSide("v0.41.0-simtel", True, (Path("simtel.json"),), "run-s"),
            mode="cross_chain",
        ),
    )


def test_pair_and_missing_side_preserve_availability(matched_pair, missing_side):
    assert matched_pair.candidate.available
    assert matched_pair.reference.available
    assert missing_side.candidate.available
    assert not missing_side.reference.available
    assert missing_side.runner_reason == "reference product unavailable"


def test_references_for_same_test_remain_distinct(two_references):
    first, second = two_references
    assert first.test_id == second.test_id
    assert first.reference.name != second.reference.name
    assert first != second


def test_site_result_keeps_site_scope(matched_pair):
    site_result = replace(matched_pair, entity_kind="site", entity_name="North", layout=None)
    assert site_result.entity_kind == "site"
    assert site_result.entity_name == "North"
    assert site_result != matched_pair


def test_records_are_immutable_and_zero_is_not_missing(matched_pair):
    with pytest.raises(FrozenInstanceError):
        matched_pair.runner_status = "fail"
    measured_zero = ReviewValue("events", 0)
    absent = ReviewValue("events", None)
    assert measured_zero.value == 0
    assert absent.value is None
