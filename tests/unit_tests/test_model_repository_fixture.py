"""Contract of the in-memory model repository fixture against the real repository."""

import inspect

import pytest

from simtools.model_repository.repository import ModelRepository as RealRepository

READER_METHODS = (
    "model_versions",
    "site_of",
    "bundle",
    "production_table",
    "production_table_names",
)


def _parameter_names(function):
    return list(inspect.signature(function).parameters)


@pytest.mark.parametrize("method", READER_METHODS)
def test_fixture_reader_signature_matches_real_repository(model_repository, method):
    assert _parameter_names(getattr(type(model_repository), method)) == _parameter_names(
        getattr(RealRepository, method)
    )


def test_set_record_adds_record_and_table_asset(model_repository, model_version, make_ecsv):
    table = make_ecsv({"wavelength": ("nm", [300.0, 400.0])})
    model_repository.set_record(
        "LSTN-01", "telescope.test.table", {"table": "test.ecsv"}, assets={"test.ecsv": table}
    )
    bundle = model_repository.bundle(model_version, "LSTN-01")
    assert bundle.has("telescope.test.table")
    assert bundle.table("telescope.test.table")["wavelength"].unit == "nm"
    assert bundle.design == "LSTN-design"


def test_set_record_keeps_existing_records(model_repository, model_version):
    model_repository.set_record("OBS-North", "site.test.value", {"value": 1.0, "unit": None})
    bundle = model_repository.bundle(model_version, "OBS-North")
    assert bundle.has("array.location")
    assert bundle.has("conditions.night_sky.scaling")
    assert bundle.has("site.test.value")


def test_production_table_reports_design_and_records(model_repository, model_version):
    table = model_repository.production_table(model_version, "LSTN-01")
    assert table["design"] == "LSTN-design"
