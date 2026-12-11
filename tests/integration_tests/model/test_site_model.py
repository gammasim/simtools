#!/usr/bin/python3

import os
from pathlib import Path

import astropy.units as u
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.io.output_paths import OutputPaths
from simtools.model.site_model import SiteModel
from simtools.model_repository.repository import ModelRepository
from simtools.runtime.context import RunContext

MODEL_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"


@pytest.fixture
def model_version():
    return "8.0.0"


@pytest.fixture
def model_repository():
    path = os.environ.get(MODEL_PATH_ENV)
    if not path:
        pytest.skip(f"requires {MODEL_PATH_ENV}")
    return ModelRepository.from_files(path)


@pytest.fixture
def run_context(tmp_test_directory, model_repository):
    return RunContext.from_arguments(
        {},
        model_reader=model_repository,
        paths=OutputPaths(
            output_path=Path(tmp_test_directory) / "output",
            model_path=Path(tmp_test_directory) / "model",
        ),
    )


@pytest.fixture
def site_model_north_real(model_version, run_context, model_repository):
    return SiteModel(
        site="North",
        model_version=model_version,
        model_reader=model_repository,
        context=run_context,
    )


def test_get_reference_point(site_model_north_real):
    reference = site_model_north_real.get_reference_point()
    assert_quantity_allclose(reference["center_altitude"], 2177.0 * u.m)
    assert_quantity_allclose(reference["center_northing"], 3185067.275 * u.m)
    assert_quantity_allclose(reference["center_easting"], 217608.975 * u.m)
    assert reference["epsg_code"] == "EPSG:32628"


def test_get_corsika_site_parameters(site_model_north_real):
    parameters = site_model_north_real.get_corsika_site_parameters()
    assert_quantity_allclose(parameters["observation_level"], 2156.0 * u.m)
    assert set(parameters) == {
        "observation_level",
        "geomagnetic_horizontal",
        "geomagnetic_vertical",
        "geomagnetic_direction",
    }


def test_get_list_of_array_layouts(site_model_north_real):
    layouts = site_model_north_real.get_list_of_array_layouts()
    assert "1mst" in layouts
    assert "CTAO-North-LSTs" in layouts
    assert "LSTN-01" in layouts


def test_get_array_elements_for_layout(site_model_north_real):
    assert site_model_north_real.get_array_elements_for_layout("1mst") == ["MSTN-15"]
    assert site_model_north_real.get_array_elements_for_layout("1MST") == ["MSTN-15"]
    assert site_model_north_real.get_array_elements_for_layout("CTAO-North-LSTs") == [
        "LSTN-01",
        "LSTN-02",
        "LSTN-03",
        "LSTN-04",
    ]


def test_get_array_elements_for_layout_single_telescope(site_model_north_real):
    assert site_model_north_real.get_array_elements_for_layout("LSTN-01") == ["LSTN-01"]


def test_get_array_elements_for_layout_unknown(site_model_north_real):
    with pytest.raises(ValueError, match=r"Array layout 'no_such_layout' not found"):
        site_model_north_real.get_array_elements_for_layout("no_such_layout")


def test_get_array_elements_of_type(
    site_model_north_real, model_version, model_repository, run_context
):
    assert site_model_north_real.get_array_elements_of_type("LSTN") == [
        "LSTN-01",
        "LSTN-02",
        "LSTN-03",
        "LSTN-04",
    ]
    south = SiteModel(
        site="South",
        model_version=model_version,
        model_reader=model_repository,
        context=run_context,
    )
    assert south.get_array_elements_of_type("SSTS") == [f"SSTS-{i:02d}" for i in range(1, 51)]
    assert south.get_array_elements_of_type("LSTN") == []
    assert south.get_array_elements_of_type("NOT_A_TYPE") == []


def test_get_nsb_integrated_flux(site_model_north_real):
    flux = site_model_north_real.get_nsb_integrated_flux()
    assert flux > 0.0
    assert site_model_north_real.get_nsb_integrated_flux(
        wavelength_min=1000 * u.nm, wavelength_max=1001 * u.nm
    ) == pytest.approx(0.0)
