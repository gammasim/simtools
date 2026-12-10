#!/usr/bin/python3

import os
from pathlib import Path

import astropy.units as u
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.io.output_paths import OutputPaths
from simtools.model.telescope_model import TelescopeModel
from simtools.model.telescope_sphere import derive_telescope_sphere_radius
from simtools.model_repository.repository import ModelRepository
from simtools.runtime.context import RunContext

MODEL_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"
DISH = "telescope.optics.primary.segmented.dish"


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
def telescope_model_mst(model_version, run_context):
    return TelescopeModel(
        site="South",
        telescope_name="MSTx-FlashCam",
        model_version=model_version,
        label="test-telescope-model-mst",
        context=run_context,
    )


@pytest.fixture
def telescope_model_sst(model_version, run_context):
    return TelescopeModel(
        site="South",
        telescope_name="SSTS-design",
        model_version=model_version,
        label="test-telescope-model-sst",
        context=run_context,
    )


def _override_dish(model, **fields):
    """Override the segmented dish of a model with the given fields (lengths in m)."""
    value = {
        "frame": "telescope",
        "shape": "spherical",
        "shape_length": {"value": 19.2, "unit": "m"},
        "vertex_offset": {"value": -1.775, "unit": "m"},
    }
    value.update(fields)
    model.override(DISH, value)


def test_single_mirror_sphere_radius(telescope_model_mst):
    radius = derive_telescope_sphere_radius(telescope_model_mst)
    assert radius.unit == u.m
    assert_quantity_allclose(radius, 9.1046 * u.m, rtol=1e-3)


def test_dual_mirror_sphere_radius(telescope_model_sst):
    radius = derive_telescope_sphere_radius(telescope_model_sst)
    assert_quantity_allclose(radius, 3.5492 * u.m, rtol=1e-3)


def test_sphere_radius_grows_with_margin(telescope_model_sst):
    radius = derive_telescope_sphere_radius(telescope_model_sst)
    with_margin = derive_telescope_sphere_radius(telescope_model_sst, margin=1 * u.m)
    assert with_margin > radius


def test_parabolic_dish_sphere_radius(telescope_model_mst):
    _override_dish(telescope_model_mst, shape="parabolic")
    radius = derive_telescope_sphere_radius(telescope_model_mst)
    assert radius > 0 * u.m


def test_davies_cotton_dish_length_must_exceed_panel_radii(telescope_model_mst):
    _override_dish(telescope_model_mst, shape_length={"value": 1.0, "unit": "m"})
    with pytest.raises(ValueError, match=r"Davies-Cotton dish length must exceed panel-centre"):
        derive_telescope_sphere_radius(telescope_model_mst)
