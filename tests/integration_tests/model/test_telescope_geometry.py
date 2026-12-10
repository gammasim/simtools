#!/usr/bin/python3

import os
from pathlib import Path

import pytest

from simtools.io.output_paths import OutputPaths
from simtools.model.telescope_geometry import (
    Element,
    TelescopeGeometry,
    overall_offset,
    telescope_geometry,
)
from simtools.model.telescope_model import TelescopeModel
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
def telescope_model_lst(model_version, run_context):
    return TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=model_version,
        label="test-telescope-model-lst",
        context=run_context,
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


def test_telescope_geometry_single_mirror_segmented(telescope_model_mst):
    geometry = telescope_geometry(telescope_model_mst)
    assert isinstance(geometry, TelescopeGeometry)
    assert geometry.name == telescope_model_mst.name
    assert len(geometry.mirrors) == 86
    assert len(geometry.camera) == 1
    assert len(geometry.structure) == 203
    assert all(isinstance(element, Element) for element in geometry.mirrors)


def test_telescope_geometry_single_mirror_facets_without_structure(telescope_model_lst):
    geometry = telescope_geometry(telescope_model_lst)
    assert len(geometry.mirrors) == 198
    assert len(geometry.camera) == 1
    assert geometry.structure == []


def test_telescope_geometry_dual_mirror(telescope_model_sst):
    geometry = telescope_geometry(telescope_model_sst)
    names = {element.name for element in geometry.mirrors}
    assert {"primary", "secondary"} <= names
    assert len(geometry.mirrors) == 4
    assert len(geometry.camera) == 1
    assert len(geometry.structure) == 4


def test_overall_offset(telescope_model_mst, telescope_model_sst):
    assert overall_offset(telescope_model_mst) == pytest.approx(-1.775)
    assert overall_offset(telescope_model_sst) == pytest.approx(0.0)
