#!/usr/bin/python3

from pathlib import Path

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.model.array_model import ArrayModel


def test_array_model_from_telescope_names(model_version, run_context, model_repository):
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )
    assert list(array_model.telescope_models) == ["LSTN-01"]
    assert array_model.layout_name is None


def test_array_model_without_elements_raises(model_version, run_context, model_repository):
    with pytest.raises(ValueError, match=r"No array elements found"):
        ArrayModel(
            model_version=model_version,
            site="North",
            model_reader=model_repository,
            context=run_context,
        )


def test_array_model_from_position_file(
    model_version, run_context, model_repository, tmp_test_directory
):
    file_name = Path(tmp_test_directory) / "positions.ecsv"
    Table(
        {
            "telescope_name": ["LSTN-01"],
            "position_x": [-70.91] * u.m,
            "position_y": [-52.35] * u.m,
            "position_z": [45.0] * u.m,
        }
    ).write(file_name, format="ascii.ecsv", overwrite=True)
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=str(file_name),
        model_reader=model_repository,
        context=run_context,
    )
    record = array_model.array_elements["LSTN-01"]
    assert record["frame"] == "ground"
    assert record["x"]["value"] == pytest.approx(-70.91)
    assert list(array_model.telescope_models) == ["LSTN-01"]


def _position_record(model_repository, telescope):
    model_repository.set_record(
        telescope,
        "telescope.position",
        {
            "frame": "ground",
            "ground": {
                "x": {"unit": "m", "value": 1.0},
                "y": {"unit": "m", "value": 2.0},
                "z": {"unit": "m", "value": 3.0},
            },
        },
    )


def test_export_array_elements_requires_bounding_sphere(
    model_version, run_context, model_repository
):
    _position_record(model_repository, "LSTN-01")
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )

    with pytest.raises(ValueError, match=r"LSTN-01 has no telescope\.optics\.bounding_sphere"):
        array_model.export_array_elements_as_table()


def test_export_array_elements_reads_bounding_sphere(model_version, run_context, model_repository):
    _position_record(model_repository, "LSTN-01")
    model_repository.set_record(
        "LSTN-01", "telescope.optics.bounding_sphere", {"value": 12.5, "unit": "m"}
    )
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )

    table = array_model.export_array_elements_as_table()

    assert table["sphere_radius"][0].to_value(u.m) == pytest.approx(12.5)
