#!/usr/bin/python3

import pytest
from astropy.table import Table

from simtools.data_model import model_schema
from simtools.model import export_common
from simtools.ray_tracing import parameter_changes


class _MirrorModelStub:
    """Telescope model stand-in returning the mirror records read by single_mirror."""

    _VALUES = {
        parameter_changes.FOCAL_SURFACE: {
            "focal_length": {"value": 2800.0, "unit": "cm"},
            "focus_offset": {"axial_offset": {"value": 0.0, "unit": "m"}},
            "frame": "telescope",
        },
        parameter_changes.DISH: {
            "shape": "parabolic",
            "shape_length": {"value": 1200.0, "unit": "cm"},
            "vertex_offset": {"value": 0.0, "unit": "cm"},
            "frame": "primary_mirror",
        },
        parameter_changes.CAMERA_BODY: {
            "shape": {"type": "circle"},
            "diameter": {"value": 3.48, "unit": "m"},
            "depth": {"value": 0.0, "unit": "m"},
        },
        parameter_changes.FACET_ORIENTATION: parameter_changes.facet_orientation_record(
            [0.0, 28.0, 0.0, 0.0], [0.0, 28.0, 0.0, 0.0]
        ),
    }

    def value(self, path):
        return self._VALUES[path]


def test_perfect_mirror_records_match_descriptors():
    for path, record in parameter_changes.PERFECT_MIRROR.items():
        model_schema.validate_value(path, record)


def test_perfect_mirror_values():
    perfect = parameter_changes.PERFECT_MIRROR
    assert perfect[parameter_changes.SURFACE_SCATTERING]["sigma_1"]["value"] == pytest.approx(0.0)
    assert perfect[parameter_changes.FACET_ORIENTATION]["vertical"]["reference_zenith_angle"] == {
        "value": pytest.approx(28.0),
        "unit": "deg",
    }


def test_single_mirror():
    changes = parameter_changes.single_mirror(_MirrorModelStub(), "mirror.ecsv", 1600.0, 3200.0)
    for path, record in changes.items():
        model_schema.validate_value(path, record)
    assert changes[parameter_changes.FACETS] == {"table": "mirror.ecsv"}
    assert changes[parameter_changes.FACET_FOCAL_LENGTH] == {"value": 1600.0, "unit": "cm"}
    assert changes[parameter_changes.FOCAL_SURFACE]["focal_length"] == {"value": 32.0, "unit": "m"}
    assert changes[parameter_changes.DISH]["shape"] == "spherical"
    assert changes[parameter_changes.DISH]["shape_length"] == {"value": 1600.0, "unit": "cm"}
    assert changes[parameter_changes.OBSCURATION_TYPE] == {"selected": "parametrised"}
    body = changes[parameter_changes.CAMERA_BODY]
    assert body["diameter"] == {"value": 0.0, "unit": "m"}
    assert body["shape"] == {"type": "circle"}


def test_sim_telarray_options_empty_changes(telescope_model_mst):
    assert parameter_changes.sim_telarray_options(telescope_model_mst, {}) == {}


def test_option_text_writes_unset_value_as_none():
    assert parameter_changes._option_text({"value": None}) == "none"
    assert parameter_changes._option_text({"value": True}) == "1"
    assert parameter_changes._option_text({"value": [1.0, 2.5]}) == "1.0,2.5"


def test_facets_with_descriptor_columns_convert_shape_codes_to_float():
    table = Table(
        {
            "mirror_x": [0.0],
            "mirror_y": [0.0],
            "mirror_z": [0.0],
            "mirror_diameter": [120.0],
            "focal_length": [0.0],
            "shape": ["hexagon"],
            "shape_rotation": [0.0],
            "mirror_panel_id": [1],
        }
    )

    converted = parameter_changes._facets_with_descriptor_columns(table)

    assert list(converted.colnames) == list(export_common._FACET_COLUMNS)
    assert converted["shape_type"].dtype.kind == "f"
    assert converted["shape_type"][0] == pytest.approx(3.0)
