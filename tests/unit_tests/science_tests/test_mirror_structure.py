import math
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.table import QTable, Table

from simtools.science_tests import mirror_structure


def reflectivity_table(value=0.9, angles=None):
    wavelength = np.array([700.0, 500.0, 200.0])
    if angles is None:
        return Table({"wavelength": wavelength * u.nm, "reflectivity": np.full(3, value)})
    return Table(
        {
            "wavelength": np.tile(wavelength, len(angles)),
            "incidence_angle": np.repeat(angles, 3),
            "reflectivity": np.repeat([value + 0.01 * i for i in range(len(angles))], 3),
        }
    )


class FakeModel:
    """Telescope model holding the parameters read by the mirror-structure evaluation."""

    def __init__(self, name, directory, parameters, tables, mirrors=None):
        self.name = name
        self.model_version = "8.0.0"
        self.config_file_directory = Path(directory)
        self.parameters = {key: {"value": value} for key, value in parameters.items()}
        self.parameters.update({name: {"value": name} for name in tables})
        self.tables = tables
        self.mirrors = SimpleNamespace(mirror_table=mirrors)
        self.model_reader = SimpleNamespace(export_model_files=lambda **_kwargs: None)

    def get_parameter_value(self, name):
        return self.parameters[name]["value"]

    def get_parameter_value_with_unit(self, name):
        return self.get_parameter_value(name) * u.cm

    def get_parameter_table(self, name):
        return self.tables[name]


def single_mirror_model(directory, name="MSTN-01", **parameters):
    mirrors = QTable({"mirror_diameter": [120.0, 120.0] * u.cm, "shape_type": [3, 3]})
    defaults = {
        "mirror_class": 1,
        "camera_body_diameter": 100.0,
        "camera_body_shape": 2,
        "telescope_transmission": [0.9, 0.0],
    }
    return FakeModel(
        name,
        directory,
        defaults | parameters,
        {"mirror_reflectivity": reflectivity_table()},
        mirrors,
    )


def test_evaluate_single_mirror_dish(tmp_test_directory):
    summary, curve = mirror_structure.evaluate(single_mirror_model(tmp_test_directory))

    metrics = {name: metric["value"] for name, metric in summary["metrics"].items()}
    facet = math.sqrt(3) / 2 * 1.2**2
    assert metrics["reflectivity_mean"] == pytest.approx(0.9)
    assert metrics["reflectivity_minus_mlt"] == pytest.approx(1.4)
    assert metrics["reflectivity_minus_kps1"] == pytest.approx(-1.4)
    assert metrics["n_facets"] == 2
    assert metrics["mirror_area"] == pytest.approx(2 * facet)
    assert metrics["camera_body_area_fraction"] == pytest.approx(1.0 / (2 * facet))
    assert metrics["explicit_structure"] == 0
    assert metrics["n_structure_elements"] == 0
    assert metrics["parameterised_shadowed_fraction"] == pytest.approx(0.1)
    assert summary["measurements"] == {"MLT": 0.886, "KPS1": 0.914}
    assert curve.colnames == ["wavelength", "reflectivity"]
    assert curve["wavelength"][[0, -1]].tolist() == [300.0, 550.0]


def test_evaluate_explicit_structure_and_no_camera_body(tmp_test_directory):
    model = single_mirror_model(tmp_test_directory, name="LSTN-01", camera_body_diameter=None)
    model.parameters["telescope_structure"] = {"value": "structure.ecsv"}
    model.tables["telescope_structure"] = Table({"id": ["mast-1", "mast-2", "mast-3"]})

    summary, _ = mirror_structure.evaluate(model)

    metrics = summary["metrics"]
    assert metrics["explicit_structure"]["value"] == 1
    assert metrics["n_structure_elements"]["value"] == 3
    assert metrics["camera_body_diameter"]["value"] == pytest.approx(0.0)
    assert "parameterised_shadowed_fraction" not in metrics
    assert "reflectivity_minus_mlt" not in metrics
    assert summary["measurements"] == {}


def dual_mirror_model(directory, segmented=False, secondary=None):
    segments = None
    if segmented:
        segments = [{"kind": "hex", "diameter": {"value": 100.0, "unit": "cm"}}] * 3
    parameters = {
        "mirror_class": 2,
        "primary_mirror_diameter": 400.0,
        "primary_mirror_hole_diameter": 200.0,
        "primary_mirror_segmentation": segments,
        "telescope_transmission": [0.96, 1.0],
    }
    tables = {
        "mirror_reflectivity": reflectivity_table(0.9, angles=[0.0, 30.0]),
    }
    if secondary is not None:
        tables["secondary_mirror_reflectivity"] = secondary
    return FakeModel("SSTS-01", directory, parameters, tables)


def test_dual_mirror_reuses_primary(tmp_test_directory):
    summary, curve = mirror_structure.evaluate(dual_mirror_model(tmp_test_directory))

    np.testing.assert_array_equal(curve["secondary_reflectivity"], curve["reflectivity"])
    assert math.isclose(summary["metrics"]["secondary_reflectivity_mean"]["value"], 0.9)


def test_dual_mirror_rejects_invalid_secondary(tmp_test_directory):
    model = dual_mirror_model(tmp_test_directory, secondary=Table())
    with pytest.raises(ValueError, match="misses column"):
        mirror_structure.evaluate(model)


@pytest.mark.parametrize("segmented", [True, False])
def test_evaluate_dual_mirror(tmp_test_directory, segmented):
    secondary = reflectivity_table(0.8, angles=[10.0, 0.0])
    model = dual_mirror_model(tmp_test_directory, segmented, secondary)

    summary, curve = mirror_structure.evaluate(model)

    metrics = {name: metric["value"] for name, metric in summary["metrics"].items()}
    assert metrics["reflectivity_mean"] == pytest.approx(0.9)
    assert metrics["secondary_reflectivity_mean"] == pytest.approx(0.81)
    assert curve.colnames == ["wavelength", "reflectivity", "secondary_reflectivity"]
    if segmented:
        assert metrics["n_facets"] == 3
        assert metrics["mirror_area"] == pytest.approx(3 * math.sqrt(3) / 2)
    else:
        assert metrics["n_facets"] == 0
        assert metrics["mirror_area"] == pytest.approx(math.pi * 3)


@pytest.mark.parametrize(
    ("table", "match"),
    [
        (Table({"wavelength": [300.0, 550.0]}), "misses column"),
        (Table({"wavelength": [350.0, 600.0], "reflectivity": [1.0, 1.0]}), "covers 350-600"),
    ],
)
def test_reflectivity_curve_rejects_table(table, match):
    with pytest.raises(ValueError, match=match):
        mirror_structure.reflectivity_curve(table, np.arange(300.0, 551.0))


@pytest.mark.parametrize(
    ("code", "area"),
    [(0, math.pi), (1, 2 * math.sqrt(3)), (2, 4.0), (3, 2 * math.sqrt(3))],
)
def test_aperture_area(code, area):
    assert mirror_structure.aperture_area(code, 2.0) == pytest.approx(area)


def test_aperture_area_unknown_shape():
    with pytest.raises(ValueError, match="shape code 7"):
        mirror_structure.aperture_area(7, 1.0)


def test_segment_geometry_ring():
    segment = {
        "kind": "ring",
        "count": 4,
        "r_min": {"value": 1.0, "unit": "m"},
        "r_max": {"value": 200.0, "unit": "cm"},
        "dphi": {"value": 90.0, "unit": "deg"},
    }
    count, area = mirror_structure.segment_geometry([segment])
    assert count == 4
    assert area == pytest.approx(3 * math.pi)


def test_segment_geometry_polygon():
    # Unit square in cm (counter-clockwise) and a right triangle in m (clockwise).
    square = {
        "kind": "polygon",
        "count": 1,
        "rotation": {"value": 30.0, "unit": "deg"},
        "vertices": [
            {"x": {"value": x, "unit": "cm"}, "y": {"value": y, "unit": "cm"}}
            for x, y in [(0, 0), (100, 0), (100, 100), (0, 100)]
        ],
    }
    triangle = {
        "kind": "polygon",
        "vertices": [
            {"x": {"value": x, "unit": "m"}, "y": {"value": y, "unit": "m"}}
            for x, y in [(0, 0), (0, 2), (3, 0)]
        ],
    }
    count, area = mirror_structure.segment_geometry([square, triangle])
    assert count == 2
    assert area == pytest.approx(1.0 + 3.0)


def test_segment_geometry_unsupported_kind():
    with pytest.raises(ValueError, match="kind star"):
        mirror_structure.segment_geometry([{"kind": "star"}])


def test_dual_mirror_rejects_file_backed_segmentation(tmp_test_directory):
    model = dual_mirror_model(tmp_test_directory)
    model.parameters["primary_mirror_segmentation"] = {"value": "segmentation.dat"}
    with pytest.raises(ValueError, match="File-backed primary_mirror_segmentation"):
        mirror_structure.evaluate(model)


def test_scalar_transmission_and_default_camera_shape(tmp_test_directory):
    model = single_mirror_model(tmp_test_directory, telescope_transmission=0.95)
    del model.parameters["camera_body_shape"]

    metrics = mirror_structure.evaluate(model)[0]["metrics"]

    facet = math.sqrt(3) / 2 * 1.2**2
    assert metrics["parameterised_shadowed_fraction"]["value"] == pytest.approx(0.05)
    assert metrics["camera_body_area_fraction"]["value"] == pytest.approx(math.pi / 4 / (2 * facet))


def test_write_results(tmp_test_directory):
    summary = {"telescope": "LSTN-01", "metrics": {}}
    curve = Table({"wavelength": [300.0], "reflectivity": [0.9]})

    summary_file, curve_file = mirror_structure.write_results(
        summary, curve, Path(tmp_test_directory) / "out"
    )

    assert yaml.safe_load(summary_file.read_text(encoding="utf-8")) == summary
    assert Table.read(curve_file, format="ascii.ecsv")["reflectivity"].tolist() == [0.9]
    assert summary_file.match(mirror_structure.SUMMARY_PATTERN)
    assert curve_file.match(mirror_structure.CURVE_PATTERN)
