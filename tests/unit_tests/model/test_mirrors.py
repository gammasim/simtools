#!/usr/bin/python3

from pathlib import Path

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.model.mirrors import (
    InvalidMirrorListFileError,
    Mirrors,
    is_dual_mirror,
    shape_code,
    uses_segmented_dual_mirror_geometry,
)


def _facet_table(codes=(1.0, 1.0)):
    """Return a mirror panel table with the columns of the mirror_panel parameter."""
    return Table(
        {
            "x": [-620.8, -558.72] * u.cm,
            "y": [0.0, 107.53] * u.cm,
            "diameter": [120.0, 120.0] * u.cm,
            "focal_length": [0.0, 0.0] * u.cm,
            "shape_type": list(codes),
            "z": [0.0, 0.0] * u.cm,
            "mirror_panel_id": [0, 1],
        }
    )


def test_shape_code():
    assert shape_code("circle") == 0
    assert shape_code("square") == 2
    assert shape_code("hexagon", 30.0) == 1
    assert shape_code("hexagon", 0.0) == 3
    assert shape_code("hexagon", 60.0) == 3
    with pytest.raises(ValueError, match=r"Hexagon rotation 15.0 deg has no geometry code"):
        shape_code("hexagon", 15.0)
    with pytest.raises(ValueError, match=r"Unknown shape type triangle"):
        shape_code("triangle")


def test_mirrors_from_table(tmp_test_directory):
    mirrors = Mirrors(_facet_table(codes=(1.0, 0.0)))
    assert mirrors.number_of_mirrors == 2
    assert mirrors.mirror_diameter.to_value(u.cm) == pytest.approx(120.0)
    assert mirrors.shape_type == 1
    assert list(mirrors.mirror_table["shape_code"]) == [1, 0]


def test_mirrors_from_ecsv_file(tmp_test_directory):
    file_name = Path(tmp_test_directory) / "mirror_list.ecsv"
    _facet_table().write(file_name, format="ascii.ecsv", overwrite=True)
    mirrors = Mirrors(file_name)
    assert mirrors.number_of_mirrors == 2


def test_mirrors_rejects_non_ecsv_file(tmp_test_directory):
    file_name = Path(tmp_test_directory) / "mirror_list.dat"
    file_name.write_text("1 2 3\n")
    with pytest.raises(InvalidMirrorListFileError, match=r"must be an ECSV table"):
        Mirrors(file_name)


def test_mirrors_missing_columns(tmp_test_directory):
    table = _facet_table()
    table.remove_column("shape_type")
    with pytest.raises(
        InvalidMirrorListFileError, match=r"misses required columns \['shape_type'\]"
    ):
        Mirrors(table)


def test_mirrors_unknown_shape_code():
    with pytest.raises(InvalidMirrorListFileError, match=r"shape_type codes outside"):
        Mirrors(_facet_table(codes=(1.0, 7.0)))


def test_mirrors_reads_shape_codes_of_the_model_table(tmp_test_directory):
    """The model table has float shape codes: 0 circle, 1/3 hexagon, 2 square."""
    mirrors = Mirrors(_facet_table(codes=(3.0, 2.0)))
    assert mirrors.shape_type == 3
    assert list(mirrors.mirror_table["shape_code"]) == [3, 2]


def test_mirrors_empty_table():
    with pytest.raises(InvalidMirrorListFileError, match=r"contains no mirrors"):
        Mirrors(_facet_table()[:0])


def test_get_single_mirror_parameters():
    mirrors = Mirrors(_facet_table(codes=(1.0, 0.0)))
    x, y, diameter, focal_length, code = mirrors.get_single_mirror_parameters(1)
    assert x.to_value(u.cm) == pytest.approx(-558.72)
    assert y.to_value(u.cm) == pytest.approx(107.53)
    assert diameter.to_value(u.cm) == pytest.approx(120.0)
    assert focal_length.to_value(u.cm) == pytest.approx(0.0)
    assert code.value == 0


def test_get_single_mirror_parameters_unknown_number_uses_first_mirror():
    mirrors = Mirrors(_facet_table())
    x, _, _, _, _ = mirrors.get_single_mirror_parameters(99)
    assert x.to_value(u.cm) == pytest.approx(-620.8)


class _OpticsStub:
    """Minimal model exposing the value and has accessors used by the mirror helpers."""

    def __init__(self, values):
        self._values = values

    def value(self, path):
        return self._values[path]

    def has(self, path):
        return path in self._values


SINGLE_MIRROR = {"telescope.optics.design": {"selected": "single_mirror"}}
DUAL_MIRROR = {"telescope.optics.design": {"selected": "dual_mirror"}}


def test_is_dual_mirror():
    assert not is_dual_mirror(_OpticsStub(SINGLE_MIRROR))
    assert is_dual_mirror(_OpticsStub(DUAL_MIRROR))


def test_uses_segmented_dual_mirror_geometry():
    # Single-mirror telescopes never use the dual-mirror segmented geometry.
    assert not uses_segmented_dual_mirror_geometry(_OpticsStub(SINGLE_MIRROR))
    segmented = {
        **DUAL_MIRROR,
        "telescope.optics.primary.aspheric.mirror_panel": {"value": [{"kind": "ring"}]},
    }
    assert uses_segmented_dual_mirror_geometry(_OpticsStub(segmented))
    unsegmented = {**DUAL_MIRROR, "telescope.optics.primary.aspheric.mirror_panel": {"value": []}}
    assert not uses_segmented_dual_mirror_geometry(_OpticsStub(unsegmented))
