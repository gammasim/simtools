"""Tests of the telescope structure plot (nominal geometry from model parameters)."""

from pathlib import Path

import numpy as np
import pytest

from simtools.applications import plot_telescope_structure as app
from simtools.configuration.commandline_parser import CommandLineParser
from simtools.model.telescope_geometry import Element, TelescopeGeometry
from simtools.visualization import plot_telescope_structure as pts


def test_convex_hull_of_square_with_interior_point():
    ring = pts._convex_hull([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)])
    assert len(ring) == 5
    assert ring[0] == pytest.approx(ring[-1])


def test_sky_view_marks_positive_axes():
    figure, axis = pts.plt.subplots()
    try:
        axis.set_xlim(-2.0, 2.0)
        axis.set_ylim(-1.0, 1.0)
        axis.set_aspect("equal")
        pts._add_orientation_arrows(axis)
        arrows = [annotation for annotation in axis.texts if not annotation.get_text()]
        labels = {label.get_text() for label in axis.texts if label.get_text()}

        assert labels == {"top", "right"}
        assert len(arrows) == 2
        vectors = {
            label: axis.transData.transform(arrow.xy) - axis.transData.transform(arrow.xyann)
            for label, arrow in zip(("top", "right"), arrows, strict=True)
        }
        assert vectors["top"][0] < 0
        assert vectors["top"][1] == pytest.approx(0.0, abs=1e-9)
        assert vectors["right"][0] == pytest.approx(0.0, abs=1e-9)
        assert vectors["right"][1] > 0
    finally:
        pts.plt.close(figure)


def test_cli_accepts_telescope_structure_file(tmp_test_directory):
    structure_file = tmp_test_directory / "structure.ecsv"
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)

    arguments = parser.parse_args(["--telescope_structure_file", str(structure_file)])

    assert arguments.telescope_structure_file == structure_file


def _square(name="facet", **kwargs):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    return Element(name, kwargs.pop("group", "mirror"), points, **kwargs)


def _mast(name="mast-0", x=1.0):
    return Element(name, "mast", np.array([[x, 0.0, 0.5], [x, 0.0, 10.0]]), 0.1)


def test_convex_hull_degenerate_input_is_a_polyline():
    assert len(pts._convex_hull([(0, 0), (1, 1)])) == 2


def test_draw_skips_side_only_element_in_sky_view():
    figure, axes = pts.plt.subplots()
    wire = Element("w", "mirror", np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]), 0.0, "wire", True)

    pts._draw(axes, wire, 0, 1, "black", "black", lw=1.0, zorder=1)
    assert not axes.lines
    pts._draw(axes, wire, 0, 2, "black", "black", lw=1.0, zorder=1)
    assert len(axes.lines) == 1
    pts.plt.close(figure)


def test_draw_cylinder_polygon_and_degenerate_polygon():
    figure, axes = pts.plt.subplots()
    pts._draw(axes, _mast(), 0, 2, "black", "black", lw=1.0, zorder=1)
    assert len(axes.lines) == 1
    pts._draw(axes, _square(), 0, 1, "white", "grey", lw=1.0, zorder=1)
    assert len(axes.patches) == 1
    # Seen edge-on, a flat element collapses to a line.
    pts._draw(axes, _square(), 0, 2, "white", "grey", lw=1.0, zorder=1)
    assert len(axes.lines) == 2
    pts.plt.close(figure)


def test_structure_style_without_and_with_shares():
    cmap = pts.plt.get_cmap("Blues")
    neutral = (pts.NEUTRAL, 1.0, "-")
    assert pts._structure_style(_mast(), None, 0.0, cmap) == neutral
    assert pts._structure_style(_mast(), {"other": (1.0, 1)}, 1.0, cmap) == neutral
    assert pts._structure_style(_mast(), {"mast-0": (0.0, 5)}, 1.0, cmap) == (
        pts.NEUTRAL,
        2.0,
        "-",
    )
    colour, zorder, linestyle = pts._structure_style(_mast(), {"mast-0": (0.5, 0)}, 1.0, cmap)
    assert colour == cmap(0.25 + 0.75 * 0.5)
    assert zorder == pytest.approx(2.5)
    assert linestyle == ":"


def test_draw_mirrors_distinguishes_holes_and_profiles():
    figure, axes = pts.plt.subplots()
    profile = Element("p", "mirror", np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]), 0.0, "wire")
    pts._draw_mirrors(axes, [_square(group="mirror_hole"), profile, _square()], 0, 1)
    assert len(axes.patches) == 2
    assert len(axes.lines) == 1
    pts.plt.close(figure)


def test_legend_lists_only_present_elements():
    figure, axes = pts.plt.subplots()
    pts._add_legend(axes, TelescopeGeometry("EMPTY"))
    assert axes.get_legend() is None
    pts._add_legend(axes, TelescopeGeometry("T", mirrors=[_square()], camera=[_square()]))
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["mirrors", "camera housing"]
    pts.plt.close(figure)


def test_plot_writes_figure(tmp_test_directory):
    geometry = TelescopeGeometry(
        "TEST", mirrors=[_square()], camera=[_square("cam", group="camera")]
    )
    pts.plot_telescope_structure(geometry, tmp_test_directory / "structure")
    assert list(Path(tmp_test_directory).glob("structure*.png"))


def test_plot_with_shares_writes_figure(tmp_test_directory):
    geometry = TelescopeGeometry(
        "TEST", mirrors=[_square()], structure=[_mast("mast-0"), _mast("mast-1", 2.0)]
    )
    shares = {"mast-0": (0.3, 100), "mast-1": (0.0, 0)}
    pts.plot_telescope_structure(geometry, tmp_test_directory / "shares", shares)
    assert list(Path(tmp_test_directory).glob("shares*.png"))
