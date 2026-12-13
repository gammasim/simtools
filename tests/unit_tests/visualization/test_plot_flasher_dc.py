"""Tests for the DC-flasher science-test plots."""

from pathlib import Path

import astropy.units as u
import numpy as np

from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.plot_flasher_dc import (
    _response_figure,
    plot_camera_response,
    plot_response,
)


def _pixels(count=20):
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.cos(angle), np.sin(angle)


def test_plot_response_writes_one_row_per_rate(tmp_test_directory):
    pixel_x, pixel_y = _pixels()
    active = np.ones(len(pixel_x), dtype=bool)
    active[0] = False
    disabled = np.zeros(len(pixel_x), dtype=bool)
    disabled[3] = True
    rng = np.random.default_rng(1)
    responses = [
        (1.5, 1.0 + 0.01 * rng.standard_normal(len(pixel_x)), disabled),
        (3.0, np.ones(20), np.zeros(20, dtype=bool)),
    ]
    output_file = Path(tmp_test_directory) / "flasher_dc.pdf"

    plot_camera_response(responses, pixel_x, pixel_y, active, "MSTS-04", output_file)

    assert output_file.is_file()
    assert output_file.stat().st_size > 0


def test_plot_response_handles_constant_response(tmp_test_directory):
    pixel_x, pixel_y = _pixels()
    active = np.ones(len(pixel_x), dtype=bool)
    output_file = Path(tmp_test_directory) / "constant.pdf"

    plot_camera_response(
        [(3.0, np.ones(len(pixel_x)), np.zeros(len(pixel_x), dtype=bool))],
        pixel_x,
        pixel_y,
        active,
        "MSTS-04",
        output_file,
    )

    assert output_file.is_file()


def test_plot_response_accepts_two_item_input(tmp_test_directory):
    pixel_x, pixel_y = _pixels(4)
    output_file = Path(tmp_test_directory) / "response.pdf"

    plot_response(
        [(1.0, np.ones(4))], pixel_x, pixel_y, np.ones(4, dtype=bool), "MSTS-04", output_file
    )

    assert output_file.stat().st_size > 0


def test_response_figure_rotates_coordinates_and_marks_disabled_pixels():
    active = np.array([True, True, False])
    disabled = np.array([True, False, True])

    figure = _response_figure(
        [(1.0, np.ones(3), disabled)],
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 2.0]),
        active,
        "MSTS-04",
        rotate_angle=30 * u.deg,
    )

    map_axis = figure.axes[0]
    plt.close(figure)
    np.testing.assert_allclose(map_axis.collections[0].get_offsets(), [[-np.sqrt(3), 1.0]])
    np.testing.assert_allclose(
        map_axis.collections[1].get_offsets(),
        [[-0.5, -np.sqrt(3) / 2], [-np.sqrt(3) / 2, 0.5]],
    )
    np.testing.assert_allclose(
        map_axis.collections[2].get_offsets(),
        [[-0.5, -np.sqrt(3) / 2], [-np.sqrt(3), 1.0]],
    )
    assert map_axis.get_legend().get_texts()[0].get_text() == "disabled (2)"
