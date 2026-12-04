"""Tests for the DC-flasher science-test plots."""

from pathlib import Path

import numpy as np

from simtools.visualization.plot_flasher_dc import plot_response


def _pixels(count=20):
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.cos(angle), np.sin(angle)


def test_plot_response_writes_one_row_per_rate(tmp_test_directory):
    pixel_x, pixel_y = _pixels()
    active = np.ones(len(pixel_x), dtype=bool)
    active[0] = False
    rng = np.random.default_rng(1)
    responses = [(1.5, 1.0 + 0.01 * rng.standard_normal(len(pixel_x))), (3.0, np.ones(20))]
    output_file = Path(tmp_test_directory) / "flasher_dc.pdf"

    plot_response(responses, pixel_x, pixel_y, active, "MSTS-04", output_file)

    assert output_file.is_file()
    assert output_file.stat().st_size > 0


def test_plot_response_handles_constant_response(tmp_test_directory):
    pixel_x, pixel_y = _pixels()
    active = np.ones(len(pixel_x), dtype=bool)
    output_file = Path(tmp_test_directory) / "constant.pdf"

    plot_response([(3.0, np.ones(len(pixel_x)))], pixel_x, pixel_y, active, "MSTS-04", output_file)

    assert output_file.is_file()
