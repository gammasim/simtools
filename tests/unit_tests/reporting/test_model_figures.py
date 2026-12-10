from pathlib import Path

import pytest

from simtools.reporting import model_figures
from simtools.reporting import model_listing as ml


@pytest.mark.parametrize(
    ("shape", "width", "exp_decay", "expected"),
    [
        ("gauss", 2.0, 0.0, ("Gauss", 2.0, 0.0)),
        ("tophat", 3.0, 0.0, ("TopHat", 3.0, 0.0)),
        ("exponential", 0.0, 4.0, ("Exponential", 0.0, 4.0)),
        ("gaussian_exponential", 2.0, 4.0, ("Gauss-Exponential", 2.0, 4.0)),
    ],
)
def test_supported_flasher_shape_accepts_supported_profiles(shape, width, exp_decay, expected):
    assert model_figures._supported_flasher_shape(shape, width, exp_decay) == expected


@pytest.mark.parametrize(
    ("shape", "width", "exp_decay"),
    [
        ("gauss", 0.0, 0.0),  # zero width
        ("exponential", 0.0, 0.0),  # zero decay
        ("unknown_shape", 1.0, 1.0),
    ],
)
def test_supported_flasher_shape_rejects_invalid_profiles(shape, width, exp_decay):
    assert model_figures._supported_flasher_shape(shape, width, exp_decay) is None


def test_node_number():
    assert model_figures._node_number({"value": 2, "unit": "ns"}) == pytest.approx(2.0)
    assert model_figures._node_number(None) == pytest.approx(0.0)


def test_latest_model_version():
    assert model_figures._latest_model_version("6.0.0, 7.0.1, 7.0.0") == "7.0.1"


def test_is_design_for_site(model_repository):
    assert model_figures._is_design_for_site("LSTN-design", "North")
    assert not model_figures._is_design_for_site("LSTN-design", "South")
    assert not model_figures._is_design_for_site("LSTN-01", "North")


def test_write_flasher_pulse_shape_plots_skips_absent_pulse(
    model_repository, run_context, tmp_test_directory
):
    file = Path(tmp_test_directory) / "flasher.md"
    with file.open("w", encoding="utf-8") as handle:
        model_figures.write_flasher_pulse_shape_plots(
            handle,
            [{"model_version": "8.0.0", "parameter_version": "1.0.0"}],
            model_repository,
            "North",
            "ILLN-01",
            run_context,
        )

    assert file.read_text(encoding="utf-8") == ""


def test_plot_camera_config_skips_without_parameter_version(model_repository, run_context):
    assert (
        model_figures.plot_camera_config(
            None, ".", "LSTN-01", "North", "8.0.0", model_repository, context=run_context
        )
        == []
    )


def test_plot_mirror_config_skips_without_parameter_version(run_context, tmp_test_directory):
    assert (
        model_figures.plot_mirror_config(
            ml.MIRROR_LIST, None, "x", tmp_test_directory, "LSTN-01", "North", "8.0.0", run_context
        )
        == []
    )
