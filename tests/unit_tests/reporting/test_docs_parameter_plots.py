from pathlib import Path

import numpy as np
import pytest

from simtools.reporting import docs_parameter_plots as plots
from simtools.reporting.docs_read_parameters import ReadParameters


@pytest.fixture
def reader(model_repository, run_context, tmp_test_directory):
    output_path = Path(tmp_test_directory) / "plots-report" / "8.0.0"
    return ReadParameters(
        {"telescope": "LSTN-01", "site": "North", "model_version": "8.0.0"},
        output_path,
        model_reader=model_repository,
        context=run_context,
    )


def test_scope_kwargs_and_version_key():
    assert plots.scope_kwargs("LSTN-01", None) == {"telescope": "LSTN-01"}
    assert plots.scope_kwargs(None, "North") == {"site": "North"}
    assert plots.scope_kwargs() == {}
    assert plots.version_key("8.0.0") > plots.version_key("7.10.0")


def test_parameter_plot_candidates_keep_latest_three_up_to_model_version():
    all_versions = {
        "6.0.0": {"p": {"parameter_version": "1.0.0"}},
        "7.0.0": {"p": {"parameter_version": "2.0.0"}},
        "7.0.1": {"p": {"parameter_version": "2.1.0"}},
        "8.0.0": {"p": {"parameter_version": "3.0.0"}},
    }

    candidates = plots._parameter_plot_candidates(all_versions, "p", "3.0.0", "7.0.1")

    # The three newest parameter versions; the current one maps to the requested model version.
    assert candidates == [("2.0.0", "7.0.0"), ("2.1.0", "7.0.1"), ("3.0.0", "7.0.1")]


def test_count_trigger_groups_per_pixel():
    counts = plots._count_trigger_groups_per_pixel(
        np.array([10, 11]),
        {"group_id": np.array([0, 1])},
        {"group_id": np.array([0, 0, 1]), "pixel_id": np.array([10, 11, 11])},
    )

    assert counts.tolist() == [1, 2]


@pytest.mark.parametrize(
    ("pixels", "match"),
    [
        ([1, 1], "must be unique"),
        ([10, 11], "unknown trigger group"),
    ],
)
def test_count_trigger_groups_per_pixel_rejects_inconsistent_tables(pixels, match):
    with pytest.raises(ValueError, match=match):
        plots._count_trigger_groups_per_pixel(
            np.array(pixels),
            {"group_id": np.array([0])},
            {"group_id": np.array([0, 5]), "pixel_id": np.array([10, 10])},
        )


def test_get_parameter_repository_url(reader):
    url = reader._get_parameter_repository_url(
        "telescope.optics.primary.reflectivity",
        "assets/x/mirror_reflectivity-1.0.0.ecsv",
        "LSTN-01",
    )

    assert url.endswith(
        "simulation-models/model_parameters/LSTN-01/telescope/optics/primary/reflectivity/"
        "mirror_reflectivity-1.0.0.ecsv"
    )


def test_convert_to_md_requires_exported_file(reader):
    with pytest.raises(FileNotFoundError, match="Data file not found"):
        reader._convert_to_md("p", "1.0.0", Path(reader.output_path) / "missing.ecsv")


def test_plot_camera_trigger_membership_skips_without_site(
    model_repository, run_context, tmp_test_directory
):
    assert (
        plots._plot_camera_trigger_membership(
            tmp_test_directory, "LSTN-01", None, "8.0.0", model_repository, run_context
        )
        == []
    )


def test_generate_plots_without_parameter_version_returns_empty(reader):
    assert reader._generate_plots("telescope.optics.primary.reflectivity", None, "x", ".") == []
