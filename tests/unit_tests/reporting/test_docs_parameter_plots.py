import io
import logging
from pathlib import Path

import numpy as np
import pytest

from simtools.model import model_parameter
from simtools.reporting import docs_parameter_plots as plots
from simtools.reporting import model_listing as ml
from simtools.reporting.docs_read_parameters import ReadParameters
from simtools.visualization import plot_tables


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


ANGLES = "telescope.camera.window.filter.incidence_angle"


@pytest.fixture
def angle_repository(report_repository, make_ecsv):
    """Repository with three versions of a table parameter of the LSTN-design."""
    for model_version, parameter_version, fraction in (
        ("6.0.0", "1.0.0", [1.0, 0.8, 0.6]),
        ("7.0.0", "1.1.0", [1.0, 0.9, 0.7]),
        ("8.0.0", "2.0.0", [1.0, 0.95, 0.85]),
    ):
        assets = {
            "angles.ecsv": make_ecsv(
                {"incidence_angle": ("deg", [0.0, 10.0, 20.0]), "fraction": (None, fraction)}
            )
        }
        for element in ("LSTN-design", "LSTN-01"):
            report_repository.set_record(
                model_version,
                element,
                ANGLES,
                {"table": "angles.ecsv"},
                parameter_version,
                owner="LSTN-design",
                assets=assets,
            )
        report_repository.set_record(
            model_version, "LSTN-01", "telescope.x", None, design="LSTN-design"
        )
    return report_repository


def test_plot_parameter_tables_overlays_earlier_versions(angle_repository, make_reader):
    reader = make_reader()
    output = Path(reader.output_path) / "plots"
    output.mkdir(parents=True)

    names = reader._plot_parameter_tables(
        ANGLES, "2.0.0", output, telescope="LSTN-01", site="North", model_version="8.0.0"
    )

    assert len(names) == 1
    assert names[0].startswith("parameter_plot_")
    assert (output / f"{names[0]}.png").is_file()
    again = reader._plot_parameter_tables(
        ANGLES, "2.0.0", output, telescope="LSTN-01", site="North", model_version="8.0.0"
    )
    assert again == names


def test_plot_parameter_tables_without_plot_configuration_returns_empty(
    angle_repository, make_reader
):
    reader = make_reader()

    assert (
        reader._plot_parameter_tables("telescope.no.plot", "1.0.0", Path(reader.output_path)) == []
    )


def test_compatible_versions_require_single_table_and_model_version(angle_repository, make_reader):
    reader = make_reader()
    config = {"tables": [{}, {}]}

    assert (
        reader._get_compatible_parameter_plot_versions(
            ANGLES, "2.0.0", config, {"a": 1}, "North", "LSTN-design", "8.0.0", "."
        )
        == []
    )
    assert (
        reader._get_compatible_parameter_plot_versions(
            ANGLES, "2.0.0", {"tables": [{}]}, {"a": 1}, "North", None, "8.0.0", "."
        )
        == []
    )


def test_plot_element_of_design_and_individual_telescopes(angle_repository, make_reader):
    reader = make_reader()

    assert reader._plot_element("8.0.0") == "LSTN-design"
    assert reader._plot_element("8.0.0", "LSTN-design") == "LSTN-design"
    assert reader._plot_element("8.0.0", "LSTN-01") == "LSTN-design"
    assert make_reader(telescope=None)._plot_element("8.0.0") is None


def test_read_parameter_plot_version_of_equivalent_table(
    angle_repository, make_reader, run_context
):
    configs, _ = plot_tables.generate_plot_configurations(
        parameter=ANGLES,
        site="North",
        telescope="LSTN-design",
        output_path=".",
        plot_type="all",
        table_reader=model_parameter.table_reader(angle_repository, context=run_context),
        model_version="8.0.0",
    )
    config = configs[0]
    signature = plots._plot_signature(config)

    same = plots._read_parameter_plot_version(
        ANGLES,
        "2.0.0",
        "2.0.0",
        "8.0.0",
        config,
        "current",
        signature,
        "North",
        "LSTN-design",
        ".",
        angle_repository,
        run_context,
    )
    earlier = plots._read_parameter_plot_version(
        ANGLES,
        "2.0.0",
        "1.1.0",
        "7.0.0",
        config,
        "current",
        signature,
        "North",
        "LSTN-design",
        ".",
        angle_repository,
        run_context,
    )
    unknown = plots._read_parameter_plot_version(
        "telescope.no.plot",
        "2.0.0",
        "1.1.0",
        "7.0.0",
        config,
        "current",
        signature,
        "North",
        "LSTN-design",
        ".",
        angle_repository,
        run_context,
    )

    assert same == "current"
    assert len(earlier) == 1
    assert unknown is None


def test_plot_signature_ignores_labels_and_table_selection():
    config = {"type": "a", "label": "x", "title": "t", "tables": [{"parameter": "p", "label": "y"}]}

    assert plots._plot_signature(config) == ({"type": "a", "title": "t"}, [{"parameter": "p"}])


def test_overlay_plot_data_labels_series_with_parameter_version():
    assert plots._overlay_plot_data({"a": [1], "b": [2]}, "1.0.0") == {
        "a (1.0.0)": [1],
        "b (1.0.0)": [2],
    }


def test_table_axis_units_of_readable_and_unreadable_tables(angle_repository, run_context):
    config = {
        "parameter": ANGLES,
        "column_x": "incidence_angle",
        "column_y": "fraction",
        "site": "North",
        "telescope": "LSTN-design",
        "model_version": "8.0.0",
    }

    assert plots._table_axis_units(config, angle_repository, run_context) == ("deg", "")
    assert (
        plots._table_axis_units({**config, "column_y": "missing"}, angle_repository, run_context)
        is None
    )


def test_matching_version_plot_config_requires_equal_axis_units(angle_repository, run_context):
    table = {
        "parameter": ANGLES,
        "column_x": "incidence_angle",
        "column_y": "fraction",
        "site": "North",
        "telescope": "LSTN-design",
        "model_version": "8.0.0",
    }
    config = {"type": "x", "tables": [table]}
    signature = plots._plot_signature(config)

    assert (
        plots._matching_version_plot_config(
            [config], signature, table, angle_repository, run_context
        )
        is config
    )
    assert (
        plots._matching_version_plot_config(
            [{"type": "other", "tables": [table]}], signature, table, angle_repository, run_context
        )
        is None
    )
    assert (
        plots._matching_version_plot_config(
            [{"type": "x", "tables": [{**table, "column_y": "missing"}]}],
            signature,
            table,
            angle_repository,
            run_context,
        )
        is None
    )


def test_plot_camera_trigger_membership_writes_figure(
    camera_repository, run_context, tmp_test_directory
):
    names = plots._plot_camera_trigger_membership(
        tmp_test_directory, "LSTN-01", "North", "8.0.0", camera_repository, run_context
    )

    assert len(names) == 1
    assert names[0].startswith("camera_trigger_membership_LSTN-01_")
    assert (Path(tmp_test_directory) / f"{names[0]}.png").is_file()
    assert (
        plots._plot_camera_trigger_membership(
            tmp_test_directory, "LSTN-01", "North", "8.0.0", camera_repository, run_context
        )
        == names
    )


def test_plot_camera_trigger_membership_without_camera_tables(
    report_repository, run_context, tmp_test_directory
):
    assert (
        plots._plot_camera_trigger_membership(
            tmp_test_directory, "LSTN-01", "North", "8.0.0", report_repository, run_context
        )
        == []
    )


@pytest.mark.parametrize(
    ("pixels", "groups", "members", "match"),
    [
        ([0, 1], {"group_id": [0]}, {"group_id": [0]}, "missing required column pixel_id"),
        ([0, 1], {"group_id": [0, 0]}, {"group_id": [0], "pixel_id": [0]}, "group IDs must be"),
        ([0, 1], {"group_id": []}, {"group_id": [], "pixel_id": []}, "no trigger groups"),
        ([0, 1], {"group_id": [0]}, {"group_id": [0], "pixel_id": [7]}, "is not in the camera"),
        ([0, 1], {"group_id": [0, 1]}, {"group_id": [0], "pixel_id": [0]}, "have no members"),
    ],
)
def test_count_trigger_groups_per_pixel_rejects_invalid_tables(pixels, groups, members, match):
    with pytest.raises(ValueError, match=match):
        plots._count_trigger_groups_per_pixel(np.array(pixels), groups, members)


def test_generate_plots_of_camera_and_trigger_parameters(
    camera_repository, make_reader, tmp_test_directory
):
    reader = make_reader()
    output = Path(tmp_test_directory) / "figures"
    output.mkdir()

    layout = reader._generate_plots(ml.CAMERA_PIXEL_LAYOUT, "1.0.0", "x", output)
    trigger = reader._generate_plots(ml.CAMERA_TRIGGER_GROUPS, "1.0.0", "x", output)
    members = reader._generate_plots(ml.CAMERA_TRIGGER_MEMBERS, "1.0.0", "x", output)

    assert layout[0].startswith("camera_pixel_layout_")
    assert trigger[0].startswith("camera_trigger_membership_")
    assert members == trigger


def test_generate_plots_of_mirrors(make_reader, tmp_test_directory):
    reader = make_reader()
    output = Path(tmp_test_directory) / "figures"
    output.mkdir()
    segmentation = output / "segmentation.dat"
    segmentation.write_text("# Ring segmentation\nring 6 100.0 200.0 0 0.0\n", encoding="utf-8")

    mirror_plots = reader._generate_plots(ml.PRIMARY_SEGMENTATION, "1.0.0", segmentation, output)

    assert mirror_plots[0].startswith("mirror_config_")


def test_convert_to_md_links_plots_and_repository(make_reader, tmp_test_directory):
    reader = make_reader()
    table = Path(tmp_test_directory) / "table.ecsv"
    table.write_text("# header\nvalue\n1\n", encoding="utf-8")

    link = reader._convert_to_md("p.q", "1.0.0", table, owner="LSTN-design")

    assert link == "_data_files/table.md"
    text = (Path(reader.output_path) / "_data_files" / "table.md").read_text(encoding="utf-8")
    assert text.startswith("# table\n")
    assert "model_parameters/LSTN-design/p/q/table.ecsv" in text
    assert "The first 30 lines of the file are" in text


def test_write_file_flag_section_links_latest_plot(
    angle_repository, make_reader, tmp_test_directory
):
    reader = make_reader()
    comparison = {
        ANGLES: [
            {"parameter_version": "1.1.0", "model_version": "7.0.0"},
            {"parameter_version": "2.0.0", "model_version": "8.0.0, 7.0.0"},
        ]
    }
    angle_repository.set_record(
        "8.0.0",
        "LSTN-01",
        ANGLES,
        {"table": "angles.ecsv"},
        "2.0.0",
        assets={"angles.ecsv": angle_repository.bundle("8.0.0", "LSTN-01").table_text(ANGLES)},
    )
    output = io.StringIO()

    reader._write_file_flag_section(output, ANGLES, comparison)

    assert "The latest parameter version is plotted below." in output.getvalue()
    assert ".png)" in output.getvalue()


def test_write_file_flag_section_skips_inherited_or_outdated_parameters(
    angle_repository, make_reader
):
    reader = make_reader()
    output = io.StringIO()

    reader._write_file_flag_section(
        output, ANGLES, {ANGLES: [{"parameter_version": "2.0.0", "model_version": "8.0.0"}]}
    )

    assert output.getvalue() == ""


def test_write_file_flag_section_without_plot_configuration_logs(
    report_repository, make_reader, caplog
):
    caplog.set_level(logging.INFO)
    reader = make_reader()
    report_repository.set_record(
        "8.0.0",
        "LSTN-01",
        "telescope.no.plot",
        {"table": "t.ecsv"},
        "1.0.0",
        assets={
            "t.ecsv": "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: a, datatype: int64}\na\n1\n"
        },
    )
    output = io.StringIO()

    reader._write_file_flag_section(
        output,
        "telescope.no.plot",
        {"telescope.no.plot": [{"parameter_version": "1.0.0", "model_version": "8.0.0"}]},
    )

    assert output.getvalue() == ""
    assert "No plot configuration or generated image found" in caplog.text


def test_write_array_layouts_section_links_resolved_figures(
    report_repository, place_telescope, make_reader, caplog
):
    place_telescope("LSTN-01", 10.0)
    report_repository.set_record(
        "8.0.0",
        "OBS-North",
        "array.layout",
        {"value": [{"name": "alpha", "elements": ["LSTN-01"]}]},
    )
    reader = make_reader()
    output = io.StringIO()

    reader._write_array_layouts_section(output, [])
    reader._write_array_layouts_section(
        output,
        [{"name": "alpha", "elements": ["LSTN-01"]}, {"name": "beta", "elements": ["LSTN-01"]}],
    )

    text = output.getvalue()
    assert "### alpha" in text
    assert "| [LSTN-01](LSTN-01.md) |" in text
    assert "![alpha Layout](/_images/" in text
    assert "No resolved array layout for beta" in caplog.text


def test_records_by_version_passes_site_for_design_elements(monkeypatch):
    calls = []
    monkeypatch.setattr(plots.ml, "versions_with_element", lambda reader, element: ["8.0.0"])
    monkeypatch.setattr(
        plots.ml,
        "resolved_parameters",
        lambda reader, version, element, site=None: calls.append((version, element, site)) or {},
    )

    plots._records_by_version(object(), "MSTx-NectarCam", "North")

    assert calls == [("8.0.0", "MSTx-NectarCam", "North")]
