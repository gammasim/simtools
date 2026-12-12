#!/usr/bin/python3

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from astropy import units as u
from astropy.table import Table

from simtools.constants import TEST_RESOURCES_GENERATED
from simtools.model import model_parameter
from simtools.reporting import docs_parameter_plots
from simtools.visualization import plot_tables


@mock.patch("simtools.visualization.plot_tables.visualize")
@mock.patch("simtools.visualization.plot_tables.read_table_data")
def test_plot(mock_read_table_data, mock_visualize, run_context):
    config = {
        "tables": [
            {
                "label": "test_table",
                "file_name": "test_file",
                "type": "csv",
                "column_x": "x",
                "column_y": "y",
            }
        ]
    }
    output_file = "output.png"
    mock_data = {"test_table": "mock_data"}
    mock_read_table_data.return_value = mock_data
    mock_fig = mock.MagicMock()
    mock_visualize.plot_1d.return_value = mock_fig

    plot_tables.plot(config, output_file, context=run_context)

    mock_read_table_data.assert_called_once_with(config, None, table_reader=None)
    mock_visualize.plot_1d.assert_called_once_with(mock_data, **config)
    mock_visualize.save_figure.assert_called_once_with(
        mock_fig, output_file, close=True, context=run_context, metadata=None
    )


@mock.patch("simtools.visualization.plot_tables.visualize")
@mock.patch("simtools.visualization.plot_tables.read_table_data")
def test_plot_passes_metadata_to_save_figure(mock_read_table_data, mock_visualize, run_context):
    config = {"tables": []}
    metadata = {"ctao": {"product": {"format": "png"}}}
    mock_read_table_data.return_value = {}
    mock_visualize.plot_1d.return_value = mock.MagicMock()

    plot_tables.plot(config, "output.png", context=run_context, metadata=metadata)

    assert mock_visualize.save_figure.call_args.kwargs["metadata"] == metadata


def test_select_values_from_table_accepts_unitless_schema_value_for_unit_column():
    table = Table({"altitude": [15.0, 30.0] * u.km, "extinction": [0.1, 0.2]})

    selected = plot_tables._select_values_from_table(table, "altitude", 30.0)

    assert len(selected) == 1
    assert selected["altitude"].unit == u.km
    np.testing.assert_allclose(selected["altitude"][0], 30.0)


def test_read_ecsv_table_data_from_file(tmp_test_directory):
    source = Path(tmp_test_directory) / "spectrum.ecsv"
    Table({"amplitude": [1.0, 2.0, 3.0], "response": [0.1, 0.2, 0.3]}).write(
        source, format="ascii.ecsv"
    )
    config = {
        "tables": [
            {
                "label": "test_table",
                "file_name": source.name,
                "parameter": "pm_photoelectron_spectrum",
                "column_x": "amplitude",
                "column_y": "response",
            },
        ]
    }

    result = plot_tables.read_table_data(config, source.parent)

    assert len(result["test_table"]) == 3
    assert result["test_table"].dtype.names == ("amplitude", "response")


def test_read_non_ecsv_table_data_from_file_raises():
    config = {
        "tables": [
            {
                "label": "test_table",
                "file_name": "spe_LST_2022-04-27_AP2.0e-4.dat",
                "column_x": "amplitude",
                "column_y": "response",
            },
        ]
    }

    with pytest.raises(ValueError, match="ECSV"):
        plot_tables.read_table_data(config, Path(TEST_RESOURCES_GENERATED) / "model_parameters")


@mock.patch("simtools.visualization.plot_tables.legacy_data_handler.read_legacy_data_as_table")
def test_read_table_data_from_file(mock_read_legacy_data_as_table):
    config = {
        "tables": [
            {
                "label": "test_table",
                "file_name": "test_file",
                "type": "legacy_csv",
                "column_x": "x",
                "column_y": "y",
            },
        ]
    }
    mock_table = Table({"x": [1.0], "y": [2.0]})
    mock_read_legacy_data_as_table.return_value = mock_table

    result = plot_tables.read_table_data(config, None)

    mock_read_legacy_data_as_table.assert_called_once_with("test_file", "legacy_csv")
    assert result["test_table"].dtype.names == ("x", "y")
    assert result["test_table"][0].tolist() == (1.0, 2.0)


def test_read_table_data_no_table_data_defined():
    config = {"tables": [{"label": "test_table", "column_x": "x", "column_y": "y"}]}

    with pytest.raises(ValueError, match=r"No table data defined in configuration."):
        plot_tables.read_table_data(config)


def test_read_table_and_normalize(tmp_test_directory):
    test_file = Path(tmp_test_directory) / "single_pe.csv"
    test_file.write_text("amplitude,response\n0.0,1.0\n1.0,2.0\n", encoding="utf-8")
    config = {
        "tables": [
            {
                "file_name": test_file.name,
                "type": "legacy_lst_single_pe",
                "label": "test_table",
                "column_x": "amplitude",
                "column_y": "response",
                "normalize_y": True,
            }
        ]
    }
    data = plot_tables.read_table_data(config, tmp_test_directory)
    assert isinstance(data, dict)
    assert data["test_table"]["response"].tolist() == pytest.approx([0.5, 1.0])


def test_figure_cache_key_tracks_rendered_data_config_and_output_settings(run_context):
    plot_config = {
        "title": "Reflectivity",
        "xtitle": "Wavelength [nm]",
        "tables": [{"model_version": "7.0.0", "label": "Mirror", "column_y": "y"}],
    }
    data = {"Mirror": [(300.0, 0.91), (400.0, 0.87)]}
    context_dpi_120 = run_context.replace(args={"figure_dpi": 120})

    initial_key = docs_parameter_plots._get_figure_cache_key(plot_config, data, context_dpi_120)
    same_render_from_another_version = {
        **plot_config,
        "tables": [{**plot_config["tables"][0], "model_version": "8.0.0"}],
    }
    assert (
        docs_parameter_plots._get_figure_cache_key(
            same_render_from_another_version, data, context_dpi_120
        )
        == initial_key
    )

    changed_data = {"Mirror": [(300.0, 0.91), (400.0, 0.86)]}
    assert (
        docs_parameter_plots._get_figure_cache_key(plot_config, changed_data, context_dpi_120)
        != initial_key
    )
    changed_config = {**plot_config, "xtitle": "Wavelength [angstrom]"}
    assert (
        docs_parameter_plots._get_figure_cache_key(changed_config, data, context_dpi_120)
        != initial_key
    )

    context_dpi_240 = run_context.replace(args={"figure_dpi": 240})
    assert (
        docs_parameter_plots._get_figure_cache_key(plot_config, data, context_dpi_240)
        != initial_key
    )


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        (["duplicate_label"], "duplicate_label (1)"),
        (["duplicate_label", "duplicate_label (1)", "duplicate_label (2)"], "duplicate_label (3)"),
    ],
)
def test_get_plotting_label_duplicates(existing, expected):
    config = {"label": "duplicate_label", "column_x": "x", "column_y": "y"}
    data = dict.fromkeys(existing, "data")
    assert plot_tables._get_plotting_label(config, data) == expected


def test_documented_library_plot_example(tmp_test_directory):
    data_path = Path(tmp_test_directory)
    Table({"wavelength": [300.0, 400.0], "efficiency": [0.2, 0.8]}).write(
        data_path / "response.ecsv", format="ascii.ecsv"
    )
    config = {
        "type": "example_response",
        "title": "Detector response",
        "xtitle": "Wavelength [nm]",
        "ytitle": "Response",
        "tables": [
            {
                "file_name": "response.ecsv",
                "label": "Response",
                "column_x": "wavelength",
                "column_y": "efficiency",
            }
        ],
    }
    output_file = data_path / "response.png"

    result = plot_tables.plot(config, output_file, data_path=data_path)

    assert result == output_file
    assert output_file.exists()


@pytest.mark.parametrize(
    ("parameter", "site", "telescope", "plot_type", "output_path", "expected"),
    [
        (
            "telescope.camera.pixels.layout",
            "North",
            "LSTN-01",
            "typeA",
            None,
            Path("telescope_camera_pixels_layout_North_LSTN-01_typeA.pdf"),
        ),
        (
            "telescope.camera.pixels.layout",
            "North",
            None,
            "telescope.camera.pixels.layout",
            "plots",
            Path("plots") / "telescope_camera_pixels_layout_North.pdf",
        ),
    ],
)
def test_generate_output_file_name(parameter, site, telescope, plot_type, output_path, expected):
    result = plot_tables._generate_output_file_name(
        parameter=parameter,
        site=site,
        telescope=telescope,
        plot_type=plot_type,
        output_path=output_path,
    )
    assert result == expected


def test_generate_plot_configurations_none_without_plot_configuration(
    model_repository, run_context
):
    result = plot_tables.generate_plot_configurations(
        parameter="telescope.position",
        site="North",
        telescope="LSTN-01",
        output_path=None,
        plot_type="all",
        table_reader=model_parameter.table_reader(model_repository, context=run_context),
        model_version="8.0.0",
    )

    assert result is None


def test_generate_plot_configurations_unknown_plot_type_returns_none(
    model_repository, run_context, tmp_test_directory
):
    result = plot_tables.generate_plot_configurations(
        parameter="conditions.atmosphere.profile",
        site="North",
        telescope=None,
        output_path=tmp_test_directory,
        plot_type="no_such_plot",
        table_reader=model_parameter.table_reader(model_repository, context=run_context),
        model_version="8.0.0",
    )

    assert result is None


def test_generate_plot_configurations_reads_nested_tables_by_field(tmp_test_directory):
    requested = []

    def table_reader(table_config):
        requested.append(table_config)
        return Table({"time": [0.0, 1.0], "amplitude": [0.0, 1.0]})

    plot_configs, output_files = plot_tables.generate_plot_configurations(
        parameter="telescope.camera.trigger.pixel_signal",
        site="North",
        telescope="LSTN-01",
        output_path=tmp_test_directory,
        plot_type="discriminator_pulse_shape",
        table_reader=table_reader,
        model_version="8.0.0",
    )

    assert requested == [
        {
            "parameter": "telescope.camera.trigger.pixel_signal",
            "field": "pulse_shape.table",
            "site": "North",
            "telescope": "LSTN-01",
            "model_version": "8.0.0",
        }
    ]
    assert [config["type"] for config in plot_configs] == ["discriminator_pulse_shape"]
    assert plot_configs[0]["tables"][0]["field"] == "pulse_shape.table"
    assert output_files == [
        Path(tmp_test_directory)
        / "telescope_camera_trigger_pixel_signal_North_LSTN-01_discriminator_pulse_shape.pdf"
    ]
