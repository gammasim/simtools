import hashlib
import io
import logging
import re
from pathlib import Path

import pytest
from astropy import units as u
from astropy.table import Table

from simtools.model.telescope_model import TelescopeModel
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


def test_plot_camera_config_writes_layout_figure(
    camera_repository, run_context, tmp_test_directory
):
    names = model_figures.plot_camera_config(
        "1.0.0", tmp_test_directory, "LSTN-01", "North", "8.0.0", camera_repository, run_context
    )

    assert len(names) == 1
    assert names[0].startswith("camera_pixel_layout_")
    assert (Path(tmp_test_directory) / f"{names[0]}.png").is_file()
    again = model_figures.plot_camera_config(
        "1.0.0", tmp_test_directory, "LSTN-01", "North", "8.0.0", camera_repository, run_context
    )
    assert again == names


def _mirror_list_file(directory, header=None):
    table = Table(
        {
            "mirror_x": [-100.0, 100.0, 0.0] * u.cm,
            "mirror_y": [0.0, 0.0, 173.2] * u.cm,
            "mirror_diameter": [120.0, 120.0, 120.0] * u.cm,
            "focal_length": [1500.0, 1500.0, 1500.0] * u.cm,
            "shape_type": [1.0, 1.0, 1.0],
            "mirror_z": [0.0, 0.0, 0.0] * u.cm,
            "mirror_panel_id": [1, 2, 3],
        }
    )
    if header:
        table.meta["context_from_sim_telarray"] = header
    path = Path(directory) / "mirrors.ecsv"
    table.write(path, format="ascii.ecsv")
    return path


def test_plot_nsb_altitude_correction(tmp_test_directory, run_context, make_ecsv):
    table = Path(tmp_test_directory) / "nsb.ecsv"
    table.write_text(
        make_ecsv(
            {
                "wavelength": ("nm", [300.0, 400.0, 300.0]),
                "altitude": ("km", [2.0, 2.0, 4.0]),
                "extinction": (None, [0.9, 0.8, 0.7]),
            }
        ),
        encoding="utf-8",
    )

    names = model_figures.plot_nsb_altitude_correction(table, tmp_test_directory, run_context)

    assert names[0].startswith("nsb_altitude_correction_")
    assert (Path(tmp_test_directory) / f"{names[0]}.png").is_file()
    assert model_figures.plot_nsb_altitude_correction(table, tmp_test_directory, run_context) == (
        names
    )


def test_plot_mirror_config_of_mirror_list(run_context, tmp_test_directory):
    mirror_file = _mirror_list_file(tmp_test_directory)

    names = model_figures.plot_mirror_config(
        ml.MIRROR_LIST,
        "1.0.0",
        mirror_file,
        tmp_test_directory,
        "MSTN-01",
        "North",
        "8.0.0",
        run_context,
    )

    assert names[0].startswith("mirror_config_")
    assert (Path(tmp_test_directory) / f"{names[0]}.png").is_file()


def test_plot_mirror_config_of_segmentation_file(run_context, tmp_test_directory):
    segmentation = Path(tmp_test_directory) / "segmentation.dat"
    segmentation.write_text("# Ring segmentation\nring 6 100.0 200.0 0 0.0\n", encoding="utf-8")

    names = model_figures.plot_mirror_config(
        ml.PRIMARY_SEGMENTATION,
        "1.0.0",
        segmentation,
        tmp_test_directory,
        "LSTN-01",
        "North",
        "8.0.0",
        run_context,
    )

    assert (Path(tmp_test_directory) / f"{names[0]}.png").is_file()


def test_mirror_plot_render_data_uses_header_statistics(tmp_test_directory):
    header = "Rmax = 3.5\nTotal mirror surface area: 12.25"
    mirror_file = _mirror_list_file(tmp_test_directory, header)

    data = model_figures._mirror_plot_render_data(mirror_file, ml.MIRROR_LIST, "MSTN-01")

    assert data["is_mst"]
    assert data["panel_ids"] == [1, 2, 3]
    assert "Max radius: 3.50 m" in data["statistics"]
    assert "Total surface area: 12.25" in data["statistics"]


def test_mirror_plot_render_data_computes_missing_statistics(tmp_test_directory):
    mirror_file = _mirror_list_file(tmp_test_directory)

    data = model_figures._mirror_plot_render_data(mirror_file, ml.MIRROR_LIST, None)

    assert not data["is_mst"]
    assert "Number of mirrors: 3" in data["statistics"]
    assert "Max radius: 1.73 m" in data["statistics"]


def test_mirror_plot_render_data_of_other_parameters_is_file_digest(tmp_test_directory):
    path = Path(tmp_test_directory) / "segmentation.dat"
    path.write_bytes(b"ring 1 2 3 4 5\n")

    digest = model_figures._mirror_plot_render_data(path, ml.PRIMARY_SEGMENTATION, "LSTN-01")

    assert digest == hashlib.sha256(b"ring 1 2 3 4 5\n").hexdigest()


def _single_mirror_telescope(repository, make_ecsv):
    facets = make_ecsv(
        {
            "mirror_x": ("cm", [-100.0, 100.0, 0.0]),
            "mirror_y": ("cm", [0.0, 0.0, 173.2]),
            "mirror_diameter": ("cm", [120.0, 120.0, 120.0]),
            "focal_length": ("cm", [2800.0, 2800.0, 2800.0]),
            "shape_type": (None, [1.0, 1.0, 1.0]),
            "mirror_z": ("cm", [0.0, 0.0, 0.0]),
            "mirror_panel_id": (None, [1, 2, 3]),
        }
    )
    records = {
        "telescope.optics.type": ({"selected": "single_mirror"}, None),
        "telescope.optics.focal_surface": ({"focal_length": {"value": 28.0, "unit": "m"}}, None),
        "telescope.optics.primary.segmented.dish": (
            {
                "shape": "spherical",
                "shape_length": {"value": 56.0, "unit": "m"},
                "vertex_offset": {"value": 0.0, "unit": "m"},
            },
            None,
        ),
        "telescope.optics.primary.segmented.facets": ({"table": "facets.ecsv"}, facets),
        "telescope.camera.body": (
            {
                "shape": {"type": "circle"},
                "diameter": {"value": 2.0, "unit": "m"},
                "depth": {"value": 0.5, "unit": "m"},
            },
            None,
        ),
    }
    for element in ("LSTN-design", "LSTN-01"):
        for path, (value, table) in records.items():
            repository.set_record(
                "8.0.0",
                element,
                path,
                value,
                owner="LSTN-design",
                assets={"facets.ecsv": table} if table else None,
            )


def _telescope_model(repository, run_context, tmp_test_directory):
    return TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version="8.0.0",
        label="reports",
        model_reader=repository,
        model_directory=Path(tmp_test_directory) / "model",
        context=run_context,
    )


def test_write_telescope_structure_figure_links_image(
    report_repository, make_ecsv, run_context, tmp_test_directory
):
    _single_mirror_telescope(report_repository, make_ecsv)
    telescope = _telescope_model(report_repository, run_context, tmp_test_directory)
    output = io.StringIO()

    model_figures.write_telescope_structure_figure(
        output, telescope, logging.getLogger(), context=run_context
    )

    match = re.search(r"!\[Telescope structure for LSTN-01\.\]\((.+\.png)\)", output.getvalue())
    assert match is not None
    assert Path(match.group(1)).is_file()


def test_write_telescope_structure_figure_reports_missing_inputs(
    report_repository, run_context, tmp_test_directory, caplog
):
    telescope = _telescope_model(report_repository, run_context, tmp_test_directory)
    output = io.StringIO()

    model_figures.write_telescope_structure_figure(
        output, telescope, logging.getLogger(), context=run_context
    )

    assert "**Telescope structure plot unavailable:**" in output.getvalue()
    assert "Telescope structure plot unavailable for LSTN-01" in caplog.text


def _flasher_repository(repository, shape, width=1.5, parameter_version="2.0.0"):
    node = {
        "type": shape,
        "width": {"value": width, "unit": "ns"},
        "exponential_decay": {"value": 2.0, "unit": "ns"},
    }
    repository.set_record("8.0.0", "MSFx-FlashCam", ml.FLASHER_PULSE_SHAPE, node, parameter_version)
    repository.set_record(
        "8.0.0", "MSTx-FlashCam", ml.CAMERA_READOUT_WINDOW, {"bins": {"value": 10}}
    )
    return repository


def _flasher_output(repository, run_context, version="2.0.0", site="South"):
    output = io.StringIO()
    model_figures.write_flasher_pulse_shape_plots(
        output,
        [{"model_version": "8.0.0", "parameter_version": version}],
        repository,
        site,
        "MSFx-FlashCam",
        run_context,
    )
    return output.getvalue()


def test_flasher_pulse_plot_of_analytic_profile(report_repository, run_context):
    _flasher_repository(report_repository, "gauss")

    text = _flasher_output(report_repository, run_context)

    assert "normalized analytic pulse profile" in text
    assert "Flasher pulse profile for Gauss on MSTx-FlashCam" in text


def test_flasher_pulse_plot_of_gauss_exponential_uses_simtel_table(report_repository, run_context):
    _flasher_repository(report_repository, "gauss_exponential")

    text = _flasher_output(report_repository, run_context)

    assert "interpreted as a 10-90 rise time" in text
    assert "Gauss-Exponential on MSTx-FlashCam" in text


@pytest.mark.parametrize(
    ("shape", "width", "version"),
    [
        ("gauss", 1.5, "1.0.0"),  # parameter version does not match
        ("unknown", 1.5, "2.0.0"),  # unsupported shape
        ("gauss", 0.0, "2.0.0"),  # no width
    ],
)
def test_flasher_pulse_plot_skips_unsupported_records(
    report_repository, run_context, shape, width, version
):
    _flasher_repository(report_repository, shape, width)

    assert _flasher_output(report_repository, run_context, version) == ""


def test_flasher_pulse_plot_of_exponential_needs_only_decay(report_repository, run_context):
    _flasher_repository(report_repository, "gauss")
    report_repository.set_record(
        "8.0.0",
        "MSFx-FlashCam",
        ml.FLASHER_PULSE_SHAPE,
        {"type": "exponential", "exponential_decay": {"value": 2.0, "unit": "ns"}},
        "2.0.0",
    )

    text = _flasher_output(report_repository, run_context)

    assert "Exponential on MSTx-FlashCam" in text


def test_generate_pulse_samples_rejects_profile_without_finite_width():
    with pytest.raises(ValueError, match="has no finite-width profile"):
        model_figures._generate_pulse_samples("Exponential", 0.0, 0.0, 10)


def test_flasher_caption_of_gauss_exponential_mentions_rise_time():
    assert "10-90 rise time" in model_figures._flasher_caption("Gauss-Exponential")
    assert "analytic pulse profile" in model_figures._flasher_caption("Gauss")


def test_readout_bins_of_missing_record():
    assert model_figures._readout_bins(None) is None
    assert model_figures._readout_bins({"value": {"bins": {"value": 7}}}) == 7
