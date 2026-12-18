from pathlib import Path

import pytest

from simtools.model_repository.repository import ModelRepositoryError
from simtools.reporting.docs_read_parameters import ReadParameters


def _reader(model_repository, run_context, output_path, **args):
    arguments = {"model_version": "8.0.0", "simulation_software": "sim_telarray"}
    arguments.update(args)
    return ReadParameters(
        arguments, output_path, model_reader=model_repository, context=run_context
    )


@pytest.fixture
def report_path(tmp_test_directory):
    return Path(tmp_test_directory) / "reports" / "8.0.0"


def test_format_parameter_value_scalars_and_lists(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    assert reader._format_parameter_value("p", {"value": 2.5, "unit": "cm"}) == "2.5 cm"
    assert reader._format_parameter_value("p", 3) == "3"
    assert reader._format_parameter_value("p", {"value": [1, 2, 3], "unit": "m"}) == (
        "1 m, 2 m, 3 m"
    )
    assert reader._format_parameter_value("p", {"value": [5.0] * 6, "unit": "m"}) == ("all: 5.0 m")


def test_format_parameter_value_links_lists_of_dicts(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    value = reader._format_parameter_value("array.layout", [{"name": "a", "elements": ["LSTN-01"]}])

    assert value == "[View Array Layouts](#array-layouts)"


def test_parameter_reference_link(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path, telescope="LSTN-01")

    link = reader._parameter_reference_link("telescope.camera.rotation")

    assert link == (
        '<a href="../../parameters/LSTN-01.html#telescope-camera-rotation">'
        "telescope.camera.rotation</a>"
    )


def test_is_markdown_link(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    assert reader.is_markdown_link("[a](b)")
    assert not reader.is_markdown_link("plain text")


def test_report_base_version(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    assert reader._report_base_version({"model_update": "full_update"}) is None
    assert (
        reader._report_base_version(
            {"model_update": "patch_update", "model_version_history": ["7.0.0", "7.0.1"]}
        )
        == "7.0.1"
    )


def test_model_version_rejects_list(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    with pytest.raises(ValueError, match="Only one model version"):
        reader.model_version = ["8.0.0", "7.0.0"]


ROTATION = "telescope.camera.rotation"
ANGLES = "telescope.camera.window.filter.incidence_angle"
PIXEL_TYPES = "telescope.camera.pixel.geometry"
POSITION = "telescope.position"


def _ground_position(x):
    return {
        "authoritative": "ground",
        "ground": {
            "frame": "ground",
            "x": {"unit": "m", "value": x},
            "y": {"unit": "m", "value": 2.0},
            "z": {"unit": "m", "value": 3.0},
        },
    }


LAYOUT = "array.layout"
TRIGGERS = "array.trigger.configuration"
PIXEL_ROWS = [{"pixel": 0, "kind": "a"}, {"pixel": 1, "kind": "b"}]


def _angle_table(make_ecsv, fraction):
    return {
        "angles.ecsv": make_ecsv(
            {"incidence_angle": ("deg", [0.0, 10.0, 20.0]), "fraction": (None, fraction)}
        )
    }


@pytest.fixture
def repository(report_repository, make_ecsv):
    """Repository with two versions of LSTN-design/LSTN-01 and a patch release 8.0.0."""
    for version, rotation, rotation_version, fraction in (
        ("7.0.0", 0.0, "1.0.0", [1.0, 0.9, 0.8]),
        ("8.0.0", 90.0, "2.0.0", [1.0, 0.95, 0.85]),
    ):
        assets = _angle_table(make_ecsv, fraction)
        for element in ("LSTN-design", "LSTN-01"):
            report_repository.set_record(
                version,
                element,
                ROTATION,
                {"value": rotation, "unit": "deg"},
                rotation_version,
                owner="LSTN-design",
            )
            report_repository.set_record(
                version,
                element,
                ANGLES,
                {"table": "angles.ecsv"},
                "1.0.0" if version == "7.0.0" else "1.1.0",
                owner="LSTN-design",
                assets=assets,
            )
        report_repository.set_record(version, "LSTN-design", PIXEL_TYPES, PIXEL_ROWS)
        report_repository.set_record(
            version, "LSTN-01", PIXEL_TYPES, PIXEL_ROWS, owner="LSTN-design"
        )
        report_repository.set_record(
            version, "LSTN-01", POSITION, _ground_position(1.0), design="LSTN-design"
        )
        report_repository.set_record(
            version,
            "LSTN-01",
            "telescope.camera.pixel.fake_list",
            {"value": [5.0] * 6, "unit": "m"},
        )
        report_repository.set_release(
            version, {"model_update": "patch_update", "model_version_history": ["6.0.0"]}
        )
    return report_repository


def test_array_element_report_of_specific_element(make_reader, repository):
    reader = make_reader()

    reader.produce_array_element_report()

    text = (Path(reader.output_path) / "LSTN-01.md").read_text(encoding="utf-8")
    assert "based on the design model [LSTN-design](LSTN-design.md)" in text
    assert "Telescope structure" not in text
    assert "Parameters specific to LSTN-01" in text
    assert "## Positions" in text
    assert "telescope.camera.pixel.fake_list</a>***" in text
    assert "all: 5.0 m" in text
    assert "***90.0 deg***" not in text
    assert "Pixel Types" not in text


def test_array_element_report_of_design_lists_all_parameters(make_reader, repository):
    reader = make_reader(telescope="LSTN-design")

    reader.produce_array_element_report()

    text = (Path(reader.output_path) / "LSTN-design.md").read_text(encoding="utf-8")
    assert "based on the design model" not in text
    assert "Parameters specific to" not in text
    assert "90.0 deg" in text
    assert "## Geometry" in text
    assert "| pixel | kind |" in text
    assert "angles.ecsv" in text
    assert (Path(reader.output_path) / "_data_files" / "angles.md").is_file()


def test_array_element_report_of_patch_version_is_a_delta_report(make_reader, repository):
    repository.set_release(
        "8.0.0", {"model_update": "patch_update", "model_version_history": ["7.0.0"]}
    )
    reader = make_reader()

    reader.produce_array_element_report()

    text = (Path(reader.output_path) / "LSTN-01.md").read_text(encoding="utf-8")
    assert "relative to **7.0.0**" in text
    assert "telescope.camera.rotation" in text
    assert "Telescope structure" not in text


def test_array_element_report_of_full_update_lists_inherited_parameters(make_reader, repository):
    repository.set_release("8.0.0", {"model_update": "full_update"})
    reader = make_reader()

    reader.produce_array_element_report()

    text = (Path(reader.output_path) / "LSTN-01.md").read_text(encoding="utf-8")
    assert "Parameters specific to" not in text
    assert "relative to" not in text
    assert "Telescope structure plot unavailable" in text
    assert "## Geometry" in text


def test_array_element_report_of_design_without_site_letter_uses_given_site(
    make_reader, repository
):
    for version in ("7.0.0", "8.0.0"):
        repository.set_record(version, "MSTx-FlashCam", ROTATION, {"value": 0.0, "unit": "deg"})
    repository.set_release("8.0.0", {"model_update": "full_update"})

    def site_of(_model_version, element):
        raise ModelRepositoryError(f"cannot determine the site of telescope {element}")

    repository.site_of = site_of
    reader = make_reader(telescope="MSTx-FlashCam", site="South")

    reader.produce_array_element_report()

    assert (Path(reader.output_path) / "MSTx-FlashCam.md").is_file()


def test_report_base_version_falls_back_to_previous_patch(make_reader, repository):
    reader = make_reader(model_version="8.0.1")

    assert reader._report_base_version({}) == "8.0.0"
    assert make_reader(model_version="8.0.0")._report_base_version({}) is None


def test_model_parameter_reports_compare_versions(make_reader, repository):
    reader = make_reader()

    reader.produce_model_parameter_reports()

    text = (Path(reader.output_path) / "LSTN-01.md").read_text(encoding="utf-8")
    assert "Design model: LSTN-design." in text
    assert "## telescope.position" in text
    assert "## telescope.camera.pixel.fake_list" in text
    assert "### Types" not in text


def test_model_parameter_reports_of_design_elements(make_reader, repository):
    reader = make_reader(telescope="LSTN-design")

    reader.produce_model_parameter_reports()

    text = (Path(reader.output_path) / "LSTN-design.md").read_text(encoding="utf-8")
    assert "| 2.0.0 | 8.0.0 | 90.0 deg |" in text
    assert "| 1.0.0 | 7.0.0 | 0.0 deg |" in text
    assert "### Geometry" in text
    assert "| pixel | kind |" in text
    assert "The latest parameter version is plotted below." in text


def test_model_parameter_reports_without_parameters_write_nothing(make_reader, repository):
    reader = make_reader(telescope="SSTS-design", site="South")

    reader.produce_model_parameter_reports()

    assert not (Path(reader.output_path) / "SSTS-design.md").exists()


LAYOUTS = [
    {"name": "alpha", "elements": ["LSTN-02", "LSTN-01"]},
    {"name": "hyper_array", "elements": ["LSTN-01"]},
]
TRIGGER_CONFIGS = [
    {
        "name": "default",
        "multiplicity": {"value": 2, "unit": None},
        "width": {"value": 10.0, "unit": "ns"},
        "hard_stereo": {"value": True},
        "min_separation": {"value": 120.0, "unit": "m"},
    },
    {
        "name": "relaxed",
        "multiplicity": {"value": 3, "unit": None},
        "width": {"value": 12.0, "unit": "ns"},
        "hard_stereo": {"value": False},
    },
]


@pytest.fixture
def observatory(repository, make_ecsv):
    repository.set_record(
        "8.0.0", "LSTN-02", POSITION, _ground_position(40.0), design="LSTN-design"
    )
    for element in ("LSTN-01", "LSTN-02"):
        repository.set_record(
            "8.0.0",
            element,
            "telescope.optics.bounding_sphere",
            {"value": 12.5, "unit": "m"},
            owner="LSTN-design",
        )
    repository.set_record("8.0.0", "OBS-North", LAYOUT, {"value": LAYOUTS})
    repository.set_record("8.0.0", "OBS-North", TRIGGERS, {"value": TRIGGER_CONFIGS})
    repository.set_record(
        "8.0.0",
        "OBS-North",
        "array.fake_rows",
        {"value": [{"a": 1, "value": 2.0}, {"a": 2, "value": None}], "unit": "m"},
    )
    return repository


def test_observatory_report(make_reader, observatory):
    reader = make_reader(observatory=True)

    reader.produce_array_element_report()

    text = (Path(reader.output_path) / "OBS-North.md").read_text(encoding="utf-8")
    assert "# Observatory Parameters - North Site" in text
    assert "| array.layout | [View Array Layouts](#array-layouts) | 1.0.0 |" in text
    assert "| 2 | 10.0 ns | Yes | 120.0 m |" in text
    assert "| relaxed | 3 | 12.0 ns | No | - |" in text
    assert "## Array Layouts" in text
    assert "### alpha" in text
    assert "| [LSTN-01](LSTN-01.md) |" in text
    assert "## Fake Rows" in text
    assert "| 1 | 2.0 m |" in text


def test_observatory_report_without_site_table_warns(make_reader, observatory, caplog):
    reader = make_reader(observatory=True, model_version="9.0.0")

    reader.produce_observatory_report()

    assert "No observatory parameters found for site North" in caplog.text


def test_observatory_patch_report_is_a_delta_report(make_reader, observatory):
    observatory.set_release(
        "8.0.0", {"model_update": "patch_update", "model_version_history": ["7.0.0"]}
    )
    observatory.set_record("7.0.0", "OBS-North", LAYOUT, {"value": LAYOUTS[:1]})
    observatory.set_record("7.0.0", "OBS-North", "array.fake_rows", [{"a": 1}])
    reader = make_reader(observatory=True)

    reader.produce_observatory_report()

    text = (Path(reader.output_path) / "OBS-North.md").read_text(encoding="utf-8")
    assert "Observatory Parameters - North Site (delta report)" in text
    assert "array-layout" in text
    assert "| 1 rows | 2 rows |" in text
    assert "## Fake Rows" in text


def test_simulation_configuration_report_per_scope(make_reader, repository):
    repository.set_record(
        "8.0.0", "global", "software.sim_telarray.fake", {"value": 3.0, "unit": "m"}
    )
    repository.set_record(
        "8.0.0", "OBS-North", "software.sim_telarray.rows", [{"a": 1}], parameter_version="2.0.0"
    )
    repository.set_record("8.0.0", "LSTN-01", "software.sim_telarray.none", None)
    reader = make_reader()

    reader.produce_simulation_configuration_report()

    text = (Path(reader.output_path) / "configuration_sim_telarray.md").read_text(encoding="utf-8")
    assert "## global" in text
    assert "## [OBS-North](OBS-North.md)" in text
    assert "software.sim_telarray.fake" in text
    assert "3.0 m" in text
    assert "| a |" in text
    assert "software.sim_telarray.none" not in text


def test_simulation_configuration_report_of_unscoped_software(make_reader, repository):
    repository.set_record(
        "8.0.0", "global", "software.corsika.fake_rows", [{"a": 1}], parameter_version="2.0.0"
    )
    repository.set_record("8.0.0", "global", "software.corsika.iact_max_bunches", {"value": 800})
    reader = make_reader(simulation_software="corsika")

    reader.produce_simulation_configuration_report()

    text = (Path(reader.output_path) / "configuration_corsika.md").read_text(encoding="utf-8")
    assert "software.corsika.iact_max_bunches" in text
    assert "| a |" in text
    assert "## global" not in text


def test_write_to_file_wraps_long_descriptions(make_reader, repository, tmp_test_directory):
    reader = make_reader()
    target = Path(tmp_test_directory) / "table.md"

    with target.open("w", encoding="utf-8") as file:
        reader._write_to_file([("x", "p", "1.0.0", "v", "word " * 30)], file)

    assert "| p          | 1.0.0      | v " in target.read_text(encoding="utf-8")


def test_write_dict_table_ignores_empty_tables(make_reader, repository, tmp_test_directory):
    reader = make_reader()
    target = Path(tmp_test_directory) / "dict.md"

    with target.open("w", encoding="utf-8") as file:
        reader._write_dict_table("p.q", file, [], " ")
        reader._write_dict_table("p.q", file, [{"a": 1, "value": 2.0}], "m", heading_level=3)

    assert target.read_text(encoding="utf-8").startswith("\n### Q\n\n| a | value |")
    assert "| 1 | 2.0 m |" in target.read_text(encoding="utf-8")


PULSE = "light_source.emission.pulse_shape"
WINDOW = "telescope.camera.readout.window"


def _pulse_shape(shape, width):
    width_field = "width" if shape == "top_hat" else "sigma"
    return {
        "type": shape,
        width_field: {"value": width, "unit": "ns"},
        "decay_time": {"value": 2.0, "unit": "ns"},
    }


@pytest.fixture
def calibration(repository):
    for version, width, pulse_version in (("7.0.0", 1.0, "1.0.0"), ("8.0.0", 1.5, "2.0.0")):
        repository.set_record(
            version, "ILLN-design", PULSE, _pulse_shape("gaussian", width), pulse_version
        )
        repository.set_record(
            version,
            "ILLN-01",
            PULSE,
            _pulse_shape("gaussian", width),
            pulse_version,
            owner="ILLN-design",
            design="ILLN-design",
        )
        repository.set_record(
            version, "ILLN-01", "light_source.position", {"value": 1.0, "unit": "m"}
        )
        repository.set_record(version, "ILLN-01", "light_source.missing", None)
    return repository


def test_calibration_reports_include_designs(make_reader, calibration):
    reader = make_reader(site=None, telescope=None)

    reader.produce_calibration_reports()

    output = Path(reader.output_path)
    device = (output / "ILLN-01.md").read_text(encoding="utf-8")
    design = (output / "ILLN-design.md").read_text(encoding="utf-8")
    assert "The design model can be found here: [ILLN-design](ILLN-design.md)." in device
    assert "light_source.position" in device
    assert "The design model can be found here" not in design
    assert reader.site == "North"


def test_get_calibration_data_skips_empty_records_and_collects_tables(make_reader, calibration):
    reader = make_reader()
    records = {
        "light_source.empty": {"value": None, "parameter_version": "1.0.0", "owner": "ILLN-01"},
        PIXEL_TYPES: {"value": PIXEL_ROWS, "parameter_version": "1.0.0", "owner": "ILLN-design"},
        "light_source.position": {
            "value": {"value": 1.0, "unit": "m"},
            "parameter_version": "1.0.0",
            "owner": "ILLN-01",
        },
    }

    data, dict_tables = reader.get_calibration_data(records, "ILLN-01")

    assert [row[1].strip("*") for row in data] == ["light_source.position", PIXEL_TYPES]
    assert dict_tables == [(PIXEL_TYPES, PIXEL_ROWS, " ")]
    assert any(row[1] == "***light_source.position***" for row in data)


def test_calibration_device_parameter_reports_compare_versions(make_reader, calibration):
    reader = make_reader()

    reader.generate_model_parameter_reports_for_devices(["ILLN-01"])

    text = (Path(reader.output_path) / "ILLN-01.md").read_text(encoding="utf-8")
    assert "Design model: ILLN-design." in text
    assert "## light_source.position" in text
    assert reader.array_element == "ILLN-01"


def test_flasher_pulse_shape_section_plots_for_paired_telescope_design(
    make_reader, calibration, tmp_test_directory
):
    for version in ("7.0.0", "8.0.0"):
        calibration.set_record(
            version, "MSFx-FlashCam", PULSE, _pulse_shape("gaussian_exponential", 1.5), "2.0.0"
        )
        calibration.set_record(
            version, "MSTx-FlashCam", WINDOW, {"bins": {"value": 10}, "start": {"value": 1}}
        )
    reader = make_reader(telescope="MSFx-FlashCam", site="South")

    reader.produce_model_parameter_reports()

    text = (Path(reader.output_path) / "MSFx-FlashCam.md").read_text(encoding="utf-8")
    assert f"## {PULSE}" in text
    assert "interpreted as a 10-90 rise time" in text
    assert "Flasher pulse profile for Gauss-Exponential on MSTx-FlashCam" in text
