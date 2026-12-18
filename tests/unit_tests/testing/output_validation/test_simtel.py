"""Tests for sim_telarray output validators."""

from pathlib import Path

import pytest

from simtools.testing.output_validation import simtel


def test_compare_config_files_ignores_simtools_assignments(tmp_test_directory, mocker):
    """Ignore simtools-specific assignments when comparing configurations."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    reference_file.write_text("simtools_version = 1\nparameter = 1\n", encoding="utf-8")
    output_file.write_text("simtools_version = 2\nparameter = 1\n", encoding="utf-8")
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())

    assert simtel.compare_config_files(reference_file, output_file)


def test_simtel_output_validator_builds_expected_output(mocker):
    """Translate event expectations to the sim_telarray assertion format."""
    check = mocker.patch.object(
        simtel.assertions, "check_output_from_sim_telarray", return_value=True
    )

    simtel.validate_output(
        Path("output.simtel.zst"),
        {"event_type": "shower", "event": {"pe_sum": {"range": [20, 1000]}}},
    )

    check.assert_called_once_with(
        Path("output.simtel.zst"),
        {
            "expected_sim_telarray_output": {
                "event_type": "shower",
                "pe_sum": [20, 1000],
            }
        },
    )


def test_simtel_output_validator_includes_metadata_and_reports_failure(mocker):
    """Include metadata expectations and report failed sim_telarray checks."""
    check = mocker.patch.object(
        simtel.assertions, "check_output_from_sim_telarray", return_value=False
    )
    rule = {
        "event": {"pe_sum": {"range": [20, 1000]}},
        "metadata": {"run_number": 1},
    }

    with pytest.raises(AssertionError, match="failed sim_telarray validation"):
        simtel.validate_output(Path("output.simtel.zst"), rule)

    check.assert_called_once_with(
        Path("output.simtel.zst"),
        {
            "expected_sim_telarray_output": {
                "event_type": "shower",
                "pe_sum": [20, 1000],
            },
            "expected_sim_telarray_metadata": {"run_number": 1},
        },
    )


def test_assignment_metadata_keys_returns_assign_parameters(mocker):
    """Select sim_telarray metadata parameters represented as assignments."""
    mocker.patch.object(
        simtel.sim_telarray_metadata,
        "get_meta_parameter_registry",
        return_value={
            "meta_parameters": {
                "assigned": {"mode": "assign"},
                "checked": {"mode": "validate"},
            }
        },
    )

    assert simtel._assignment_metadata_keys() == {"assigned"}


def test_split_lines_handles_comments_metaparameters_metadata_and_controls(mocker):
    """Classify sim_telarray configuration lines."""
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value={"meta_key"})

    parameters, controls = simtel._split_lines(
        [
            "",
            "% comment",
            "metaparam global set ignored = 1",
            "meta_key = 2",
            "parameter = 3",
            "control directive",
        ],
        "config.cfg",
    )

    assert parameters == {"parameter": "3"}
    assert controls == ["control directive"]


def test_simtel_config_validator_detects_assignment_difference(tmp_test_directory, mocker):
    """Detect differences in sim_telarray assignments."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    reference_file.write_text("parameter = 1\n", encoding="utf-8")
    output_file.write_text("parameter = 2\n", encoding="utf-8")
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())

    assert not simtel.compare_config_files(reference_file, output_file)


def test_compare_config_files_compares_element_of_model_file_names(tmp_test_directory, mocker):
    """Model file names are compared by element and extension, not by name or version."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    reference_file.write_text(
        "mirror_list = mirror_list-1.0.0-MSTx-FlashCam.dat\n"
        "camera_config_file = camera-MSTx-FlashCam.dat\n",
        encoding="utf-8",
    )
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())

    output_file.write_text(
        "mirror_list = optics_primary_segmented_mirror_panel-2.0.0-MSTx-FlashCam.dat\n"
        "camera_config_file = camera-MSTx-FlashCam.dat\n",
        encoding="utf-8",
    )
    assert simtel.compare_config_files(reference_file, output_file)

    for mirror_list, camera in (
        ("optics_primary_segmented_mirror_panel-1.0.0-MSTx-NectarCam.dat", "MSTx-FlashCam"),
        ("optics_primary_segmented_mirror_panel-1.0.0-MSTx-FlashCam.ecsv", "MSTx-FlashCam"),
        ("mirror_list-1.0.0-MSTx-FlashCam.dat", "MSTx-NectarCam"),
    ):
        output_file.write_text(
            f"mirror_list = {mirror_list}\ncamera_config_file = camera-{camera}.dat\n",
            encoding="utf-8",
        )
        assert not simtel.compare_config_files(reference_file, output_file)


def test_compare_config_files_ignores_listed_parameters(tmp_test_directory, mocker):
    """Ignore run-dependent parameters only when they are listed."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    reference_file.write_text("nightsky_background = all: 0.2\nparameter = 1\n", encoding="utf-8")
    output_file.write_text("nightsky_background = all: 0.3\nparameter = 1\n", encoding="utf-8")
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())

    assert not simtel.compare_config_files(reference_file, output_file)
    assert simtel.compare_config_files(
        reference_file, output_file, ignore_parameters=["nightsky_background"]
    )

    output_file.write_text("nightsky_background = all: 0.3\nparameter = 2\n", encoding="utf-8")
    assert not simtel.compare_config_files(
        reference_file, output_file, ignore_parameters=["nightsky_background"]
    )


def test_compare_config_files_compares_numbers_by_value(tmp_test_directory, mocker):
    """Numbers compare by value: int/float spelling, round-off and trailing list zeros."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    reference_file.write_text(
        "nsb_offaxis = 1.0 0.04478 7.844 2.0282 0.0\n"
        "telescope_transmission = 0.96 1 0.0368 6.795 0.45\n"
        "camera_config_name = LST\n",
        encoding="utf-8",
    )
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())

    output_file.write_text(
        "nsb_offaxis = 1 0.04478 7.843999999999999 2.0282 0\n"
        "telescope_transmission = 0.96 1.0 0.0368 6.795 0.45 0.0\n"
        "camera_config_name = LST\n",
        encoding="utf-8",
    )
    assert simtel.compare_config_files(reference_file, output_file)

    output_file.write_text(
        "nsb_offaxis = 1 0.04478 7.845 2.0282 0\n"
        "telescope_transmission = 0.96 1.0 0.0368 6.795 0.45 1.0\n"
        "camera_config_name = LST\n",
        encoding="utf-8",
    )
    assert not simtel.compare_config_files(reference_file, output_file)


def test_compare_config_files_ignores_tailcut_scale(tmp_test_directory, mocker):
    """The image-cleaning scale is not part of the model and is not compared."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    reference_file.write_text("tailcut_scale = 2.6\nparameter = 1\n", encoding="utf-8")
    output_file.write_text("parameter = 1\n", encoding="utf-8")
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())

    assert simtel.compare_config_files(reference_file, output_file)


def test_compare_config_files_accepts_one_sided_sim_telarray_defaults(tmp_test_directory, mocker):
    """A parameter on one side only compares equal when its value is the sim_telarray default."""
    reference_file = Path(tmp_test_directory) / "reference.cfg"
    output_file = Path(tmp_test_directory) / "output.cfg"
    mocker.patch.object(simtel, "_assignment_metadata_keys", return_value=set())
    mocker.patch.object(
        simtel.sim_telarray_registry,
        "default_values",
        return_value={"adjust_gain": 1.0, "dsum_prescale": [0, 0], "asum_shaping_file": "none"},
    )
    reference_file.write_text(
        "adjust_gain = 1.0\ndsum_prescale = 0 0\nasum_shaping_file = none\nparameter = 1\n",
        encoding="utf-8",
    )
    output_file.write_text("parameter = 1\n", encoding="utf-8")
    assert simtel.compare_config_files(reference_file, output_file)
    assert simtel.compare_config_files(output_file, reference_file)

    reference_file.write_text("adjust_gain = 2.0\nparameter = 1\n", encoding="utf-8")
    assert not simtel.compare_config_files(reference_file, output_file)

    reference_file.write_text("unknown_parameter = 0\nparameter = 1\n", encoding="utf-8")
    assert not simtel.compare_config_files(reference_file, output_file)
