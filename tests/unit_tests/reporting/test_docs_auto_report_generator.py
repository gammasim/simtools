from pathlib import Path

import pytest

ROTATION = "telescope.camera.pixels.rotation"


@pytest.fixture
def generator(make_generator):
    return make_generator


@pytest.fixture
def populated(report_repository, place_telescope):
    """Repository with LSTN-01, LSTN-02 (design LSTN-design) and calibration devices."""
    for version in ("7.0.0", "8.0.0"):
        report_repository.set_release(version, {"model_update": "full_update"})
        report_repository.set_record(
            version,
            "LSTN-design",
            ROTATION,
            {"value": 1.0, "unit": "deg"},
        )
        for element in ("LSTN-01", "LSTN-02"):
            place_telescope(element, 10.0, version=version)
            report_repository.set_record(
                version,
                element,
                ROTATION,
                {"value": 1.0, "unit": "deg"},
                owner="LSTN-design",
                design="LSTN-design",
            )
        report_repository.set_record(
            version,
            "OBS-North",
            "array.layout",
            {
                "value": [
                    {"name": "hyper_array", "elements": ["LSTN-01", "LSTN-02"]},
                    {"name": "small", "elements": ["LSTN-01"]},
                ]
            },
        )
        report_repository.set_record(
            version, "ILLN-design", "light_source.position", {"value": 1.0, "unit": "m"}
        )
        report_repository.set_record(
            version,
            "ILLN-01",
            "light_source.position",
            {"value": 1.0, "unit": "m"},
            owner="ILLN-design",
            design="ILLN-design",
        )
    return report_repository


def test_single_telescope_combination(generator):
    combinations = list(generator()._generate_array_element_report_combinations())

    assert combinations == [("8.0.0", "LSTN-01", "North")]


def test_array_element_combinations_of_all_versions_and_telescopes(generator, populated):
    combinations = list(
        generator(
            all_model_versions=True, all_telescopes=True
        )._generate_array_element_report_combinations()
    )

    assert ("7.0.0", "LSTN-design", "North") in combinations
    assert ("8.0.0", "LSTN-02", "North") in combinations
    assert all(site == "North" for _, _, site in combinations)
    assert not any(telescope == "ILLN-01" for _, telescope, _ in combinations)


def test_array_element_combinations_of_all_sites_split_two_site_designs(generator, populated):
    populated.set_record("8.0.0", "MSTx-FlashCam", ROTATION, {"value": 1.0, "unit": "deg"})

    combinations = list(
        generator(all_sites=True, all_telescopes=True)._generate_array_element_report_combinations()
    )

    assert ("8.0.0", "MSTx-FlashCam", "North") in combinations
    assert ("8.0.0", "MSTx-FlashCam", "South") in combinations
    assert ("8.0.0", "LSTN-01", "South") not in combinations


def test_add_design_models_to_telescopes(generator, populated):
    assert generator()._add_design_models_to_telescopes("8.0.0", ["LSTN-01"]) == [
        "LSTN-01",
        "LSTN-design",
    ]
    assert generator()._add_design_models_to_telescopes("8.0.0", ["LSTN-design"]) == ["LSTN-design"]


def test_filter_telescopes_by_site(generator):
    assert generator()._filter_telescopes_by_site(
        ["LSTN-01", "LSTS-01", "MSTx-FlashCam"], {"South"}
    ) == ["LSTS-01", "MSTx-FlashCam"]


def test_auto_generate_array_element_reports(generator, populated):
    report_generator = generator(all_telescopes=True)

    report_generator.auto_generate_array_element_reports()

    output = Path(report_generator.output_path) / "8.0.0"
    assert (output / "LSTN-01.md").is_file()
    assert (output / "LSTN-design.md").is_file()


def test_auto_generate_array_element_reports_of_observatory(generator, populated):
    report_generator = generator(observatory=True)

    report_generator.auto_generate_array_element_reports()

    assert (Path(report_generator.output_path) / "8.0.0" / "OBS-North.md").is_file()


def test_observatory_combinations(generator):
    assert list(generator()._generate_observatory_report_combinations()) == [("North", "8.0.0")]
    combinations = list(
        generator(
            all_sites=True, all_model_versions=True
        )._generate_observatory_report_combinations()
    )
    assert {("North", "8.0.0"), ("South", "8.0.0")} <= set(combinations)


def test_auto_generate_observatory_reports_set_observatory_flag(generator, populated):
    report_generator = generator(all_model_versions=True)

    report_generator.auto_generate_observatory_reports()

    assert report_generator.args["observatory"] is True
    assert (Path(report_generator.output_path) / "7.0.0" / "OBS-North.md").is_file()
    assert (Path(report_generator.output_path) / "8.0.0" / "OBS-North.md").is_file()


def test_parameter_combinations_for_single_telescope(generator):
    combinations = list(generator()._generate_parameter_report_combinations())

    assert combinations == [("LSTN-01", "North")]


def test_parameter_combinations_of_two_site_telescope(generator):
    combinations = list(
        generator(telescope="MSTx-FlashCam")._generate_parameter_report_combinations()
    )

    assert combinations == [("MSTx-FlashCam", "North"), ("MSTx-FlashCam", "South")]


def test_parameter_combinations_of_all_telescopes_use_hyper_array(generator, populated):
    report_generator = generator(all_telescopes=True)

    combinations = set(report_generator._generate_parameter_report_combinations())

    assert combinations == {
        ("LSTN-01", "North"),
        ("LSTN-02", "North"),
        ("LSTN-design", "North"),
    }
    assert report_generator._get_telescopes_from_layout("North") == {
        "LSTN-01",
        "LSTN-02",
        "LSTN-design",
    }
    assert generator()._get_telescopes_from_layout("North") == {"LSTN-01"}


def test_auto_generate_parameter_reports(generator, populated):
    report_generator = generator(all_telescopes=True)

    report_generator.auto_generate_parameter_reports()

    output = Path(report_generator.output_path)
    assert (output / "LSTN-01.md").is_file()
    assert (output / "ILLN-design.md").is_file()


def test_auto_generate_parameter_reports_of_single_telescope(generator, populated):
    report_generator = generator()

    report_generator.auto_generate_parameter_reports()

    output = Path(report_generator.output_path)
    assert (output / "LSTN-01.md").is_file()
    assert not (output / "ILLN-design.md").exists()


def test_process_calibration_devices_without_devices_writes_nothing(generator, populated):
    report_generator = generator()

    report_generator._process_calibration_devices_for_version("9.0.0")

    assert not (Path(report_generator.output_path) / "ILLN-01.md").exists()


def test_valid_sites_of_telescope(generator):
    assert generator()._get_valid_sites_for_telescope("LSTN-01") == ["North"]
    assert generator()._get_valid_sites_for_telescope("MSTx-FlashCam") == ["North", "South"]


def test_auto_generate_simulation_configuration_reports(generator):
    report_generator = generator()

    report_generator.auto_generate_simulation_configuration_reports()

    config = Path(report_generator.output_path) / "8.0.0" / "configuration_sim_telarray.md"
    assert config.is_file()


def test_auto_generate_simulation_configuration_reports_of_all_versions(generator, populated):
    report_generator = generator(all_model_versions=True)

    report_generator.auto_generate_simulation_configuration_reports()

    for version in ("7.0.0", "8.0.0"):
        assert (
            Path(report_generator.output_path) / version / "configuration_sim_telarray.md"
        ).is_file()


def test_auto_generate_calibration_reports(generator, populated):
    report_generator = generator(all_model_versions=True)

    report_generator.auto_generate_calibration_reports()

    for version in ("7.0.0", "8.0.0"):
        assert (Path(report_generator.output_path) / version / "ILLN-01.md").is_file()
        assert (Path(report_generator.output_path) / version / "ILLN-design.md").is_file()
