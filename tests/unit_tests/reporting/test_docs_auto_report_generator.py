from pathlib import Path

import pytest

from simtools.reporting.docs_auto_report_generator import ReportGenerator


def _args(**overrides):
    args = {
        "model_version": "8.0.0",
        "site": "North",
        "telescope": "LSTN-01",
        "simulation_software": "sim_telarray",
        "all_model_versions": False,
        "all_sites": False,
        "all_telescopes": False,
        "observatory": False,
    }
    args.update(overrides)
    return args


@pytest.fixture
def generator(model_repository, run_context, tmp_test_directory):
    def _make(output="reports", **overrides):
        return ReportGenerator(
            _args(**overrides),
            Path(tmp_test_directory) / output,
            model_reader=model_repository,
            context=run_context,
        )

    return _make


def test_single_telescope_combination(generator):
    combinations = list(generator()._generate_array_element_report_combinations())

    assert combinations == [("8.0.0", "LSTN-01", "North")]


def test_parameter_combinations_for_single_telescope(generator):
    combinations = list(generator()._generate_parameter_report_combinations())

    assert combinations == [("LSTN-01", "North")]


def test_auto_generate_simulation_configuration_reports(generator):
    report_generator = generator()

    report_generator.auto_generate_simulation_configuration_reports()

    config = Path(report_generator.output_path) / "8.0.0" / "configuration_sim_telarray.md"
    assert config.is_file()
