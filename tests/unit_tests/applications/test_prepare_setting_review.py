"""Tests for the prepare_setting_review application."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simtools.applications import prepare_setting_review

ACTIVITY = "5d1e7c52-6b7a-4c1e-9d55-7a1f0c2b9e01"
OTHER_ACTIVITY = "9a8b7c6d-1e2f-4a3b-8c4d-5e6f7a8b9c02"


def _args(tmp_test_directory, **overrides):
    args = {
        "setting_activity_id": [ACTIVITY, OTHER_ACTIVITY],
        "repository_path": Path(tmp_test_directory) / "parameter-setting",
        "review_directory": None,
        "simulation_models_path_for_review": None,
        "review_model_version": None,
        "info_file": None,
    }
    args.update(overrides)
    return args


def _review_module(mock_review):
    mock_review.collect_setting_results.return_value = [{"instrument": "LSTN-design"}]
    mock_review.write_review.return_value = {"summary": "REVIEW.md", "changes": "changes.yml"}
    mock_review.production_changes_yaml.return_value = "changes: {}\n"
    return mock_review


@patch("simtools.applications.prepare_setting_review.setting_review")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_default_review_directory(mock_start, mock_review, tmp_test_directory):
    mock_start.return_value = SimpleNamespace(args=_args(tmp_test_directory), logger=Mock())
    review = _review_module(mock_review)
    repository = Path(tmp_test_directory) / "parameter-setting"

    prepare_setting_review.main()

    review.collect_setting_results.assert_called_once_with(repository, [ACTIVITY, OTHER_ACTIVITY])
    review.write_review.assert_called_once_with(
        review.collect_setting_results.return_value, repository / "review" / ACTIVITY
    )
    review.update_production_info.assert_not_called()
    review.add_previous_values.assert_not_called()


@patch("simtools.applications.prepare_setting_review.setting_review")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_info_file_derives_models_and_version(mock_start, mock_review, tmp_test_directory):
    info_file = (
        Path(tmp_test_directory) / "simulation-models" / "productions" / "8.0.0" / "info.yml"
    )
    logger = Mock()
    mock_start.return_value = SimpleNamespace(
        args=_args(tmp_test_directory, info_file=info_file), logger=logger
    )
    review = _review_module(mock_review)
    review.update_production_info.return_value = ["LSTN-design min_photons: added"]

    prepare_setting_review.main()

    # info.yml lives in <models>/simulation-models/productions/<version>/
    review.add_previous_values.assert_called_once_with(
        review.collect_setting_results.return_value,
        Path(tmp_test_directory).resolve(),
        "8.0.0",
    )
    review.update_production_info.assert_called_once_with(
        info_file, review.production_changes.return_value
    )
    logger.info.assert_any_call("Updated %s:\n%s", info_file, "LSTN-design min_photons: added")


@patch("simtools.applications.prepare_setting_review.setting_review")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_previous_values_from_arguments(mock_start, mock_review, tmp_test_directory):
    models = Path(tmp_test_directory) / "models"
    mock_start.return_value = SimpleNamespace(
        args=_args(
            tmp_test_directory,
            simulation_models_path_for_review=models,
            review_model_version="7.0.1",
        ),
        logger=Mock(),
    )
    review = _review_module(mock_review)

    prepare_setting_review.main()

    review.add_previous_values.assert_called_once_with(
        review.collect_setting_results.return_value, models, "7.0.1"
    )
    review.update_production_info.assert_not_called()


@patch("simtools.applications.prepare_setting_review.setting_review")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_without_production_skips_previous_values(mock_start, mock_review, tmp_test_directory):
    logger = Mock()
    mock_start.return_value = SimpleNamespace(
        args=_args(tmp_test_directory, review_model_version="7.0.1"), logger=logger
    )
    review = _review_module(mock_review)

    prepare_setting_review.main()

    review.add_previous_values.assert_not_called()
    logger.info.assert_any_call("No production given; previous values are left empty.")
