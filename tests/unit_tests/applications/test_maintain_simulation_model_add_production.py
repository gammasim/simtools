from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.applications import maintain_simulation_model_add_production as application


def _context(mocker, args):
    context = SimpleNamespace(args=args, logger=mocker.Mock())
    mocker.patch(
        "simtools.application.definition.ApplicationDefinition.start", return_value=context
    )
    return context


def _args(**overrides):
    args = {
        "model_version": ["8.0.0"],
        "simulation_models_path": "/models",
        "setting_repository_path": None,
        "setting_workflows_git_tag": None,
        "initialize_from": None,
        "initialize_update_type": "patch_update",
        "check": False,
        "ignore_existing_parameter_version": False,
    }
    args.update(overrides)
    return args


def test_main_builds_production(mocker, tmp_test_directory):
    _context(mocker, _args(setting_repository_path=Path(tmp_test_directory)))
    build = mocker.patch.object(application.production_builder, "build_production")

    application.main()

    build.assert_called_once_with(
        Path("/models"),
        "8.0.0",
        setting_repository_path=Path(tmp_test_directory),
        setting_workflows_git_tag=None,
        ignore_existing=False,
    )


def test_main_passes_git_tag_and_ignore_flag(mocker):
    _context(
        mocker,
        _args(setting_workflows_git_tag="tag-1", ignore_existing_parameter_version=True),
    )
    build = mocker.patch.object(application.production_builder, "build_production")

    application.main()

    assert build.call_args.kwargs == {
        "setting_repository_path": None,
        "setting_workflows_git_tag": "tag-1",
        "ignore_existing": True,
    }


def test_main_initializes_production_and_exits(mocker):
    _context(
        mocker,
        _args(model_version="8.0.1", initialize_from="8.0.0", initialize_update_type="full_update"),
    )
    initialize = mocker.patch.object(application.production_builder, "initialize_production")
    build = mocker.patch.object(application.production_builder, "build_production")

    application.main()

    initialize.assert_called_once_with(Path("/models"), "8.0.1", "8.0.0", "full_update")
    build.assert_not_called()


def test_main_checks_production(mocker):
    _context(mocker, _args(check=True))
    check = mocker.patch.object(application.production_builder, "check_production")
    build = mocker.patch.object(application.production_builder, "build_production")

    application.main()

    check.assert_called_once_with(Path("/models"), "8.0.0")
    build.assert_not_called()


@pytest.mark.parametrize(
    ("model_version", "message"),
    [
        (["8.0.0", "8.0.1"], "Exactly one --model_version"),
        (None, "--model_version is required"),
    ],
)
def test_main_requires_one_model_version(mocker, model_version, message):
    _context(mocker, _args(model_version=model_version))

    with pytest.raises(ValueError, match=message):
        application.main()


def test_argument_parser_accepts_check_and_setting_path():
    parser = application.APPLICATION.build_parser()
    args = parser.parse_args(
        [
            "--model_version",
            "8.0.0",
            "--simulation_models_path",
            "/models",
            "--setting_repository_path",
            "/setting",
            "--check",
        ]
    )
    assert args.check is True
    assert args.setting_repository_path == Path("/setting")
    assert args.initialize_update_type == "patch_update"
