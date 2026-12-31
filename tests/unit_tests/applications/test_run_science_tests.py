import sys

import pytest

from simtools.applications import run_science_tests

RELEASE_DIR = "release_dir"
CONTEXT_FILE = "context_file"
RELEASE_PATH = "release/science_tests"
BASELINE_VERSION_KEY = "baseline_version"
MODEL_REVISION_KEY = "simulation_models_git_revision"
APPLICATION_START = "simtools.application.definition.ApplicationDefinition.start"
PARSED_BASELINE_VERSION = "v0.37.0"
PARSED_MODEL_REVISION = "v0.19.0"
SETUP_KEY = "setup"


def test_main_forwards_optional_context(mocker):
    args = {
        RELEASE_DIR: RELEASE_PATH,
        CONTEXT_FILE: None,
    }
    mocker.patch(
        APPLICATION_START,
        return_value=mocker.Mock(args=args),
    )
    run_release = mocker.patch.object(run_science_tests, "run_release")

    run_science_tests.main()

    assert run_release.call_args.args == (RELEASE_PATH,)
    assert run_release.call_args.kwargs[CONTEXT_FILE] is None


def test_parser_allows_setup_release_settings(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_science_tests.py",
            "--release_dir",
            RELEASE_PATH,
            "--setup",
            "--baseline_version",
            PARSED_BASELINE_VERSION,
            "--simulation_models_git_revision",
            PARSED_MODEL_REVISION,
        ],
    )

    args = run_science_tests.APPLICATION._parse()

    assert args[CONTEXT_FILE] is None
    assert args[SETUP_KEY] is True
    assert args[BASELINE_VERSION_KEY] == PARSED_BASELINE_VERSION
    assert args[MODEL_REVISION_KEY] == PARSED_MODEL_REVISION


def test_parser_accepts_run_label(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_science_tests.py", "--release_dir", RELEASE_PATH, "--run_label", "non-linear"],
    )
    assert run_science_tests.APPLICATION._parse()["run_label"] == "non-linear"


def test_setup_forwards_release_settings(mocker):
    args = {
        RELEASE_DIR: RELEASE_PATH,
        SETUP_KEY: True,
        BASELINE_VERSION_KEY: "v0.38.0",
        MODEL_REVISION_KEY: "v0.18.0",
    }
    mocker.patch(
        APPLICATION_START,
        return_value=mocker.Mock(args=args),
    )
    setup = mocker.patch.object(run_science_tests, "setup_release")
    run_science_tests.main()
    setup.assert_called_once_with(
        args[RELEASE_DIR],
        template_dir=None,
        context_file=None,
        baseline_version=args[BASELINE_VERSION_KEY],
        simulation_models_git_revision=args[MODEL_REVISION_KEY],
    )


def test_parser_accepts_max_workers(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run_science_tests.py", "--release_dir", RELEASE_PATH, "--max_workers", "8"]
    )
    assert run_science_tests.APPLICATION._parse()["max_workers"] == 8


def test_max_workers_rejects_one_for_separate_intensities(capsys):
    import argparse

    import pytest

    with pytest.raises(SystemExit, match="2"):
        run_science_tests._post_parse({"max_workers": 1}, {}, argparse.ArgumentParser())
    assert "must be at least 2" in capsys.readouterr().err


def test_resume_release_parser(monkeypatch, capsys):
    import pytest

    argv = ["run_science_tests.py", "--release_dir", RELEASE_PATH, "--resume_release"]
    monkeypatch.setattr(sys, "argv", argv)
    assert run_science_tests.APPLICATION._parse()["resume_release"]
    for args, message in (
        ([*argv, "--overwrite"], "cannot be combined"),
        (["run_science_tests.py", "--release_dir", " "], "non-empty path"),
    ):
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit, match="2"):
            run_science_tests.APPLICATION._parse()
        assert message in capsys.readouterr().err


def test_invalid_release_cli_diagnostic(monkeypatch, tmp_test_directory):
    import pytest

    argv = ["run_science_tests.py", "--release_dir", str(tmp_test_directory), "--dry_run"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="template"):
        run_science_tests.main()


@pytest.mark.parametrize(
    ("selected", "expected"),
    [(None, ["sim_telarray", "obdeect"]), ("obdeect", ["obdeect"])],
)
def test_main_runs_each_flavour(mocker, selected, expected):
    args = {RELEASE_DIR: RELEASE_PATH, "flavour": selected}
    mocker.patch(APPLICATION_START, return_value=mocker.Mock(args=args))
    mocker.patch.object(
        run_science_tests, "release_flavours", return_value=["sim_telarray", "obdeect"]
    )
    run_release = mocker.patch.object(
        run_science_tests, "run_release", side_effect=RuntimeError("failed")
    )

    with pytest.raises(SystemExit, match="obdeect: failed"):
        run_science_tests.main()

    assert [call.kwargs["flavour"] for call in run_release.call_args_list] == expected
