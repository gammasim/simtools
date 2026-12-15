"""Tests for ci/companion_refs.py (loaded from its path; it is not part of the package)."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parents[3] / "ci" / "companion_refs.py"
PIP_PREFIX = [sys.executable, "-m", "pip", "install"]


def _load_module():
    spec = importlib.util.spec_from_file_location("companion_refs", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


companion_refs = _load_module()
SIMTOOLS_URL = companion_refs.repository_urls()["simtools"]
OBDEECT_URL = companion_refs.repository_urls()["obdeect"]


class FakeRun:
    """Stand-in for subprocess.run that records commands and answers git ls-remote."""

    def __init__(self, ls_remote_returncode=0, ls_remote_stderr=""):
        self.calls = []
        self.ls_remote_stdout = ""
        self.ls_remote_returncode = ls_remote_returncode
        self.ls_remote_stderr = ls_remote_stderr

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        if command[:2] == ["git", "ls-remote"]:
            return subprocess.CompletedProcess(
                command, self.ls_remote_returncode, self.ls_remote_stdout, self.ls_remote_stderr
            )
        if command[:2] == ["git", "clone"]:
            clone_root = Path(command[-1])
            (clone_root / "src" / "b_component").mkdir(parents=True)
            (clone_root / "src" / "a_component").mkdir(parents=True)
        return subprocess.CompletedProcess(command, 0, "", "")

    def ls_remote_calls(self):
        return [call for call in self.calls if call[:2] == ["git", "ls-remote"]]

    def pip_calls(self):
        return [call for call in self.calls if call[1:4] == ["-m", "pip", "install"]]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Remove all CI and companion variables so each test sets only what it needs."""
    names = [
        "COMPANION_BRANCH",
        "COMPANION_REFS",
        "CI_MERGE_REQUEST_SOURCE_BRANCH_NAME",
        "CI_COMMIT_BRANCH",
        "CI_COMMIT_TAG",
        "CI_DEFAULT_BRANCH",
        "GITHUB_HEAD_REF",
        "GITHUB_REF_NAME",
        "GITHUB_REF_TYPE",
        "GITHUB_ACTIONS",
        "GITHUB_ENV",
        "GITHUB_STEP_SUMMARY",
    ]
    names += [name for name in os.environ if name.startswith("COMPANION_")]
    for name in names:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_run(monkeypatch):
    recorder = FakeRun()
    monkeypatch.setattr(companion_refs.subprocess, "run", recorder)
    return recorder


# validate_ref


@pytest.mark.parametrize("value", ["main", "feature/x_1.2-3", "v1.2.3", "a" * 40])
def test_validate_ref_accepts_safe_names(value):
    assert companion_refs.validate_ref(value, "ref") == value


@pytest.mark.parametrize(
    "value",
    [
        "a b",
        "feat..x",
        "feat;rm",
        "feat@x",
        "",
        "x\n",
        "feature/",
        "/feature",
        "feat//x",
        "-feature",
        "feature.",
        "feat/.hidden",
        "feat.lock",
        "feat/x.lock/y",
    ],
)
def test_validate_ref_rejects_unsafe_names(value):
    with pytest.raises(ValueError, match="Invalid ref"):
        companion_refs.validate_ref(value, "ref")


# Precedence and exclusions in resolve_ref


def test_override_takes_precedence_over_companion_branch(monkeypatch, fake_run):
    monkeypatch.setenv("COMPANION_SIMTOOLS_REF", "v1.2.3")
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.resolve_ref("simtools", "main") == ("v1.2.3", "override")
    assert fake_run.ls_remote_calls() == []


def test_override_is_validated(monkeypatch, fake_run):
    monkeypatch.setenv("COMPANION_OBDEECT_REF", "bad ref")
    with pytest.raises(ValueError, match="Invalid override"):
        companion_refs.resolve_ref("obdeect", None)


def test_companion_branch_found(monkeypatch, fake_run):
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.resolve_ref("simtools", "main") == ("feature", "companion branch")
    assert fake_run.ls_remote_calls() == [
        ["git", "ls-remote", "--exit-code", "--heads", SIMTOOLS_URL, "refs/heads/feature"]
    ]


def test_companion_branch_missing_uses_default(monkeypatch, fake_run):
    fake_run.ls_remote_returncode = 2
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")


def test_ls_remote_error_warns_and_uses_default(monkeypatch, fake_run, capsys):
    fake_run.ls_remote_returncode = 128
    fake_run.ls_remote_stderr = "fatal: unable to access"
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")
    assert "warning: git ls-remote failed" in capsys.readouterr().err


def test_ls_remote_runs_with_timeout_and_without_prompt(monkeypatch, fake_run):
    calls = []

    def recording_run(command, **kwargs):
        calls.append(kwargs)
        return fake_run(command, **kwargs)

    monkeypatch.setattr(companion_refs.subprocess, "run", recording_run)
    assert companion_refs.branch_exists("https://example.org/r.git", "feature")
    assert calls[0]["timeout"] == companion_refs.LS_REMOTE_TIMEOUT
    assert calls[0]["env"]["GIT_TERMINAL_PROMPT"] == "0"


def test_ls_remote_timeout_warns_and_uses_default(monkeypatch, capsys):
    def stalled_git(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(companion_refs.subprocess, "run", stalled_git)
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")
    assert "timed out" in capsys.readouterr().err


def test_git_missing_warns_and_uses_default(monkeypatch, capsys):
    def missing_git(command, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(companion_refs.subprocess, "run", missing_git)
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")
    assert "cannot run git ls-remote" in capsys.readouterr().err


@pytest.fixture(
    params=[
        {"CI_COMMIT_TAG": "v1.2.3", "COMPANION_BRANCH": "feature"},
        {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v1.2.3", "COMPANION_BRANCH": "feature"},
        {"COMPANION_BRANCH": "main"},
        {"COMPANION_BRANCH": "master"},
        {"COMPANION_BRANCH": "trunk", "CI_DEFAULT_BRANCH": "trunk"},
        {"COMPANION_BRANCH": "feature", "COMPANION_REFS": "off"},
    ],
)
def excluded_pipeline(request, monkeypatch):
    for name, value in request.param.items():
        monkeypatch.setenv(name, value)


@pytest.mark.usefixtures("excluded_pipeline")
def test_excluded_pipelines_use_default_without_lookup(fake_run):
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")
    assert fake_run.ls_remote_calls() == []


@pytest.mark.usefixtures("excluded_pipeline")
def test_bootstrap_skips_lookup_on_excluded_pipeline():
    script = """
        git() { exit 42; }
        mktemp() { echo unused; }
        python() { :; }
        . "$1"
    """
    result = subprocess.run(
        ["sh", "-c", script, "bootstrap", str(SCRIPT_PATH.with_suffix(".sh"))],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr == "companion_refs.py from simtools@main\n"


def test_default_none_without_companion(fake_run):
    assert companion_refs.resolve_ref("obdeect", None) == (None, "default")


def test_invalid_default_is_rejected(fake_run):
    with pytest.raises(ValueError, match="Invalid default"):
        companion_refs.resolve_ref("simtools", "main;x")


def test_invalid_branch_skips_lookup(monkeypatch, fake_run, capsys):
    monkeypatch.setenv("COMPANION_BRANCH", "feat..x")
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")
    assert fake_run.ls_remote_calls() == []
    assert "Invalid branch name" in capsys.readouterr().err


# current branch detection


def test_gitlab_merge_request_source_branch_first(monkeypatch):
    monkeypatch.setenv("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", "mr-branch")
    monkeypatch.setenv("CI_COMMIT_BRANCH", "other")
    assert companion_refs.current_branch() == "mr-branch"


def test_gitlab_commit_branch(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_BRANCH", "feature")
    assert companion_refs.current_branch() == "feature"


def test_github_head_ref_for_pull_request(monkeypatch):
    monkeypatch.setenv("GITHUB_HEAD_REF", "feature")
    monkeypatch.setenv("GITHUB_REF_NAME", "1/merge")
    assert companion_refs.current_branch() == "feature"


def test_github_ref_name_only_for_branch_type(monkeypatch):
    monkeypatch.setenv("GITHUB_REF_NAME", "feature")
    assert companion_refs.current_branch() == ""
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    assert companion_refs.current_branch() == "feature"


def test_no_branch_means_default(fake_run):
    assert companion_refs.resolve_ref("simtools", "main") == ("main", "default")
    assert fake_run.calls == []


# install


def test_install_simtools_only(fake_run):
    assert companion_refs.main(["install"]) == 0
    assert fake_run.pip_calls() == [[*PIP_PREFIX, f"gammasimtools @ git+{SIMTOOLS_URL}@main"]]


def test_install_simtools_default_and_extras(fake_run):
    companion_refs.main(["install", "--simtools-default", "v1.2.3", "--extras", "tests,dev"])
    assert fake_run.pip_calls() == [
        [*PIP_PREFIX, f"gammasimtools[tests,dev] @ git+{SIMTOOLS_URL}@v1.2.3"]
    ]


def test_install_with_obdeect_clones_checks_out_and_orders_paths(monkeypatch, fake_run):
    monkeypatch.setenv("COMPANION_OBDEECT_REF", "abc123")
    assert companion_refs.main(["install"]) == 0
    clone_root = fake_run.calls[0][-1]
    assert fake_run.calls[0][:4] == ["git", "clone", "--filter=blob:none", OBDEECT_URL]
    assert fake_run.calls[1] == ["git", "-C", clone_root, "checkout", "abc123"]
    assert fake_run.pip_calls() == [
        [
            *PIP_PREFIX,
            f"{clone_root}/src/a_component",
            f"{clone_root}/src/b_component",
            clone_root,
            f"gammasimtools @ git+{SIMTOOLS_URL}@main",
        ]
    ]


def test_install_obdeect_only_without_ref_does_nothing(fake_run, capsys):
    assert companion_refs.main(["install", "--obdeect-only"]) == 0
    assert "nothing to install" in capsys.readouterr().out
    assert fake_run.calls == []


def test_install_obdeect_only_with_ref(monkeypatch, fake_run):
    monkeypatch.setenv("COMPANION_OBDEECT_REF", "main")
    companion_refs.main(["install", "--obdeect-only"])
    clone_root = fake_run.calls[0][-1]
    assert fake_run.pip_calls() == [
        [*PIP_PREFIX, f"{clone_root}/src/a_component", f"{clone_root}/src/b_component", clone_root]
    ]


def test_install_editable_local_source_with_extras(fake_run):
    companion_refs.main(
        ["install", "--simtools-source", "/work/simtools", "--editable", "--extras", "tests"]
    )
    assert fake_run.pip_calls() == [[*PIP_PREFIX, "-e", "/work/simtools[tests]"]]
    assert fake_run.ls_remote_calls() == []


def test_install_local_source_not_editable(fake_run):
    companion_refs.main(["install", "--simtools-source", "/work/simtools"])
    assert fake_run.pip_calls() == [[*PIP_PREFIX, "/work/simtools"]]


def test_editable_requires_local_source(fake_run):
    assert companion_refs.main(["install", "--editable"]) == 2


def test_pip_args_are_appended(fake_run):
    companion_refs.main(["install", "--pip-args", "--no-deps --quiet"])
    assert fake_run.pip_calls()[0][-2:] == ["--no-deps", "--quiet"]


def test_install_dry_run_runs_no_pip_or_clone(monkeypatch, fake_run, capsys):
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    monkeypatch.setenv("COMPANION_OBDEECT_REF", "main")
    assert companion_refs.main(["install", "--dry-run"]) == 0
    assert fake_run.pip_calls() == []
    assert not any(call[:2] == ["git", "clone"] for call in fake_run.calls)
    assert [call[:2] for call in fake_run.calls] == [["git", "ls-remote"]]
    output = capsys.readouterr().out
    assert "git clone --filter=blob:none" in output
    assert "pip install" in output


def test_install_dry_run_prints_pip_command(fake_run, capsys):
    companion_refs.main(["install", "--dry-run", "--extras", "tests"])
    assert fake_run.calls == []
    assert f"gammasimtools[tests] @ git+{SIMTOOLS_URL}@main" in capsys.readouterr().out


# resolve command


def test_resolve_command_prints_ref_on_stdout_and_reason_on_stderr(monkeypatch, fake_run, capsys):
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    assert companion_refs.main(["resolve", "simtools", "--default", "main"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "feature\n"
    assert "companion branch" in captured.err


def test_resolve_command_without_default_prints_empty_line(fake_run, capsys):
    assert companion_refs.main(["resolve", "obdeect"]) == 0
    assert capsys.readouterr().out == "\n"


def test_resolve_rejects_unknown_repository(capsys):
    with pytest.raises(SystemExit):
        companion_refs.main(["resolve", "unknown"])


# report


def test_parse_defaults():
    assert companion_refs.parse_defaults(["simtools=main", "obdeect=-"]) == {
        "simtools": "main",
        "obdeect": None,
    }


@pytest.mark.parametrize("items", [["unknown=main"], ["simtools"], ["simtools="]])
def test_parse_defaults_rejects_invalid_entries(items):
    with pytest.raises(ValueError, match="Invalid --defaults entry"):
        companion_refs.parse_defaults(items)


def test_report_writes_env_file_and_warns(monkeypatch, fake_run, tmp_path, capsys):
    monkeypatch.setenv("COMPANION_BRANCH", "feature")
    env_file = tmp_path / "companion.env"
    code = companion_refs.main(
        [
            "report",
            "--repos",
            "simtools",
            "obdeect",
            "--defaults",
            "simtools=main",
            "obdeect=-",
            "--env-file",
            str(env_file),
        ]
    )
    assert code == 0
    assert env_file.read_text(encoding="utf-8") == (
        "COMPANION_SIMTOOLS_REF=feature\nCOMPANION_OBDEECT_REF=feature\n"
    )
    captured = capsys.readouterr()
    assert captured.out == (
        "simtools: feature (companion branch)\nobdeect: feature (companion branch)\n"
    )
    assert "warning: simtools uses development ref 'feature'" in captured.err


@pytest.mark.parametrize("branch", ["feature", "v2-development", "a" * 40])
def test_report_strict_fails_on_development_ref(monkeypatch, fake_run, branch):
    monkeypatch.setenv("COMPANION_BRANCH", branch)
    assert companion_refs.main(["report", "--repos", "simtools", "--strict"]) == 1


def test_report_strict_passes_without_development_ref(fake_run):
    assert companion_refs.main(["report", "--repos", "simtools", "--strict"]) == 0


@pytest.mark.parametrize("ref", ["v1.2.3", "release", "a" * 40])
def test_report_tag_and_sha_overrides_are_not_development(monkeypatch, fake_run, capsys, ref):
    fake_run.ls_remote_stdout = f"abc\trefs/tags/{ref}\n"
    monkeypatch.setenv("COMPANION_SIMTOOLS_REF", ref)
    assert companion_refs.main(["report", "--repos", "simtools", "--strict"]) == 0
    assert "warning" not in capsys.readouterr().err


@pytest.mark.parametrize("ref", ["main", "v1.0-fixes"])
def test_report_override_branch_is_development(monkeypatch, fake_run, capsys, ref):
    fake_run.ls_remote_stdout = f"abc\trefs/heads/{ref}\n"
    monkeypatch.setenv("COMPANION_SIMTOOLS_REF", ref)
    assert companion_refs.main(["report", "--repos", "simtools", "--strict"]) == 1
    assert "override" in capsys.readouterr().err


@pytest.mark.parametrize("returncode", [0, 2, 128])
def test_report_strict_rejects_ambiguous_or_unverified_tag(monkeypatch, fake_run, returncode):
    monkeypatch.setenv("COMPANION_SIMTOOLS_REF", "v1")
    fake_run.ls_remote_returncode = returncode
    fake_run.ls_remote_stdout = "abc\trefs/tags/v1\ndef\trefs/heads/v1\n"
    assert companion_refs.main(["report", "--repos", "simtools", "--strict"]) == 1


def test_report_github_annotation_and_outputs(monkeypatch, fake_run, tmp_path, capsys):
    base = tmp_path
    github_env = base / "github_env"
    summary = base / "summary.md"
    monkeypatch.setenv("COMPANION_SIMTOOLS_REF", "feature")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_ENV", str(github_env))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    companion_refs.main(
        [
            "report",
            "--repos",
            "simtools",
            "parameter-setting",
            "--defaults",
            "simtools=main",
            "parameter-setting=-",
        ]
    )
    assert github_env.read_text(encoding="utf-8") == "COMPANION_SIMTOOLS_REF=feature\n"
    assert summary.read_text(encoding="utf-8") == (
        "| Repository | Ref | Source |\n|---|---|---|\n"
        "| simtools | feature | override |\n"
        "| parameter-setting | - | default |\n"
    )
    assert "::warning::simtools uses development ref 'feature' (override)" in (
        capsys.readouterr().err
    )


def test_report_appends_to_github_env(monkeypatch, fake_run, tmp_path):
    github_env = tmp_path / "github_env"
    github_env.write_text("EXISTING=1\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_ENV", str(github_env))
    companion_refs.main(["report", "--repos", "simtools", "--defaults", "simtools=main"])
    assert github_env.read_text(encoding="utf-8") == "EXISTING=1\nCOMPANION_SIMTOOLS_REF=main\n"


# main


def test_main_returns_error_code_for_invalid_override(monkeypatch, fake_run, capsys):
    monkeypatch.setenv("COMPANION_SIMTOOLS_REF", "bad ref")
    assert companion_refs.main(["resolve", "simtools", "--default", "main"]) == 2
    assert "error: Invalid override" in capsys.readouterr().err


# repository URLs


def test_repository_urls_from_catalog(tmp_path):
    catalog = tmp_path / "dependency_versions.yml"
    catalog.write_text(
        "model-repository:\n  repository-url: https://m\n  development-repository-url: https://d\n"
        "simtools-tests:\n  source-url: https://t\n"
        "obdeect:\n  source-url: https://o\n"
        "simtools:\n  source-url: https://s\n"
        "parameter-setting:\n  source-url: https://p\n",
        encoding="utf-8",
    )
    assert companion_refs.repository_urls(catalog) == {
        "simtools": "https://s",
        "obdeect": "https://o",
        "simtools-tests": "https://t",
        "simulation-models": "https://m",
        "simulation-models-dev": "https://d",
        "parameter-setting": "https://p",
    }


def test_simtools_catalog_has_all_repository_urls():
    assert set(companion_refs.repository_urls()) == set(companion_refs.REPOSITORIES)
