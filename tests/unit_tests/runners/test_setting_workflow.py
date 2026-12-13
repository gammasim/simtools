"""Tests for preparing and reusing parameter-setting inputs."""

from pathlib import Path

import pytest

from simtools.io import ascii_handler
from simtools.runners import setting_workflow


@pytest.fixture
def setting_args(tmp_test_directory):
    output_path = Path(tmp_test_directory) / "settings"
    output_path.mkdir(parents=True)
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": "default@sha256:abc"}},
        output_path / "runtime.default.yml",
    )
    return {
        "instrument": "LSTN-design",
        "parameter": "software.sim_telarray.minimum_photons",
        "value": {"value": 120},
        "parameter_version": "2.0.1",
        "description": "Updated photon threshold",
        "output_path": output_path,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"value": {"value": 121}},
        {"description": "Another reason"},
        {"source_url": "https://example.org/measurement"},
    ],
)
def test_conflicting_input_is_preserved(setting_args, run_context, change):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    original = config_file.read_bytes()
    setting_args.update(change)
    with pytest.raises(ValueError, match=r"Conflicting inputs.*new parameter version"):
        setting_workflow.create_setting_workflow(setting_args, run_context)
    assert config_file.read_bytes() == original
    assert len(list(config_file.parent.parent.iterdir())) == 1


def test_new_version_gets_new_workflow(setting_args, run_context):
    previous = setting_workflow.create_setting_workflow(setting_args, run_context)
    setting_args.update(parameter_version="2.0.2", value={"value": 121})
    new = setting_workflow.create_setting_workflow(setting_args, run_context)
    assert new != previous
    assert previous.is_file()


def test_changed_runtime_cannot_reuse_existing_workflow(setting_args, run_context):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    runtime_file = config_file.with_name("runtime.yml")
    original = runtime_file.read_bytes()
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": "different-image"}},
        setting_args["output_path"] / "runtime.default.yml",
    )
    with pytest.raises(ValueError, match=r"Conflicting inputs.*new parameter version"):
        setting_workflow.create_setting_workflow(setting_args, run_context)
    assert runtime_file.read_bytes() == original


def test_missing_existing_runtime_cannot_reuse_workflow(setting_args, run_context):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    config_file.with_name("runtime.yml").unlink()
    with pytest.raises(ValueError, match=r"Conflicting inputs.*new parameter version"):
        setting_workflow.create_setting_workflow(setting_args, run_context)


def test_shared_instrument_defaults_to_all_sites(setting_args, run_context):
    setting_args.update(instrument="MSTx-NectarCam")
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    config = ascii_handler.collect_data_from_file(config_file)
    assert config["applications"][0]["configuration"]["site"] == ["North", "South"]


@pytest.mark.parametrize(
    ("site", "expected"),
    [("South", "South"), (["North", "South"], ["North", "South"]), (["North"], "North")],
)
def test_explicit_site_for_shared_instrument(setting_args, run_context, site, expected):
    setting_args.update(instrument="MSTx-NectarCam", site=site)
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    config = ascii_handler.collect_data_from_file(config_file)
    assert config["applications"][0]["configuration"]["site"] == expected


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"parameter_version": "v2.0.1"}, "semantic version"),
        ({"description": " "}, "description"),
        ({"instrument": "invalid"}, "Invalid"),
        ({"site": "South"}, "does not match"),
        ({"instrument": "LSTN-design", "site": ["North", "South"]}, "does not match"),
        ({"parameter": "../min_photons"}, "dotted model parameter path"),
    ],
)
def test_invalid_inputs_leave_no_workflow(setting_args, run_context, change, message):
    setting_args.update(change)
    with pytest.raises(ValueError, match=message):
        setting_workflow.create_setting_workflow(setting_args, run_context)
    assert not (setting_args["output_path"] / "input").exists()


def test_run_uses_workflow_runtime_file(setting_args, run_context, mocker):
    runtime_file = Path(str(setting_args["output_path"])).parent / "runtime.yml"
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": "example@sha256:123"}}, runtime_file
    )
    setting_args["workflow_runtime_file"] = runtime_file
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    prepare = mocker.patch.object(
        setting_workflow.simtools_runner,
        "prepare_runtime_environment",
        return_value=({"image": "example@sha256:123"}, ["runtime"]),
    )
    run = mocker.patch.object(setting_workflow.simtools_runner, "run_applications")

    setting_workflow.run_setting_workflow(config_file, {})

    prepare.assert_called_once_with(config_file.with_name("runtime.yml"))
    assert run.call_args.args[0]["runtime_environment"] == {"image": "example@sha256:123"}
    assert run.call_args.kwargs["run_time"] == ["runtime"]


def test_default_runtime_file_is_copied_to_workflow(setting_args, run_context):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    runtime = ascii_handler.collect_data_from_file(config_file.with_name("runtime.yml"))
    assert runtime == {"runtime_environment": {"image": "default@sha256:abc"}}


def test_local_runtime_preserves_pinned_models_without_release_lookup(
    setting_args, run_context, mocker
):
    revision = "a" * 40
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"simulation_models": {"git_revision": revision}}},
        setting_args["output_path"] / "runtime.default.yml",
    )
    image_lookup = mocker.patch.object(setting_workflow.runtime_releases, "latest_simtools_image")
    model_lookup = mocker.patch.object(setting_workflow.runtime_releases, "latest_models_commit")

    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)

    assert ascii_handler.collect_data_from_file(config_file.with_name("runtime.yml")) == {
        "runtime_environment": {"simulation_models": {"git_revision": revision}}
    }
    image_lookup.assert_not_called()
    model_lookup.assert_not_called()


def test_default_runtime_resolves_unset_releases(setting_args, run_context, mocker):
    default_file = setting_args["output_path"] / "runtime.default.yml"
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": None, "simulation_models": {"git_revision": None}}},
        default_file,
    )
    mocker.patch.object(
        setting_workflow.runtime_releases, "latest_simtools_image", return_value="image@sha256:123"
    )
    mocker.patch.object(
        setting_workflow.runtime_releases, "latest_models_commit", return_value="abc123"
    )
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    runtime = ascii_handler.collect_data_from_file(config_file.with_name("runtime.yml"))
    assert runtime == {
        "runtime_environment": {
            "image": "image@sha256:123",
            "simulation_models": {"git_revision": "abc123"},
        }
    }
    assert (
        ascii_handler.collect_data_from_file(default_file)["runtime_environment"]["image"] is None
    )


def test_empty_default_resolves_both_releases(mocker):
    image = mocker.patch.object(
        setting_workflow.runtime_releases, "latest_simtools_image", return_value="image@sha256:123"
    )
    models = mocker.patch.object(
        setting_workflow.runtime_releases, "latest_models_commit", return_value="abc123"
    )
    runtime = {"runtime_environment": {}}
    setting_workflow._resolve_default_releases(runtime)
    assert runtime["runtime_environment"]["simulation_models"]["git_revision"] == "abc123"
    image.assert_called_once()
    models.assert_called_once()


def test_release_lookup_failure_explains_how_to_proceed(setting_args, run_context, mocker):
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": None}},
        setting_args["output_path"] / "runtime.default.yml",
    )
    mocker.patch.object(
        setting_workflow.runtime_releases, "latest_simtools_image", side_effect=OSError("offline")
    )
    with pytest.raises(ValueError, match="Check network access or set"):
        setting_workflow.create_setting_workflow(setting_args, run_context)


def test_explicit_runtime_file_overrides_default(setting_args, run_context, tmp_test_directory):
    explicit = Path(tmp_test_directory) / "explicit-runtime.yml"
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": "explicit@sha256:def"}}, explicit
    )
    setting_args["workflow_runtime_file"] = explicit
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    runtime = ascii_handler.collect_data_from_file(config_file.with_name("runtime.yml"))
    assert runtime == {"runtime_environment": {"image": "explicit@sha256:def"}}


def test_missing_default_runtime_file_raises(setting_args, run_context):
    (setting_args["output_path"] / "runtime.default.yml").unlink()
    with pytest.raises(FileNotFoundError, match=r"runtime\.default\.yml.*--workflow_runtime_file"):
        setting_workflow.create_setting_workflow(setting_args, run_context)
    assert not (setting_args["output_path"] / "input").exists()


def test_inline_runtime_and_runtime_file_conflict(setting_args, run_context, mocker):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    config = ascii_handler.collect_data_from_file(config_file)
    config["runtime_environment"] = {"image": "inline@sha256:123"}
    ascii_handler.write_data_to_file(config, config_file)
    run = mocker.patch.object(setting_workflow.simtools_runner, "run_applications")
    with pytest.raises(ValueError, match=r"runtime_environment block.*runtime\.yml"):
        setting_workflow.run_setting_workflow(config_file, {})
    run.assert_not_called()


def test_prepared_workflow_directory_follows_record_path(setting_args, run_context):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)

    relative = config_file.relative_to(Path(setting_args["output_path"]) / "input")
    activity_id = config_file.parent.name
    assert relative.parts == (
        "LSTN-design",
        "software",
        "sim_telarray",
        "minimum_photons",
        activity_id,
        "config.yml",
    )
    config = ascii_handler.collect_data_from_file(config_file)
    configuration = config["applications"][0]["configuration"]
    assert configuration["parameter"] == setting_args["parameter"]
    assert configuration["activity_id"] == activity_id


def test_run_writes_output_to_matching_activity_directory(setting_args, run_context, mocker):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    mocker.patch.object(
        setting_workflow.simtools_runner,
        "prepare_runtime_environment",
        return_value=({"image": "example@sha256:123"}, None),
    )
    run = mocker.patch.object(setting_workflow.simtools_runner, "run_applications")

    output = setting_workflow.run_setting_workflow(config_file, {})

    root = Path(setting_args["output_path"])
    expected = (
        root
        / "output"
        / "LSTN-design"
        / "software"
        / "sim_telarray"
        / "minimum_photons"
        / config_file.parent.name
    )
    assert output == expected
    assert str(expected) in run.call_args.kwargs["replacements"].values()


def test_run_rejects_runtime_defined_inline_and_in_file(setting_args, run_context, mocker):
    config_file = setting_workflow.create_setting_workflow(setting_args, run_context)
    ascii_handler.write_data_to_file(
        {"runtime_environment": {"image": "inline"}}, config_file.with_name("runtime.yml")
    )
    ascii_handler.write_data_to_file(
        {
            "runtime_environment": {"image": "inline"},
            "applications": [{"application": "simtools-submit-model-parameter-from-external"}],
        },
        config_file,
    )
    mocker.patch.object(setting_workflow.simtools_runner, "run_applications")

    with pytest.raises(ValueError, match="runtime_environment block"):
        setting_workflow.run_setting_workflow(config_file, {})


@pytest.mark.parametrize("parameter", ["telescope..position", "telescope.position."])
def test_empty_record_path_segments_are_rejected(setting_args, run_context, parameter):
    setting_args["parameter"] = parameter
    with pytest.raises(ValueError, match="dotted model parameter path"):
        setting_workflow.create_setting_workflow(setting_args, run_context)
