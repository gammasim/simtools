from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from simtools.job_execution.backends.htcondor import HTCondorBackend
from simtools.science_tests import preflight

DATA = "__DATA__"
IMAGE = "__IMAGE__"
MISSING = "__MISSING__"
BACKEND_YML = "backend.yml"
BACKEND_CONFIG = "backend_config"
CONTAINER_BACKEND = "backend running jobs in a container image"
EMPTY = "empty"
PRIORITY = "priority"

ENCODING = "utf-8"


@pytest.fixture
def paths(tmp_test_directory):
    root = Path(tmp_test_directory) / "preflight"
    directory = root / "data"
    directory.mkdir(parents=True)
    (directory / "file.txt").write_text("x", encoding=ENCODING)
    image = root / "image.sif"
    image.write_text("image", encoding=ENCODING)
    return root, {DATA: str(directory), IMAGE: str(image), "label": "v1", "none": None}


def test_validate_context_paths_checks_absolute_paths(paths):
    root, context = paths
    preflight.validate_context_paths(context)
    (root / EMPTY).mkdir()
    context |= {"__EMPTY__": str(root / EMPTY), MISSING: str(root / "missing")}
    with pytest.raises(ValueError, match="__EMPTY__ is missing or empty") as error:
        preflight.validate_context_paths(context)
    assert MISSING in str(error.value)


def prepared_test(root, backend_config):
    return SimpleNamespace(
        result={"id": "production.north"},
        args={"backend": "htcondor"},
        replacements={"__CONFIG_DIRECTORY__": str(root)},
        workflow={
            "applications": [
                {"application": "simtools-simulate-prod", "configuration": backend_config}
            ]
        },
    )


def test_worker_canary_checks_context_and_environment_paths(paths, mocker):
    root, context = paths
    environment = root / "job.env"
    environment.write_text(
        "SIMTOOLS_CORSIKA_PATH=/workdir/corsika\nSIMTOOLS_OTHER_PATH=${ROOT}/x\nNAME=value\n"
        'export SIMTOOLS_SIM_TELARRAY_PATH="/workdir/sim_telarray"\n',
        encoding=ENCODING,
    )
    backend = root / BACKEND_YML
    backend.write_text(
        yaml.safe_dump({"container_image": context[IMAGE], "environment_file": str(environment)}),
        encoding=ENCODING,
    )
    submit = mocker.patch.object(preflight, "submit_jobs", return_value="submission")
    wait = mocker.patch.object(preflight, "wait_for_submission")

    preflight.run_worker_canary(
        prepared_test(root, {BACKEND_CONFIG: BACKEND_YML}), context, root / "work"
    )

    job, options = submit.call_args.args[0][0], submit.call_args.args[1]
    script = job.command[2]
    assert options.backend == "htcondor"
    assert options.backend_config[PRIORITY] == HTCondorBackend.high_priority_config({})[PRIORITY]
    assert f"check_path __DATA__ {context[DATA]}" in script
    assert "check_path SIMTOOLS_CORSIKA_PATH /workdir/corsika" in script
    assert "check_path SIMTOOLS_SIM_TELARRAY_PATH /workdir/sim_telarray" in script
    assert "OTHER" not in script
    assert IMAGE not in script
    wait.assert_called_once()


def test_worker_canary_requires_container_backend(paths):
    root, context = paths
    with pytest.raises(ValueError, match=CONTAINER_BACKEND):
        preflight.run_worker_canary(prepared_test(root, {}), context, root)
    with pytest.raises(ValueError, match=CONTAINER_BACKEND):
        preflight.run_worker_canary(
            prepared_test(root, {BACKEND_CONFIG: {PRIORITY: 1}}), context, root
        )
    local = prepared_test(
        root, {"backend": "local", BACKEND_CONFIG: {"container_image": context[IMAGE]}}
    )
    with pytest.raises(ValueError, match=CONTAINER_BACKEND):
        preflight.run_worker_canary(local, context, root)


def test_scheduler_access_is_checked_once_per_production_backend(paths, mocker):
    root, _ = paths
    backends = {"local": mocker.Mock(), "htcondor": mocker.Mock()}
    mocker.patch.object(preflight, "get_backend", side_effect=backends.__getitem__)
    tests = [prepared_test(root, {}), prepared_test(root, {"backend": "local"})]

    preflight.check_scheduler_access(tests)

    backends["htcondor"].check_access.assert_called_once_with()
    backends["local"].check_access.assert_called_once_with()


CHAIN = ["corsika", "corsika_to_stream", "obdeect_camera"]
SWAPPED_CHAIN = ["obdeect_camera", "corsika", "corsika_to_stream"]
SOFTWARE = {
    "corsika7": "v7.8050",
    "corsika8": "not installed",
    "sim_telarray": "v2025-11-30-rc",
    "obdeect": "0.20.1",
}


def _release(**changes):
    release = {
        "release_label": "v1.0.0",
        "simtools_version": "1.0.0",
        "simulation_models_git_revision": "v0.19.0",
        "model_version": "8.0.0",
        "interaction_model": "sibyll",
        "configuration_overrides": {"production.gamma.grid": {"simulation_software": CHAIN}},
    }
    return release | changes


def test_check_declared_axis_ok_when_only_declared_axis_differs():
    baseline = _release()
    candidate = _release(model_version="8.1.0", declared_axis="model_version")
    preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)


def test_check_declared_axis_rejects_two_differing_axes():
    baseline = _release()
    candidate = _release(
        model_version="8.1.0",
        simulation_models_git_revision="v0.20.0",
        declared_axis="model_version",
    )
    with pytest.raises(ValueError, match="Science-test preflight failed") as error:
        preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)
    assert "models_revision" in str(error.value)


def test_check_declared_axis_skipped_when_absent():
    baseline = _release()
    candidate = _release(model_version="8.1.0", interaction_model="other")
    preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)


def test_check_declared_axis_chain_swap_as_simulation_software():
    baseline = _release()
    candidate = _release(
        configuration_overrides={"production.gamma.grid": {"simulation_software": SWAPPED_CHAIN}},
        declared_axis="simulation_software",
    )
    preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)


def test_check_declared_axis_rejects_chain_swap_when_other_axis_differs():
    baseline = _release()
    candidate = _release(
        configuration_overrides={"production.gamma.grid": {"simulation_software": SWAPPED_CHAIN}},
        model_version="8.1.0",
        declared_axis="simulation_software",
    )
    with pytest.raises(ValueError, match="model_version"):
        preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)


def test_provenance_from_release_maps_fields():
    provenance = preflight.provenance_from_release(_release())
    assert provenance == {
        "simtools": "1.0.0",
        "simulation_software": CHAIN,
        "models_revision": "v0.19.0",
        "model_version": "8.0.0",
        "interaction_model": "sibyll",
        "corsika7": None,
        "corsika8": None,
        "sim_telarray": None,
        "obdeect": None,
    }
    assert preflight.provenance_from_release(_release(), SOFTWARE) == provenance | SOFTWARE
    assert preflight.provenance_from_release({})["simulation_software"] == [
        "corsika",
        "sim_telarray",
    ]


def test_check_declared_axis_compares_software_versions():
    newer = SOFTWARE | {"corsika7": "v7.8060"}
    preflight.check_declared_axis(_release(declared_axis="corsika7"), _release(), newer, SOFTWARE)
    with pytest.raises(ValueError, match="undeclared axis 'corsika7' differs"):
        preflight.check_declared_axis(
            _release(model_version="8.1.0", declared_axis="model_version"),
            _release(),
            newer,
            SOFTWARE,
        )


def test_check_declared_axis_rejects_unknown_baseline_software():
    with pytest.raises(ValueError, match=r"'obdeect' differs \(unknown value\)"):
        preflight.check_declared_axis(
            _release(model_version="8.1.0", declared_axis="model_version"),
            _release(),
            SOFTWARE,
            {},
        )


def test_provenance_from_release_uses_simtools_version_not_release_label():
    provenance = preflight.provenance_from_release(
        _release(release_label="v1.0.0", simtools_version=None)
    )
    assert provenance["simtools"] is None
    assert preflight.provenance_from_release({"release_label": "v1.0.0"})["simtools"] is None


def test_check_declared_axis_simtools_version_is_the_simtools_axis():
    baseline = _release(simtools_version="0.40.0")
    candidate = _release(simtools_version="0.41.0", declared_axis="simtools")
    preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)
    with pytest.raises(ValueError, match="simtools"):
        preflight.check_declared_axis(
            _release(
                simtools_version="0.41.0", model_version="8.1.0", declared_axis="model_version"
            ),
            baseline,
            SOFTWARE,
            SOFTWARE,
        )


def test_provenance_without_gamma_grid_override_uses_default_air_shower_chain():
    provenance = preflight.provenance_from_release(_release(configuration_overrides={}))
    assert provenance["simulation_software"] == ["corsika", "sim_telarray"]


def test_obdeect_candidate_differs_from_default_chain_baseline():
    baseline = _release(configuration_overrides={})
    candidate = _release(declared_axis="simulation_software")
    assert preflight.provenance_from_release(candidate)["simulation_software"] == CHAIN
    preflight.check_declared_axis(candidate, baseline, SOFTWARE, SOFTWARE)
    undeclared = _release()
    undeclared.pop("configuration_overrides")
    assert (
        preflight.provenance_from_release(undeclared)["simulation_software"]
        != (preflight.provenance_from_release(candidate)["simulation_software"])
    )
