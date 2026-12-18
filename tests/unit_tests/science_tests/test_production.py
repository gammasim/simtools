import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.science_tests import definitions as defs
from simtools.science_tests import production

NORTH = "North"
ARCHIVE = "archive"
BASELINE = "baseline"
CANDIDATE = "candidate"
CONFIGURATION = "configuration"
EVENTS_DAT = "events.dat"
EXPECTED_OUTPUTS = "expected_outputs"
FILES = "files"
LOAD_SUBMISSION = "load_submission"
NORTH_SITE = "north"
PRODUCTION = "production"
REDUCED_EVENT_DATA = "reduced_event_data"
REQUIRES_COMPLETED_PRODUCTION = "requires_completed_production"
REVIEWED_GRID = "reviewed_grid"
RUN_NUMBER = "run_number"
SUBMITTED = "submitted"
UTF_8 = "utf-8"
ZENITH_ANGLE = "zenith_angle"

JOB = "job-000001"
STATE = "state"
METADATA = "metadata"
HTCONDOR = "htcondor"
GRID = "grid.ecsv"
COMPLETED = "completed"
BIAS_CURVES = "bias_curves"
CAMERA_TELESCOPE = "LSTN-01"
GAMMA = "gamma"
SCAN_GRID = "scan_grids/nsb/scan_grid.ecsv"
SITE_PATH = defs.CANDIDATE_SITE_PATH
BIAS_SUBMIT = {
    "produces_production": True,
    "requires": [f"{SITE_PATH}/bias_curves/*/{SCAN_GRID}"],
}
BIAS_COLLECT = {
    "collect_production": True,
    "requires": [f"{SITE_PATH}/bias_curves/*/jobs/**/submission.json"],
}
GAMMA_SUBMIT = {"produces_production": True, "production_path": f"{SITE_PATH}/gamma"}
GAMMA_COLLECT = {"collect_production": True, "production_path": f"{SITE_PATH}/gamma"}


@pytest.fixture
def site(tmp_test_directory):
    root = Path(tmp_test_directory) / PRODUCTION
    replacements = {
        defs.CANDIDATE_PATH: str(root / CANDIDATE),
        defs.CANDIDATE_SITE_PATH: str(root / CANDIDATE / NORTH_SITE),
        defs.BASELINE_PATH: str(root / BASELINE),
        defs.BASELINE_SITE_PATH: str(root / BASELINE / NORTH_SITE),
    }
    for key in (defs.CANDIDATE_SITE_PATH, defs.BASELINE_SITE_PATH):
        Path(replacements[key]).mkdir(parents=True)
    return replacements


def write_submission(site_path, state=COMPLETED, output=b"data"):
    job = Path(site_path) / JOB
    job.mkdir(parents=True, exist_ok=True)
    (job / EVENTS_DAT).write_bytes(output)
    path = Path(site_path) / "htcondor-1" / production.SUBMISSION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_ids": [JOB],
        METADATA: {STATE: state, EXPECTED_OUTPUTS: {JOB: [str(job / EVENTS_DAT)]}},
    }
    path.write_text(json.dumps(payload), encoding=UTF_8)
    return path, payload


def mock_grid(mocker, site_path, configuration, files=None):
    directory = Path(site_path) / JOB
    manifest = SimpleNamespace(
        data={
            "job_id": JOB,
            CONFIGURATION: configuration,
            FILES: files or {REDUCED_EVENT_DATA: [EVENTS_DAT]},
        },
        directory=directory,
        path=directory / "manifest.yml",
    )
    mocker.patch.object(
        production,
        "read_job_grid",
        return_value=([{RUN_NUMBER: 1, ZENITH_ANGLE: 20, "nsb_rate": 1}], {"site": NORTH}),
    )
    mocker.patch.object(production, "discover_manifests", return_value=[manifest])


def test_check_inputs_blocks_existing_submission(site):
    write_submission(site[defs.CANDIDATE_SITE_PATH])
    with pytest.raises(ValueError, match="Production submission blocked"):
        production.check_inputs({"produces_production": True}, site)
    production.check_inputs({REQUIRES_COMPLETED_PRODUCTION: True}, site)


def test_check_inputs_requires_completed_submission(site):
    path, payload = write_submission(site[defs.CANDIDATE_SITE_PATH], state=SUBMITTED)
    with pytest.raises(ValueError, match="not completed"):
        production.check_inputs({REQUIRES_COMPLETED_PRODUCTION: True}, site)
    payload[METADATA][STATE] = COMPLETED
    payload[METADATA][EXPECTED_OUTPUTS][JOB] = []
    path.write_text(json.dumps(payload), encoding=UTF_8)
    with pytest.raises(ValueError, match="missing expected outputs"):
        production.check_inputs({REQUIRES_COMPLETED_PRODUCTION: True}, site)


def test_check_reviewed_production_matches_grid(site, mocker):
    write_submission(site[defs.CANDIDATE_SITE_PATH])
    write_submission(site[defs.BASELINE_SITE_PATH])
    mock_grid(
        mocker,
        site[defs.CANDIDATE_SITE_PATH],
        {ZENITH_ANGLE: [20], "site": NORTH, RUN_NUMBER: 1},
    )
    definition = {REVIEWED_GRID: GRID, "uses_baseline": True}

    production.check_inputs(definition, site)
    coverage = production.check_reviewed_production(definition, site)

    assert coverage == {"expected_jobs": 1, "observed_jobs": 1}


@pytest.mark.parametrize(
    (CONFIGURATION, FILES, "message"),
    [
        ({ZENITH_ANGLE: 40, "site": NORTH}, None, "Reviewed grid mismatch"),
        (
            {ZENITH_ANGLE: 20, "site": NORTH, RUN_NUMBER: 1},
            {"other": []},
            "Missing reduced event data",
        ),
        (
            {ZENITH_ANGLE: 20, "site": NORTH, RUN_NUMBER: 1},
            {REDUCED_EVENT_DATA: ["../outside.dat"]},
            "Missing or empty production output",
        ),
    ],
)
def test_check_reviewed_production_rejects_mismatches(site, mocker, configuration, files, message):
    write_submission(site[defs.CANDIDATE_SITE_PATH])
    mock_grid(mocker, site[defs.CANDIDATE_SITE_PATH], configuration, files)
    with pytest.raises(ValueError, match=message):
        production.check_reviewed_production({REVIEWED_GRID: GRID}, site)


@pytest.mark.parametrize(
    ("zenith_angle", "expect_error"),
    [(20, None), (40, "Reviewed grid mismatch")],
)
def test_check_reviewed_production_ignores_bookkeeping_grid_columns(
    site, mocker, zenith_angle, expect_error
):
    write_submission(site[defs.CANDIDATE_SITE_PATH])
    mock_grid(
        mocker,
        site[defs.CANDIDATE_SITE_PATH],
        {ZENITH_ANGLE: [20], "site": NORTH, RUN_NUMBER: 1},
    )
    row = {
        RUN_NUMBER: 1,
        ZENITH_ANGLE: zenith_angle,
        "nsb_rate": 1,
        "grid_point_id": "a1b2c3d4",
        "run_index": 0,
    }
    mocker.patch.object(production, "read_job_grid", return_value=([row], {"site": NORTH}))
    definition = {REVIEWED_GRID: GRID}

    if expect_error is None:
        coverage = production.check_reviewed_production(definition, site)
        assert coverage == {"expected_jobs": 1, "observed_jobs": 1}
    else:
        with pytest.raises(ValueError, match=expect_error):
            production.check_reviewed_production(definition, site)


def test_check_reviewed_production_rejects_missing_jobs(site, mocker):
    write_submission(site[defs.CANDIDATE_SITE_PATH])
    mock_grid(mocker, site[defs.CANDIDATE_SITE_PATH], {})
    production.discover_manifests.return_value = []
    with pytest.raises(ValueError, match="Incomplete production jobs"):
        production.check_reviewed_production({REVIEWED_GRID: GRID}, site)


def test_collect_production_reports_pending_and_completed(site, mocker):
    path, payload = write_submission(site[defs.CANDIDATE_SITE_PATH], state=SUBMITTED)
    submission = SimpleNamespace(backend=HTCONDOR, metadata=payload[METADATA])
    mocker.patch.object(production, LOAD_SUBMISSION, return_value=submission)
    collect = mocker.patch.object(production, "collect_submission", return_value=None)

    assert production.collect_production({}, site)["status"] == "pending"

    collect.return_value = object()
    payload[METADATA][STATE] = COMPLETED
    path.write_text(json.dumps(payload), encoding=UTF_8)
    assert production.collect_production({}, site) == {}
    mocker.patch.object(production, "check_reviewed_production", return_value={"jobs": 1})
    assert production.collect_production({REVIEWED_GRID: GRID}, site) == {"coverage": {"jobs": 1}}
    submission.backend = "local"
    with pytest.raises(ValueError, match="not supported for backend local"):
        production.collect_production({}, site)


def test_collect_production_recovery_submits_and_reports_pending(site, mocker):
    _, payload = write_submission(site[defs.CANDIDATE_SITE_PATH], state="failed")
    submission = SimpleNamespace(backend=HTCONDOR, metadata=payload[METADATA])
    mocker.patch.object(production, LOAD_SUBMISSION, return_value=submission)
    recover = mocker.patch.object(production, "recover_submission", return_value=False)

    result = production.collect_production({}, site, recover=True)

    assert result["status"] == "pending"
    recover.assert_called_once()
    assert ".science-test-recovery" in str(recover.call_args.args[1])


def test_archive_failed_production(site, mocker, tmp_test_directory):
    site_path = Path(site[defs.CANDIDATE_SITE_PATH])
    production.archive_failed_production({}, site, "run", [])
    _, payload = write_submission(site_path, state="failed")
    submission = SimpleNamespace(backend=HTCONDOR, metadata=payload[METADATA])
    mocker.patch.object(production, LOAD_SUBMISSION, return_value=submission)
    backend = mocker.patch.object(production, "get_backend")
    backend.return_value.is_finished.return_value = False
    with pytest.raises(ValueError, match="may still be queued"):
        production.archive_failed_production({}, site, "run", [])

    backend.return_value.is_finished.return_value = True
    work = Path(tmp_test_directory) / PRODUCTION / "work" / NORTH_SITE / "test"
    work.mkdir(parents=True)
    production.archive_failed_production({}, site, "run", [work])

    assert not site_path.exists()
    assert (site_path.parent / ARCHIVE / "run" / NORTH_SITE / JOB).is_dir()
    assert (work.parents[1] / ARCHIVE / "run" / NORTH_SITE / "test").is_dir()


def test_archive_rejects_unfailed_production(site, mocker):
    _, payload = write_submission(site[defs.CANDIDATE_SITE_PATH])
    submission = SimpleNamespace(backend=HTCONDOR, metadata=payload[METADATA])
    mocker.patch.object(production, LOAD_SUBMISSION, return_value=submission)
    with pytest.raises(ValueError, match="only failed production"):
        production.archive_failed_production({}, site, "run", [])


def test_require_same_ids_reports_duplicates():
    with pytest.raises(ValueError, match="duplicate=\\['a'\\]"):
        production._require_same_ids({"a"}, ["a", "a"], "jobs")


def write_scan_grid(site):
    path = Path(site[defs.CANDIDATE_SITE_PATH]) / BIAS_CURVES / CAMERA_TELESCOPE / SCAN_GRID
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("grid", encoding=UTF_8)


def test_production_directory_rule(site):
    candidate = Path(site[defs.CANDIDATE_SITE_PATH])
    bias = candidate / BIAS_CURVES
    assert production.production_directory(BIAS_SUBMIT, site) == bias
    assert production.production_directory(BIAS_COLLECT, site) == bias
    assert production.production_directory(GAMMA_SUBMIT, site) == candidate / GAMMA
    assert production.production_directory({"collect_production": True}, site) == candidate
    assert production.production_directory({"requires": [f"{SITE_PATH}/**/x.json"]}, site) == (
        candidate
    )
    baseline = production._baseline_replacements(site)
    assert production.production_directory(BIAS_COLLECT, baseline) == (
        Path(site[defs.BASELINE_SITE_PATH]) / BIAS_CURVES
    )


def test_bias_manifest_does_not_block_gamma_submit(site):
    write_submission(Path(site[defs.CANDIDATE_SITE_PATH]) / BIAS_CURVES / CAMERA_TELESCOPE / "jobs")
    production.check_inputs(GAMMA_SUBMIT, site)


def test_gamma_manifest_does_not_block_bias_submit(site):
    write_submission(Path(site[defs.CANDIDATE_SITE_PATH]) / GAMMA)
    write_scan_grid(site)
    production.check_inputs(BIAS_SUBMIT, site)


def test_same_production_manifest_blocks_submit(site):
    write_scan_grid(site)
    write_submission(Path(site[defs.CANDIDATE_SITE_PATH]) / BIAS_CURVES / CAMERA_TELESCOPE / "jobs")
    with pytest.raises(ValueError, match="Production submission blocked"):
        production.check_inputs(BIAS_SUBMIT, site)
    write_submission(Path(site[defs.CANDIDATE_SITE_PATH]) / GAMMA)
    with pytest.raises(ValueError, match="Production submission blocked"):
        production.check_inputs(GAMMA_SUBMIT, site)


def test_collect_waits_only_on_own_production(site, mocker):
    bias_dir = Path(site[defs.CANDIDATE_SITE_PATH]) / BIAS_CURVES
    gamma_dir = Path(site[defs.CANDIDATE_SITE_PATH]) / GAMMA
    _, bias_payload = write_submission(bias_dir, state=COMPLETED)
    _, gamma_payload = write_submission(gamma_dir, state=SUBMITTED)

    def load(path):
        payload = bias_payload if Path(path).is_relative_to(bias_dir) else gamma_payload
        return SimpleNamespace(backend=HTCONDOR, metadata=payload[METADATA])

    mocker.patch.object(production, LOAD_SUBMISSION, side_effect=load)
    collect = mocker.patch.object(production, "collect_submission", return_value=None)

    assert production.collect_production(BIAS_COLLECT, site) == {}
    collect.assert_not_called()
    assert production.collect_production(GAMMA_COLLECT, site)["status"] == "pending"
    collect.assert_called_once()


def test_archive_moves_only_own_production(site, mocker):
    candidate = Path(site[defs.CANDIDATE_SITE_PATH])
    bias_dir = candidate / BIAS_CURVES
    gamma_dir = candidate / GAMMA
    write_submission(gamma_dir, state=COMPLETED)
    _, payload = write_submission(bias_dir, state="failed")
    mocker.patch.object(
        production,
        LOAD_SUBMISSION,
        return_value=SimpleNamespace(backend=HTCONDOR, metadata=payload[METADATA]),
    )
    mocker.patch.object(production, "get_backend").return_value.is_finished.return_value = True
    bias_definition = {"production_path": f"{SITE_PATH}/{BIAS_CURVES}"}

    production.archive_failed_production(bias_definition, site, "run", [])

    assert not bias_dir.exists()
    assert (candidate.parent / ARCHIVE / "run" / NORTH_SITE / BIAS_CURVES / JOB).is_dir()
    assert (gamma_dir / JOB).is_dir()


def test_collection_checks_each_grid_plan(site):
    root = Path(site[SITE_PATH])
    for scan in ("nsb", "proton"):
        write_submission(root / scan)
        plan = root / scan / "submission-plan.json"
        plan.write_text(json.dumps({"job_ids": [JOB]}), encoding=UTF_8)
    assert production._check_completed_submissions(root) == [JOB, JOB]
    plan.write_text(json.dumps({"job_ids": [JOB, "job-000002"]}), encoding=UTF_8)
    with pytest.raises(ValueError, match=r"Incomplete planned jobs.*job-000002"):
        production._check_completed_submissions(root)
    plan.write_text("{}", encoding=UTF_8)
    with pytest.raises(ValueError, match="No jobs in submission plan"):
        production._check_completed_submissions(root)
