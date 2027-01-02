"""Tests for the run script of a calibration light source built from a simulation chain."""

import dataclasses
import gzip
import subprocess
from pathlib import Path

import pytest

from simtools.chain import light_emission_runner, sim_telarray_stage, stages
from simtools.chain.chain_spec import SimulationChain, parse_chain
from simtools.chain.sim_telarray_stage import LightSimTelArrayStage
from simtools.runtime import software_catalog
from simtools.simtel.light_emission_config_writer import LightEmissionConfigWriter

OBDEECT_FLASHER_CHAIN = [
    "obdeect_flasher",
    "obdeect_optics",
    "stream_to_simtel",
    "sim_telarray:bypass_optics=camera_entrance",
]
OBDEECT_ILLUMINATOR_CHAIN = [
    "obdeect_illuminator",
    "obdeect_atmosphere",
    "obdeect_optics",
    "stream_to_simtel",
    "sim_telarray:bypass_optics=camera_only",
]
STANDARD_CHAIN = ["light_emission", "sim_telarray"]
# The method itself; the light_simulation fixture replaces it on the class.
MAKE_COMMAND = LightEmissionConfigWriter.make_command


@pytest.mark.parametrize(
    "items", [OBDEECT_FLASHER_CHAIN, OBDEECT_ILLUMINATOR_CHAIN, STANDARD_CHAIN]
)
def test_light_chains_are_valid(items):
    chain = parse_chain(items)
    light_emission_runner.check_light_chain(chain)
    assert chain.source == stages.LIGHT_SOURCE


@pytest.mark.parametrize(
    "chain_stages",
    [
        ("corsika", "sim_telarray"),
        ("sim_telarray",),
    ],
)
def test_check_light_chain_rejects_chains_without_light_source(chain_stages):
    chain = SimulationChain(chain_stages)
    with pytest.raises(ValueError, match="starts with a light-source stage"):
        light_emission_runner.check_light_chain(chain)


def test_stage_inputs(light_simulation):
    light_simulation.light_emission_config["telescopes"] = ["LSTN-01", "LSTN-02"]
    chain = parse_chain(STANDARD_CHAIN)
    inputs = light_emission_runner.stage_inputs(light_simulation, chain)
    assert inputs.calibration is light_simulation
    assert inputs.chain is chain
    assert inputs.args["telescope"] == "MSTN-04"
    assert inputs.args["light_source"] == "MSFx-FlashCam"
    assert inputs.options_of("sim_telarray")["bypass_optics"] == "none"
    assert inputs.stages == ("light_emission", "sim_telarray")
    (array,) = inputs.array_models
    assert list(array.telescope_models) == ["MSTN-04"]
    assert (array.site, array.model_version) == ("North", "6.0.2")
    assert array.sim_telarray_seed.seed_string == "11,13"
    assert (array.run_seeds.instrument, array.run_seeds.simulation) == (11, 13)
    (pointing,) = inputs.simulation_parameters
    assert (pointing.zenith_angle, pointing.azimuth_angle) == (0.0, 0.0)
    assert inputs.shower_configurations == ()


def test_chain_script_runs_stages_in_order(light_simulation, tmp_test_directory):
    script = tmp_test_directory / "chain.sh"
    light_emission_runner.write_chain_script(light_simulation, STANDARD_CHAIN, script)
    lines = script.read_text(encoding="utf-8").splitlines()
    assert lines[:3] == ["#!/usr/bin/env bash", "set -e", "set -o pipefail"]
    iact_file = tmp_test_directory / "iact_output.dat"
    assert lines[3] == f"ff-1m -o {iact_file}"
    assert lines[4] == (
        f"[ -s '{iact_file}' ] || {{ echo 'LightEmission did not produce IACT file' >&2; exit 1; }}"
    )
    assert "-C Bypass_Optics=1" in lines[5]
    assert f"-C input_file={iact_file}" in lines[5]
    assert lines[6] == f"rm -f '{iact_file}'"
    assert len(lines) == 7


def test_chain_script_rejects_shower_chain(light_simulation, tmp_test_directory):
    with pytest.raises(ValueError, match="starts with a light-source stage"):
        light_emission_runner.write_chain_script(
            light_simulation, ["corsika", "sim_telarray"], tmp_test_directory / "chain.sh"
        )


def test_build_chain_runner_has_one_instance_per_stage(light_simulation):
    runner = light_emission_runner.build_chain_runner(light_simulation, STANDARD_CHAIN)
    assert [len(instances) for instances in runner.stages] == [1, 1]


@pytest.mark.parametrize(
    ("short", "full", "bypass_optics"),
    [
        (
            ["obdeect_flasher", "obdeect_optics", "sim_telarray:bypass_optics=camera_entrance"],
            ("obdeect_flasher", "obdeect_optics", "stream_to_simtel", "sim_telarray"),
            "camera_entrance",
        ),
        (
            [
                "obdeect_illuminator",
                "obdeect_atmosphere",
                "obdeect_optics",
                "stream_to_simtel",
                "sim_telarray:bypass_optics=camera_only",
            ],
            (
                "obdeect_illuminator",
                "obdeect_atmosphere",
                "obdeect_optics",
                "stream_to_simtel",
                "sim_telarray",
            ),
            "camera_only",
        ),
    ],
)
def test_light_chains_with_explicit_converters(short, full, bypass_optics):
    chain = parse_chain(short)
    light_emission_runner.check_light_chain(chain)
    assert chain.stages == full
    assert chain.stage_options("sim_telarray")["bypass_optics"] == bypass_optics


def test_chain_items(light_simulation):
    default = list(software_catalog.default_chain(software_catalog.LIGHT_SOURCE))
    assert light_emission_runner.chain_items(light_simulation) == default
    light_simulation.light_emission_config["simulation_software"] = []
    assert light_emission_runner.chain_items(light_simulation) == default
    light_simulation.light_emission_config["simulation_software"] = "light_emission"
    assert light_emission_runner.chain_items(light_simulation) == ["light_emission"]
    light_simulation.light_emission_config["simulation_software"] = tuple(OBDEECT_FLASHER_CHAIN)
    assert light_emission_runner.chain_items(light_simulation) == OBDEECT_FLASHER_CHAIN


def test_prepare_run_writes_chain_script(light_simulation, tmp_test_directory):
    tmp_test_directory = Path(tmp_test_directory)
    script = tmp_test_directory / "sub_script.sh"
    light_simulation.submission_files.get_file_name.side_effect = lambda file_type: script
    assert light_emission_runner.prepare_run(light_simulation) == script
    lines = script.read_text(encoding="utf-8").splitlines()
    assert lines[3] == f"ff-1m -o {tmp_test_directory / 'iact_output.dat'}"
    assert "-C Bypass_Optics=1" in lines[5]


def test_reuse_or_clear_output_without_output_simulates(light_simulation, mocker):
    validate = mocker.patch.object(light_emission_runner, "validate_simulations")
    light_simulation.runner_service.get_file_name.side_effect = lambda file_type: (
        Path("missing") / f"{file_type}.simtel.zst"
    )
    assert light_emission_runner.reuse_or_clear_output(light_simulation) is False
    validate.assert_not_called()


SIM_TELARRAY_LOG = "Finished.\nSim_telarray finished at 12:00\n"


def _write_light_output(path):
    """Write a sim_telarray-format output of one telescope with one event."""
    from obdeect.camera import _core
    from zstandard import ZstdCompressor

    from tests.unit_tests.builders.obdeect_camera import export_camera_model

    config = {
        "telescopes": [{"telescope": 1, "x": 0.0, "y": 0.0, "z": 0.0}],
        "groups": [{"telescopes": [1], "multiplicity": 1, "window": 1.0}],
        "pointing_azimuth": 0.0,
        "pointing_zenith": 0.0,
    }
    plain = path.with_name(f"{path.name}.plain")
    writer = _core.EventioWriter(str(plain))
    try:
        writer.write_run(11, 0, "", "", config)
        writer.write_telescope(export_camera_model(), 1)
        writer.write_event(
            1,
            config,
            [{"telescope": 1, "triggered": False, "time_origin": 0.0, "delay": 0.0}],
            [],
        )
    finally:
        writer.close()
    data = plain.read_bytes()
    plain.unlink()
    path.write_bytes(ZstdCompressor().compress(data) if path.suffix == ".zst" else data)


def _sim_telarray_run(light_simulation, directory, output_name, log_name="full_simulation.log"):
    """Return the output and log paths of a default-chain run in a directory."""
    output = directory / output_name
    log = directory / log_name
    light_simulation.runner_service.get_file_name.side_effect = lambda file_type: {
        "sim_telarray_output": output,
        "sim_telarray_log": log,
    }[file_type]
    return output, log


def test_reuse_or_clear_output_reuses_complete_output(light_simulation, tmp_test_directory):
    output, log = _sim_telarray_run(
        light_simulation, Path(tmp_test_directory), "full_simulation.simtel.zst"
    )
    _write_light_output(output)
    log.write_text(SIM_TELARRAY_LOG, encoding="utf-8")

    assert light_emission_runner.reuse_or_clear_output(light_simulation) is True
    assert output.exists()
    assert log.exists()


@pytest.mark.parametrize("output_name", ["empty.simtel.zst", "truncated.simtel"])
def test_reuse_or_clear_output_removes_empty_or_truncated_output_with_complete_log(
    light_simulation, tmp_test_directory, output_name
):
    """A successful-looking log does not make a zero-byte or truncated output complete."""
    output, log = _sim_telarray_run(light_simulation, Path(tmp_test_directory), output_name)
    log.write_text(SIM_TELARRAY_LOG, encoding="utf-8")
    if output_name.startswith("empty"):
        output.touch()
    else:
        _write_light_output(output)
        output.write_bytes(output.read_bytes()[:-1])

    assert light_emission_runner.reuse_or_clear_output(light_simulation) is False
    assert not output.exists()
    assert not log.exists()


@pytest.mark.parametrize(
    "log_content",
    [SIM_TELARRAY_LOG.encode(), b"\x1f\x8b\x08\x00" + bytes(6) + b"\xff" * 20],
    ids=["not-gzipped", "corrupt-deflate-stream"],
)
def test_reuse_or_clear_output_removes_output_with_corrupt_gzipped_log(
    light_simulation, tmp_test_directory, log_content
):
    output, log = _sim_telarray_run(
        light_simulation,
        Path(tmp_test_directory),
        "full_simulation.simtel.zst",
        log_name="full_simulation.log.gz",
    )
    _write_light_output(output)
    log.write_bytes(log_content)

    assert light_emission_runner.reuse_or_clear_output(light_simulation) is False
    assert not output.exists()
    assert not log.exists()


def test_reuse_or_clear_output_removes_incomplete_sim_telarray_output(
    light_simulation, tmp_test_directory, mocker, caplog
):
    """Stale output of a failed or interrupted attempt must not block a rerun."""
    tmp_test_directory = Path(tmp_test_directory)
    output = tmp_test_directory / "full_simulation.simtel.zst"
    log = tmp_test_directory / "full_simulation.log"
    output.touch()
    log.touch()
    light_simulation.runner_service.get_file_name.side_effect = lambda file_type: {
        "sim_telarray_output": output,
        "sim_telarray_log": log,
    }[file_type]
    mocker.patch.object(
        light_emission_runner.simtel_output_validation,
        "validate_sim_telarray",
        side_effect=ValueError("truncated"),
    )

    with caplog.at_level("WARNING"):
        assert light_emission_runner.reuse_or_clear_output(light_simulation) is False
    assert not output.exists()
    assert not log.exists()
    assert "Incomplete sim_telarray output" in caplog.text


def test_reuse_or_clear_output_keeps_output_on_read_error(
    light_simulation, tmp_test_directory, mocker
):
    """A failed read is not evidence of an incomplete run: keep the files and propagate."""
    tmp_test_directory = Path(tmp_test_directory)
    output = tmp_test_directory / "full_simulation.simtel.zst"
    log = tmp_test_directory / "full_simulation.log"
    output.touch()
    log.touch()
    light_simulation.runner_service.get_file_name.side_effect = lambda file_type: {
        "sim_telarray_output": output,
        "sim_telarray_log": log,
    }[file_type]
    mocker.patch.object(
        light_emission_runner.simtel_output_validation,
        "validate_sim_telarray",
        side_effect=PermissionError("denied"),
    )

    with pytest.raises(PermissionError, match="denied"):
        light_emission_runner.reuse_or_clear_output(light_simulation)
    assert output.exists()
    assert log.exists()


def test_reuse_or_clear_output_removes_incomplete_chain_output(
    light_simulation, tmp_test_directory
):
    tmp_test_directory = Path(tmp_test_directory)
    camera_output = tmp_test_directory / "camera.simtel"
    sim_telarray_log = tmp_test_directory / "sim_telarray.log"
    camera_output.touch()  # empty output of an interrupted chain
    sim_telarray_log.touch()
    light_simulation.light_emission_config["simulation_software"] = [
        "obdeect_flasher",
        "obdeect_optics",
        "obdeect_camera",
    ]
    light_simulation.runner_service.get_file_name.side_effect = lambda file_type: {
        "obdeect_camera_events": camera_output,
        "sim_telarray_log": sim_telarray_log,
    }[file_type]

    assert light_emission_runner.reuse_or_clear_output(light_simulation) is False
    assert not camera_output.exists()
    assert sim_telarray_log.exists()  # the log belongs to sim_telarray chains only


def test_simulate_runs_the_script_of_the_chain(light_simulation, tmp_test_directory, mocker):
    tmp_test_directory = Path(tmp_test_directory)
    script = tmp_test_directory / "chain.sh"
    light_simulation.submission_files.get_file_name.side_effect = lambda file_type: (
        script if file_type == "sub_script" else tmp_test_directory / f"{file_type}.log"
    )
    run_command = mocker.patch("simtools.job_execution.execution.run_command")

    light_emission_runner.simulate(light_simulation)

    assert script.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash")
    run_command.assert_called_once_with(
        script,
        stdout=tmp_test_directory / "sub_out.log",
        stderr=tmp_test_directory / "sub_err.log",
    )


def test_validate_light_source_camera_output(light_simulation, tmp_test_directory):
    tmp_test_directory = Path(tmp_test_directory)
    output = tmp_test_directory / "camera.simtel.zst"
    light_simulation.runner_service.get_file_name.side_effect = lambda **kwargs: output
    light_simulation.light_emission_config["simulation_software"] = [
        "obdeect_flasher",
        "obdeect_optics",
        "obdeect_camera:analog_step_ns=0.5",
    ]
    output.write_bytes(b"events")
    with pytest.raises(ValueError, match="Invalid obdeect camera output"):
        light_emission_runner.validate_simulations(light_simulation)
    assert light_simulation.runner_service.get_file_name.call_args.kwargs == {
        "file_type": "obdeect_camera_events"
    }
    output.unlink()
    with pytest.raises(ValueError, match="produced no output file"):
        light_emission_runner.validate_simulations(light_simulation)


def test_validate_light_source_camera_output_rejects_wrong_telescope_mapping(
    light_simulation, tmp_test_directory
):
    tmp_test_directory = Path(tmp_test_directory)
    from obdeect.camera import _core

    from tests.unit_tests.builders.obdeect_camera import export_camera_model

    output = tmp_test_directory / "camera.simtel"
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(
            11,
            0,
            "",
            "",
            {
                "telescopes": [{"telescope": 2, "x": 0.0, "y": 0.0, "z": 0.0}],
                "groups": [],
                "pointing_azimuth": 0.0,
                "pointing_zenith": 0.0,
            },
        )
        writer.write_telescope(export_camera_model(), 2)
    finally:
        writer.close()

    light_simulation.runner_service.get_file_name.side_effect = lambda **kwargs: output
    light_simulation.light_emission_config["simulation_software"] = [
        "obdeect_flasher",
        "obdeect_optics",
        "obdeect_camera:analog_step_ns=0.5",
    ]
    with pytest.raises(ValueError, match=r"telescope IDs \[2\].*configured IDs \[1\]"):
        light_emission_runner.validate_simulations(light_simulation)


@pytest.mark.parametrize("failing_stage", ["emission", "simtel"])
def test_chain_script_preserves_pipeline_failure(
    light_simulation, tmp_test_directory, monkeypatch, failing_stage
):
    tmp_test_directory = Path(tmp_test_directory)
    iact_file = tmp_test_directory / "iact_output.dat"
    iact_file.write_bytes(b"photon stream")
    log_file = tmp_test_directory / "diagnostics.log.gz"
    failing_command = f"(echo diagnostic >&2; exit 7) 2>&1 | gzip > '{log_file}'"
    monkeypatch.setattr(
        LightEmissionConfigWriter,
        "make_command",
        lambda self, _: failing_command if failing_stage == "emission" else "true",
    )
    monkeypatch.setattr(
        LightSimTelArrayStage,
        "make_run_command",
        lambda self, input_file=None: failing_command if failing_stage == "simtel" else "true",
    )
    script = tmp_test_directory / "chain.sh"
    light_emission_runner.write_chain_script(light_simulation, STANDARD_CHAIN, script)

    result = subprocess.run(["bash", str(script)], capture_output=True, check=False, timeout=10)

    assert result.returncode == 7
    assert iact_file.read_bytes() == b"photon stream"
    with gzip.open(log_file, "rt", encoding="utf-8") as handle:
        assert handle.read() == "diagnostic\n"


@pytest.mark.parametrize("write_hdata", [False, True])
@pytest.mark.parametrize("failing_stage", [None, "emission", "simtel"])
def test_chain_script_separates_diagnostics(
    light_simulation, tmp_test_directory, monkeypatch, failing_stage, write_hdata
):
    tmp_test_directory = Path(tmp_test_directory)
    root = tmp_test_directory / "simulation with spaces"
    source = root / "LightEmission" / "ff-1m"
    source.parent.mkdir(parents=True)
    simtel = root / "bin" / "simtel"
    simtel.parent.mkdir(parents=True)
    for stage, executable in (("emission", source), ("simtel", simtel)):
        exit_code = 7 if stage == failing_stage else 0
        executable.write_text(
            f"#!/usr/bin/env bash\necho '{stage} stdout'\necho '{stage} stderr' >&2\n"
            f"exit {exit_code}\n",
            encoding="utf-8",
        )
        executable.chmod(0o755)
    file_names = {
        "iact_output": root / "photons.iact",
        "light_emission_log": root / "emission.log.gz",
        "light_emission_resources": root / "emission.resources.json",
        "sim_telarray_log": root / "simtel.log.gz",
        "sim_telarray_resources": root / "simtel.resources.json",
        "sim_telarray_output": root / "events.simtel.gz",
        "sim_telarray_histogram": root / "events.hdata.gz",
    }
    file_names["iact_output"].write_bytes(b"photon stream")
    light_simulation.runner_service.get_file_name.side_effect = lambda file_type, run_number=None: (
        file_names[file_type]
    )
    light_simulation.telescope_model.config_file_directory = root
    light_simulation.telescope_model.config_file_path = root / "telescope.cfg"
    light_simulation.context = light_simulation.context.replace(
        software=dataclasses.replace(
            light_simulation.context.software,
            sim_telarray_root=root,
            sim_telarray_executable_name="simtel",
        ),
        args={"write_hdata": write_hdata},
    )
    monkeypatch.setattr(LightEmissionConfigWriter, "make_command", MAKE_COMMAND)
    monkeypatch.setattr(LightEmissionConfigWriter, "get_site_command", lambda *args: [])
    monkeypatch.setattr(LightEmissionConfigWriter, "get_light_source_command", lambda self: [])
    monkeypatch.setattr(sim_telarray_stage, "sim_telarray_env_as_string", lambda: "")
    script = tmp_test_directory / "chain.sh"
    light_emission_runner.write_chain_script(light_simulation, STANDARD_CHAIN, script)
    command = script.read_text(encoding="utf-8")
    histogram = file_names["sim_telarray_histogram"] if write_hdata else "/dev/null"
    assert f"histogram_file={histogram}" in command

    result = subprocess.run(["bash", str(script)], capture_output=True, check=False, timeout=20)

    assert result.returncode == (7 if failing_stage else 0), result.stderr.decode()
    assert file_names["iact_output"].exists() is (failing_stage is not None)
    for stage in ("emission", "simtel"):
        stdout_file = root / f"{stage}.log.gz"
        stderr_file = root / f"{stage}.err.gz"
        if failing_stage == "emission" and stage == "simtel":
            assert not stdout_file.exists()
            assert not stderr_file.exists()
            continue
        with gzip.open(stdout_file, "rt", encoding="utf-8") as handle:
            assert handle.read() == f"{stage} stdout\n"
        with gzip.open(stderr_file, "rt", encoding="utf-8") as handle:
            assert handle.read() == f"{stage} stderr\n"
