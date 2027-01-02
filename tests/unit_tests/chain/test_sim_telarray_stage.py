"""Tests for the sim_telarray simulation stage."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import astropy.units as u
import pytest
from astropy.table import Column, Table

from simtools.chain.chain_spec import parse_chain
from simtools.chain.sim_telarray_stage import (
    LightSimTelArrayStage,
    _zero_transmission,
    bypass_level,
)
from simtools.chain.stages import STDIN, StageInputs, StreamTo, get_stage_class
from simtools.simtel.simtel_runner import OpticsBypass

CAMERA_PHOTONS_IACT = "camera_photons_iact"
CHERENKOV_PHOTONS = "cherenkov_photons"
LIGHT_EMISSION_PHOTONS = "light_emission_photons"
ATMOSPHERIC_EXTINCTION = "atmospheric_extinction"
MIRROR_REFLECTIVITY = "mirror_reflectivity"
QUANTUM_EFFICIENCY = "quantum_efficiency"
TELESCOPE_TRANSMISSION = "telescope_transmission"
SimTelArrayStage = get_stage_class("sim_telarray")

ALL_FACTORS = frozenset(
    {ATMOSPHERIC_EXTINCTION, MIRROR_REFLECTIVITY, TELESCOPE_TRANSMISSION, QUANTUM_EFFICIENCY}
)
#: Air-shower chains by bypass mode (the photons of the source reach sim_telarray through
#: the atmosphere and optics stages unless sim_telarray applies its own optics).
CORSIKA_OPTICS_SIM_TELARRAY = ("corsika", "sim_telarray")
CAMERA_ONLY_SHOWER = (
    "corsika",
    "obdeect_atmosphere",
    "obdeect_optics",
    "sim_telarray:bypass_optics=camera_only",
)
CAMERA_ENTRANCE_SHOWER = (
    "corsika",
    "obdeect_atmosphere",
    "obdeect_optics",
    "sim_telarray:bypass_optics=camera_entrance",
)
CAMERA_ENTRANCE_NO_EXTINCTION = (
    "corsika",
    "obdeect_optics",
    "sim_telarray:bypass_optics=camera_entrance",
)


class _Telescope:
    """Telescope model with the mirror class of the bypass level and a camera transmission."""

    def __init__(self, mirror_class, camera_transmission=1.0):
        self._mirror_class = mirror_class
        self._camera_transmission = camera_transmission

    def get_parameter_value(self, name):
        if name == "camera_transmission":
            return self._camera_transmission
        assert name == "mirror_class"
        return self._mirror_class


class _EnvelopeTelescope:
    """Telescope model with a QE table, the parts of a model the envelope reads."""

    def __init__(self, name):
        self.name = name
        self.parameters = {"quantum_efficiency": {"value": "qe.ecsv", "instrument": name}}
        self._table = Table(
            {
                "wavelength": Column([300.0, 500.0], unit="nm"),
                "efficiency": [0.2, 0.4],
            }
        )

    def get_parameter_table(self, parameter_name):
        assert parameter_name == "quantum_efficiency"
        return self._table

    def get_parameter_value(self, parameter_name):
        assert parameter_name == "qe_variation"
        return 0.063


@pytest.fixture
def sim_telarray_stage(corsika_config_mock_array_model):
    return SimTelArrayStage(
        simulation_parameters=corsika_config_mock_array_model.simulation_parameters,
        array_model=corsika_config_mock_array_model.array_model,
        label="test-sim-telarray-stage",
        context=corsika_config_mock_array_model.context,
    )


def _inputs(config, items):
    """Return the stage inputs of one array model for a chain."""
    return StageInputs(
        array_models=(config.array_model,),
        simulation_parameters=(config.simulation_parameters,),
        shower_configurations=(),
        args={},
        context=config.context,
        chain=parse_chain(items),
    )


def _light_inputs(light_simulation, items):
    """Return the stage inputs of a light-emission run for a chain."""
    return StageInputs(
        array_models=(),
        simulation_parameters=(),
        shower_configurations=(),
        args={},
        context=light_simulation.context,
        chain=parse_chain(items),
        calibration=light_simulation,
    )


def _set_mirror_classes(array_model, mirror_classes):
    array_model.telescope_models = {
        f"tel-{index}": _Telescope(mirror_class)
        for index, mirror_class in enumerate(mirror_classes)
    }


def test_instances_one_per_array_model(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model
    inputs = StageInputs(
        array_models=(config.array_model,) * 2,
        simulation_parameters=(config.simulation_parameters,) * 2,
        shower_configurations=(),
        args={},
        context=config.context,
        chain=parse_chain(CORSIKA_OPTICS_SIM_TELARRAY),
    )

    assert len(SimTelArrayStage.instances(inputs, label="test")) == 2


def test_prepare_with_input_file(sim_telarray_stage, mocker):
    mocker.patch.object(
        sim_telarray_stage, "make_run_command", return_value=["sim_telarray", "command"]
    )
    sim_telarray_stage.file_list = {}

    lines = sim_telarray_stage.prepare(run_number=1, input_file="input.corsika")

    assert len(lines) == 1
    assert "sim_telarray command" in lines[0]
    assert "input.corsika" in lines[0]
    assert "SIM_TELARRAY_CONFIG_PATH" in lines[0]


def test_prepare_reading_stream(sim_telarray_stage):
    lines = sim_telarray_stage.prepare(run_number=1, input_file=STDIN)

    assert len(lines) == 1
    assert "bin/sim_telarray" in lines[0]
    assert "-C show=all" in lines[0]
    assert "--input-file" not in lines[0]


def test_prepare_reading_stream_lists_resources(sim_telarray_stage):
    lines = sim_telarray_stage.prepare(run_number=1, input_file=STDIN)

    resources = sim_telarray_stage.file_list["sim_telarray_resources"]
    assert resources == sim_telarray_stage.runner_service.get_file_name(
        file_type="sim_telarray_resources", run_number=1
    )
    assert str(resources) in lines[0]


def test_prepare_rejects_streamed_output(sim_telarray_stage):
    with pytest.raises(ValueError, match="sim_telarray output can only be written"):
        sim_telarray_stage.prepare(run_number=1, input_file=STDIN, output=StreamTo(("x",)))


def test_output_file_environment_resources(sim_telarray_stage):
    assert "sim_telarray" in str(sim_telarray_stage.output_file(1))
    assert sim_telarray_stage.environment() == {"SIM_TELARRAY_CONFIG_PATH": ""}
    assert sim_telarray_stage.get_resources(runtime=1.5)["runtime"] == pytest.approx(1.5)


def test_environment_includes_photoelectron_override(sim_telarray_stage):
    sim_telarray_stage.context = sim_telarray_stage.context.replace(
        args={"max_photoelectrons": 12345}
    )
    assert sim_telarray_stage.environment() == {
        "SIM_TELARRAY_CONFIG_PATH": "",
        "MAX_PHOTOELECTRONS": "12345",
    }


def test_consumes_photons_of_its_source(sim_telarray_stage):
    assert SimTelArrayStage.consumes == (
        CHERENKOV_PHOTONS,
        CAMERA_PHOTONS_IACT,
        LIGHT_EMISSION_PHOTONS,
    )
    assert sim_telarray_stage.bypass.level is None


def test_prepare_without_options_has_no_bypass_option(sim_telarray_stage):
    lines = sim_telarray_stage.prepare(run_number=1, input_file=STDIN)

    assert "Bypass_Optics" not in lines[0]
    assert "-DOBDEECT_WINDOWS" not in lines[0]


def test_prepare_sets_bypass_optics_before_show_all(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model
    stage = SimTelArrayStage(
        simulation_parameters=config.simulation_parameters,
        array_model=config.array_model,
        label="test-bypass",
        context=config.context,
        bypass=OpticsBypass(level=2),
    )

    lines = stage.prepare(run_number=1, input_file=STDIN)

    assert "-C Bypass_Optics=2 -C show=all -" in lines[0]


def test_prepare_reads_zero_transmission_table_before_show_all(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model
    stage = SimTelArrayStage(
        simulation_parameters=config.simulation_parameters,
        array_model=config.array_model,
        label="test-zero-transmission",
        context=config.context,
        bypass=OpticsBypass(level=1),
        atmospheric_transmission="/results/atmosphere/atmosphere-zero-transmission.dat",
    )

    lines = stage.prepare(run_number=1, input_file=STDIN)

    assert (
        "-C Bypass_Optics=1 -C atmospheric_transmission="
        "/results/atmosphere/atmosphere-zero-transmission.dat -C show=all -"
    ) in lines[0]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, ALL_FACTORS),
        ({"bypass_optics": "none"}, ALL_FACTORS),
        ({"bypass_optics": "camera_entrance"}, {QUANTUM_EFFICIENCY, ATMOSPHERIC_EXTINCTION}),
        ({"bypass_optics": "camera_only"}, {QUANTUM_EFFICIENCY}),
    ],
)
def test_applied_factors_by_bypass_mode(options, expected):
    assert SimTelArrayStage.spec.applied_factors(options) == frozenset(expected)


def test_neutral_atmosphere_option_is_rejected():
    with pytest.raises(
        ValueError, match=r"Unknown option\(s\) \['neutral_atmosphere'\] of stage 'sim_telarray'"
    ):
        SimTelArrayStage.spec.applied_factors(
            {"bypass_optics": "camera_entrance", "neutral_atmosphere": True}
        )


@pytest.mark.parametrize(
    ("options", "upstream", "expected"),
    [
        (
            {"bypass_optics": "camera_entrance"},
            frozenset({ATMOSPHERIC_EXTINCTION}),
            {QUANTUM_EFFICIENCY},
        ),
        (
            {"bypass_optics": "camera_entrance"},
            frozenset(),
            {QUANTUM_EFFICIENCY, ATMOSPHERIC_EXTINCTION},
        ),
        (
            {"bypass_optics": "camera_only"},
            frozenset({ATMOSPHERIC_EXTINCTION}),
            {QUANTUM_EFFICIENCY},
        ),
    ],
)
def test_applied_factors_extinction_moves_to_upstream_stage(options, upstream, expected):
    assert SimTelArrayStage.spec.applied_factors(options, upstream=upstream) == frozenset(expected)


@pytest.mark.parametrize("value", ["bogus", 2])
def test_chain_rejects_unknown_bypass_mode(value):
    with pytest.raises(ValueError, match="bypass_optics"):
        parse_chain(["corsika", f"sim_telarray:bypass_optics={value}"])


def test_bypass_level_none_is_sim_telarray_optics():
    assert bypass_level("none", {}) is None


def test_bypass_level_camera_only_is_level_three():
    assert bypass_level("camera_only", {}) == 3


@pytest.mark.parametrize(("mirror_class", "level"), [(1, 1), (2, 2)])
def test_bypass_level_camera_entrance_from_mirror_class(mirror_class, level):
    telescopes = {"tel-0": _Telescope(mirror_class), "tel-1": _Telescope(mirror_class)}

    assert bypass_level("camera_entrance", telescopes) == level


def test_bypass_level_camera_entrance_rejects_mixed_mirror_classes():
    telescopes = {"single": _Telescope(1), "dual": _Telescope(2)}

    with pytest.raises(ValueError, match="share one mirror class"):
        bypass_level("camera_entrance", telescopes)


@pytest.mark.parametrize(
    ("items", "mirror_classes", "expected"),
    [
        (CORSIKA_OPTICS_SIM_TELARRAY, (1, 1), None),
        (CAMERA_ONLY_SHOWER, (1, 1), 3),
        (CAMERA_ENTRANCE_NO_EXTINCTION, (1, 1), 1),
        (CAMERA_ENTRANCE_NO_EXTINCTION, (2, 2), 2),
    ],
)
def test_instances_bypass_level_from_chain(
    corsika_config_mock_array_model, items, mirror_classes, expected
):
    config = corsika_config_mock_array_model
    _set_mirror_classes(config.array_model, mirror_classes)

    (stage,) = SimTelArrayStage.instances(_inputs(config, items))

    assert stage.bypass.level == expected


@pytest.mark.parametrize("optics", ["obdeect_optics", "obdeect_optics:camera_window=flat"])
def test_camera_window_in_sim_telarray_command(corsika_config_mock_array_model, optics):
    config = corsika_config_mock_array_model
    _set_mirror_classes(config.array_model, (1, 1))
    chain = ("corsika", optics, "sim_telarray:bypass_optics=camera_entrance")
    (stage,) = SimTelArrayStage.instances(_inputs(config, chain))
    command = stage.prepare(run_number=1, input_file=STDIN)[0]
    assert ("-DOBDEECT_WINDOWS" in command) == (optics == "obdeect_optics")


@pytest.mark.parametrize(
    ("items", "camera_transmission", "expected"),
    [
        (CAMERA_ENTRANCE_NO_EXTINCTION, 0.9, True),
        (CAMERA_ONLY_SHOWER, 0.9, True),
        (CAMERA_ENTRANCE_NO_EXTINCTION, 1.0, False),
        (CORSIKA_OPTICS_SIM_TELARRAY, 0.9, False),
    ],
)
def test_instances_camera_transmission_unity_follows_trace(
    corsika_config_mock_array_model, items, camera_transmission, expected
):
    # sim_telarray runs with camera_transmission = 1 when the trace applied the factor.
    config = corsika_config_mock_array_model
    _set_mirror_classes(config.array_model, (1, 1))
    for telescope in config.array_model.telescope_models.values():
        telescope._camera_transmission = camera_transmission

    (stage,) = SimTelArrayStage.instances(_inputs(config, items))

    assert stage.bypass.camera_transmission_unity is expected


def test_instances_camera_entrance_rejects_mixed_mirror_classes(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model
    _set_mirror_classes(config.array_model, (1, 2))

    with pytest.raises(ValueError, match="share one mirror class"):
        SimTelArrayStage.instances(_inputs(config, CAMERA_ENTRANCE_NO_EXTINCTION))


def test_chain_without_bypass_mode_3_does_not_probe_sim_telarray(
    corsika_config_mock_array_model, mocker
):
    run = mocker.patch(
        "subprocess.run",
        return_value=SimpleNamespace(stdout="Release: 2024.271.0 from 2024-09-27\n", stderr=""),
    )
    config = corsika_config_mock_array_model
    _set_mirror_classes(config.array_model, (2,))

    (stage,) = SimTelArrayStage.instances(_inputs(config, CORSIKA_OPTICS_SIM_TELARRAY))
    SimTelArrayStage.instances(_inputs(config, CAMERA_ENTRANCE_NO_EXTINCTION))

    run.assert_not_called()
    assert stage.bypass.level is None


@pytest.mark.parametrize(
    ("items", "zero_table"),
    [
        (CAMERA_ENTRANCE_SHOWER, True),
        (CAMERA_ONLY_SHOWER, False),
        (CORSIKA_OPTICS_SIM_TELARRAY, False),
        (CAMERA_ENTRANCE_NO_EXTINCTION, False),
    ],
)
def test_instances_zero_transmission_follows_upstream_extinction(
    corsika_config_mock_array_model, items, zero_table
):
    config = corsika_config_mock_array_model
    _set_mirror_classes(config.array_model, (1,))

    with patch(
        "simtools.chain.sim_telarray_stage._zero_transmission", return_value="zero.dat"
    ) as zero:
        (stage,) = SimTelArrayStage.instances(_inputs(config, items))

    if zero_table:
        zero.assert_called_once_with(config.array_model.site_model, config.context)
        assert stage.atmospheric_transmission == "zero.dat"
    else:
        zero.assert_not_called()
        assert stage.atmospheric_transmission is None


@pytest.mark.parametrize(
    ("items", "min_photons"), [(CAMERA_ONLY_SHOWER, 0), (CORSIKA_OPTICS_SIM_TELARRAY, None)]
)
def test_instances_thinned_upstream_sets_min_photons_zero(
    corsika_config_mock_array_model, items, min_photons
):
    config = corsika_config_mock_array_model

    (stage,) = SimTelArrayStage.instances(_inputs(config, items))

    assert stage.min_photons == min_photons


@pytest.mark.parametrize(("atmosphere_option", "expected"), [("qe", True), ("none", False)])
def test_instances_efficiency_envelope_follows_atmosphere_option(
    corsika_config_mock_array_model, atmosphere_option, expected
):
    config = corsika_config_mock_array_model
    items = (
        "corsika",
        f"obdeect_atmosphere:efficiency_envelope={atmosphere_option}",
        "obdeect_optics",
        "sim_telarray:bypass_optics=camera_only",
    )

    (stage,) = SimTelArrayStage.instances(_inputs(config, items))

    assert stage.efficiency_envelope is expected


def test_instances_without_thinning_has_no_envelope(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model

    (stage,) = SimTelArrayStage.instances(_inputs(config, CORSIKA_OPTICS_SIM_TELARRAY))

    assert stage.efficiency_envelope is False


def test_prepare_with_envelope_points_sim_telarray_to_scaled_tables(
    corsika_config_mock_array_model, mocker, tmp_test_directory
):
    config = corsika_config_mock_array_model
    stage = SimTelArrayStage(
        simulation_parameters=config.simulation_parameters,
        array_model=config.array_model,
        label="test-envelope",
        context=config.context,
        efficiency_envelope=True,
    )
    stage.array_model = SimpleNamespace(
        model_version="6.0.0",
        telescope_models={"LSTN-01": _EnvelopeTelescope("LSTN-01")},
    )
    mocker.patch.object(stage, "make_run_command", return_value=["sim_telarray", "command"])
    stage.file_list = {}

    stage.prepare(run_number=2, input_file=STDIN)

    (directory,) = stage.include_directories
    assert directory.name == "qe-table"
    assert directory.parent.name == "6.0.0"
    assert directory.parent.parent.name == "run000002"
    (table,) = list(directory.glob("*.dat"))
    assert table.read_text(encoding="utf-8").splitlines()[0].startswith("100 ")


def test_prepare_without_envelope_sets_no_include_directories(sim_telarray_stage, mocker):
    mocker.patch.object(sim_telarray_stage, "make_run_command", return_value=["sim_telarray"])
    sim_telarray_stage.file_list = {}

    sim_telarray_stage.prepare(run_number=1, input_file=STDIN)

    assert sim_telarray_stage.include_directories == ()


@pytest.mark.parametrize("tag", ["v2025-11-30-rc", "development"])
def test_mode_3_checks_simtel_build_tag(corsika_config_mock_array_model, run_context, tag):
    (run_context.software.sim_telarray_path / "build_opts.yml").write_text(
        f"simtel_tag: {tag}\n", encoding="utf-8"
    )
    inputs = replace(
        _inputs(corsika_config_mock_array_model, CAMERA_ONLY_SHOWER), context=run_context
    )
    if tag == "v2025-11-30-rc":
        with pytest.raises(ValueError, match=r"incompatible.*v2025-11-30-rc"):
            SimTelArrayStage.instances(inputs)
    else:
        (stage,) = SimTelArrayStage.instances(inputs)
        assert stage.bypass.level == 3


def test_mode_3_warns_when_build_tag_unavailable(
    corsika_config_mock_array_model, run_context, caplog
):
    inputs = replace(
        _inputs(corsika_config_mock_array_model, CAMERA_ONLY_SHOWER), context=run_context
    )

    (stage,) = SimTelArrayStage.instances(inputs)

    assert stage.bypass.level == 3
    assert "build tag unavailable" in caplog.text


def test_light_instances_replace_array_stages(light_simulation):
    (stage,) = SimTelArrayStage.instances(
        _light_inputs(light_simulation, ("light_emission", "sim_telarray"))
    )
    assert isinstance(stage, LightSimTelArrayStage)
    assert stage.bypass.level is None
    assert stage.consumes == SimTelArrayStage.consumes
    assert stage.streams is False


@pytest.mark.parametrize(
    ("mirror_class", "items", "level"),
    [
        (0, ("obdeect_flasher", "obdeect_optics", "sim_telarray:bypass_optics=camera_entrance"), 1),
        (2, ("obdeect_flasher", "obdeect_optics", "sim_telarray:bypass_optics=camera_entrance"), 2),
        (0, ("light_emission", "sim_telarray"), None),
        (
            0,
            (
                "obdeect_illuminator",
                "obdeect_atmosphere",
                "obdeect_optics",
                "sim_telarray:bypass_optics=camera_only",
            ),
            3,
        ),
    ],
)
def test_light_instances_bypass_level_from_chain(light_simulation, mirror_class, items, level):
    light_simulation.telescope_model.get_parameter_value.return_value = mirror_class

    (stage,) = SimTelArrayStage.instances(_light_inputs(light_simulation, items))

    assert stage.bypass.level == level
    command = stage.prepare(1, input_file=Path("/in/camera.iact"))[0]
    assert ("-DOBDEECT_WINDOWS" in command) == ("obdeect_optics" in items)


def test_light_instances_zero_transmission_with_upstream_extinction(light_simulation):
    light_simulation.telescope_model.get_parameter_value.return_value = 0
    inputs = _light_inputs(
        light_simulation,
        (
            "obdeect_illuminator",
            "obdeect_atmosphere",
            "obdeect_optics",
            "sim_telarray:bypass_optics=camera_entrance",
        ),
    )
    with patch(
        "simtools.chain.sim_telarray_stage._zero_transmission", return_value="zero.dat"
    ) as zero:
        (stage,) = SimTelArrayStage.instances(inputs)
    zero.assert_called_once_with(light_simulation.site_model, light_simulation.context)
    assert stage.atmospheric_transmission == "zero.dat"
    assert stage.bypass.level == 1


def test_light_instances_keep_site_table_without_upstream_extinction(light_simulation):
    light_simulation.telescope_model.get_parameter_value.return_value = 0
    (stage,) = SimTelArrayStage.instances(
        _light_inputs(
            light_simulation,
            ("obdeect_flasher", "obdeect_optics", "sim_telarray:bypass_optics=camera_entrance"),
        )
    )
    assert stage.atmospheric_transmission is None


@pytest.mark.parametrize(("camera_window", "traced_windows"), [("sphere", True), ("flat", False)])
def test_flasher_chain_with_optics_traces_windows_and_camera_transmission(
    light_simulation, camera_window, traced_windows
):
    # The flasher photons are traced by obdeect_optics, as the photons of an air shower.
    parameters = {"mirror_class": 0, "camera_transmission": 0.9}
    light_simulation.telescope_model.get_parameter_value.side_effect = parameters.get
    items = (
        "obdeect_flasher",
        f"obdeect_optics:camera_window={camera_window}",
        "sim_telarray:bypass_optics=camera_entrance",
    )

    (stage,) = SimTelArrayStage.instances(_light_inputs(light_simulation, items))

    assert stage.bypass.level == 1
    assert stage.bypass.traced_windows is traced_windows
    assert stage.bypass.camera_transmission_unity is True


@pytest.mark.parametrize("light_source_type", ["flat_fielding", "illuminator"])
def test_light_stage_builds_the_sim_telarray_command(light_simulation, light_source_type):
    light_simulation.light_emission_config["light_source_type"] = light_source_type
    (stage,) = SimTelArrayStage.instances(
        _light_inputs(light_simulation, ("light_emission", "sim_telarray"))
    )
    iact_file = light_simulation.runner_service.get_file_name("iact_output")
    with patch.object(light_simulation, "telescope_pointing", return_value=(0.0, 0.0)):
        lines = stage.prepare(3, input_file=iact_file)
    assert len(lines) == 2
    assert f"-C input_file={iact_file}" in lines[0]
    assert (" -C Bypass_Optics=1" in lines[0]) == (light_source_type == "flat_fielding")
    assert lines[1] == f"rm -f '{iact_file}'"
    assert stage.output_file(3) == light_simulation.runner_service.get_file_name(
        "sim_telarray_output"
    )


@pytest.mark.parametrize(("item", "forced"), [("", False), (":forced_readout=true", True)])
def test_light_stage_forced_readout(light_simulation, item, forced):
    (stage,) = SimTelArrayStage.instances(
        _light_inputs(light_simulation, ("light_emission", f"sim_telarray{item}"))
    )
    with patch.object(light_simulation, "telescope_pointing", return_value=(0.0, 0.0)):
        line = stage.prepare(1, input_file=Path("/in/camera.iact"))[0]
    assert ("-C force_fake_trigger=1 -C fake_trigger=0" in line) is forced


def test_forced_readout_is_refused_for_air_showers(corsika_config_mock_array_model):
    inputs = _inputs(
        corsika_config_mock_array_model, ("corsika", "sim_telarray:forced_readout=true")
    )
    with pytest.raises(ValueError, match="applies to light sources only"):
        SimTelArrayStage.instances(inputs)


def test_light_stage_uses_input_file_of_upstream_stage(light_simulation):
    stage = LightSimTelArrayStage(SimTelArrayStage, light_simulation, bypass=OpticsBypass(level=3))
    (line,) = stage.prepare(1, input_file=Path("/in/camera.iact"))
    assert "-C input_file=/in/camera.iact" in line
    assert "-C Bypass_Optics=3" in line
    assert "rm -f" not in line


def test_light_stage_errors(light_simulation):
    stage = LightSimTelArrayStage(SimTelArrayStage, light_simulation)
    with pytest.raises(ValueError, match="reads a file and writes its file"):
        stage.prepare(1, input_file=STDIN)
    with pytest.raises(ValueError, match="reads a file and writes its file"):
        stage.prepare(1, output=StreamTo(("downstream",)))
    assert stage.environment() == {}
    assert stage.get_resources(runtime=1.5) == {"runtime": 1.5}


def test_zero_transmission_directory_differs_from_atmosphere_stage_directory():
    """Exporting the site table into the atmosphere directory would overwrite its table."""
    from simtools.chain import atmosphere_stage, sim_telarray_stage

    assert sim_telarray_stage.ZERO_TRANSMISSION_DIRECTORY != atmosphere_stage.OUTPUT_DIRECTORY


def _set_context_config(simulator, config):
    """Set the simulator context from a test configuration object."""
    simulator.context = simulator.context.replace(args=getattr(config, "args", {}), software=config)


def test_make_run_command_without_bypass_option_is_unchanged(sim_telarray_stage, mocker):
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {}
    sim_telarray_stage.simulation_parameters.is_calibration_run = mocker.Mock(return_value=False)
    mocker.patch.object(
        sim_telarray_stage,
        "_common_run_command",
        side_effect=lambda _run_number: ["common_command"],
    )
    mocker.patch.object(
        sim_telarray_stage,
        "_shower_run_options",
        return_value=["-C", "power_law=2.5"],
    )

    legacy = sim_telarray_stage.make_run_command(run_number=1, input_file="-")

    assert legacy == sim_telarray_stage.make_run_command(
        run_number=1, input_file="-", bypass=OpticsBypass(level=None)
    )
    assert legacy == ["common_command", "-C", "power_law=2.5", "-C", "show=all", "-"]


def test_make_run_command_sets_camera_transmission_unity(sim_telarray_stage, mocker):
    # The trace applied the camera transmission: sim_telarray is set to 1, after Bypass_Optics.
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {}
    sim_telarray_stage.simulation_parameters.is_calibration_run = mocker.Mock(return_value=False)
    mocker.patch.object(sim_telarray_stage, "_common_run_command", return_value=["common_command"])
    mocker.patch.object(sim_telarray_stage, "_shower_run_options", return_value=[])

    command = sim_telarray_stage.make_run_command(
        run_number=1, input_file="-", bypass=OpticsBypass(level=1, camera_transmission_unity=True)
    )

    assert command == [
        "common_command",
        "-C",
        "Bypass_Optics=1",
        "-C",
        "camera_transmission=1",
        "-C",
        "show=all",
        "-",
    ]
    assert "camera_transmission=1" not in sim_telarray_stage.make_run_command(
        run_number=1, input_file="-", bypass=OpticsBypass(level=1)
    )


def test_make_run_command_sets_bypass_optics_before_show_all(sim_telarray_stage, mocker):
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {}
    sim_telarray_stage.simulation_parameters.is_calibration_run = mocker.Mock(return_value=False)
    mocker.patch.object(sim_telarray_stage, "_common_run_command", return_value=["common_command"])
    mocker.patch.object(
        sim_telarray_stage,
        "_shower_run_options",
        return_value=["-C", "power_law=2.5"],
    )

    command = sim_telarray_stage.make_run_command(
        run_number=1, input_file="-", bypass=OpticsBypass(level=1)
    )

    assert command == [
        "common_command",
        "-C",
        "power_law=2.5",
        "-C",
        "Bypass_Optics=1",
        "-C",
        "show=all",
        "-",
    ]


@pytest.mark.parametrize("write_hdata", [False, True])
def test_make_run_command_calibration_simulation(sim_telarray_stage, mocker, write_hdata):
    sim_telarray_stage.context = sim_telarray_stage.context.replace(
        args={"write_hdata": write_hdata}
    )
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {
        "sim_telarray_histogram": "unused.hdata"
    }
    sim_telarray_stage.simulation_parameters.is_calibration_run = mocker.Mock(return_value=True)

    # Mock the methods
    mocker.patch.object(sim_telarray_stage, "_common_run_command", return_value=["common_command"])
    mocker.patch.object(sim_telarray_stage, "_calibration_run_options", return_value=["calib_opts"])

    result = sim_telarray_stage.make_run_command(run_number=1, input_file="test.corsika")

    # Verify that the result contains expected components
    assert isinstance(result, list)
    assert "common_command" in result
    assert "calib_opts" in result
    assert "-C" in result
    assert "show=all" in result
    assert "test.corsika" in result
    assert ("sim_telarray_histogram" in sim_telarray_stage.file_list) is write_hdata


def test_calibration_run_options_basic(sim_telarray_stage, mocker):
    # Supply run-specific arguments through the runner context.
    mock_config = mocker.Mock()
    mock_config.args = {"run_mode": "pedestals", "number_of_events": 1000}
    _set_context_config(sim_telarray_stage, mock_config)

    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.side_effect = {
        "reference_point_altitude": 2177 * u.m,
        "corsika_observation_level": 2156 * u.m,
    }.get

    result = sim_telarray_stage._calibration_run_options()
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.side_effect = None

    # Should return a string with configuration options
    assert isinstance(result, list)
    assert "Altitude=2156.0" in result


def test_make_run_command_for_calibration_direct_injection(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {"run_mode": "direct_injection", "number_of_events": 1000}
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert isinstance(result, list)
    assert any("laser_events" in str(item) for item in result)


def test_pedestals_nsb_only_command_basic(sim_telarray_stage):
    result = sim_telarray_stage._pedestals_nsb_only_options()

    # Should return a dictionary with noise parameter configurations
    assert isinstance(result, dict)
    assert "fadc_noise" in result


def test_get_power_law_for_sim_telarray_histograms_gamma():
    # Mock primary particle
    mock_primary = type("MockPrimary", (), {"name": "gamma"})()

    result = SimTelArrayStage.get_power_law_for_sim_telarray_histograms(mock_primary)
    assert result == pytest.approx(2.5)


def test_uses_weak_pointing(sim_telarray_stage):
    copy_sim_telarray_stage = deepcopy(sim_telarray_stage)
    assert copy_sim_telarray_stage._uses_weak_pointing() is False

    copy_sim_telarray_stage.label = "divergent"
    assert copy_sim_telarray_stage._uses_weak_pointing() is True
    assert copy_sim_telarray_stage._uses_weak_pointing() is True
    copy_sim_telarray_stage.label = "test"
    assert copy_sim_telarray_stage._uses_weak_pointing() is False
    copy_sim_telarray_stage.label = None
    assert copy_sim_telarray_stage._uses_weak_pointing() is False


@pytest.mark.parametrize("write_hdata", [False, True])
def test_common_run_command_weak_pointing_divergent(sim_telarray_stage, mocker, write_hdata):
    _set_context_config(sim_telarray_stage, mocker.Mock(sim_telarray_exe="/path/to/sim_telarray"))

    sim_telarray_stage.context = sim_telarray_stage.context.replace(
        args={"write_hdata": write_hdata}
    )
    sim_telarray_stage.label = "divergent"
    sim_telarray_stage.array_model.get_config_directory.return_value = "/config/dir"
    sim_telarray_stage.array_model.config_file_path = "/config/file.cfg"
    sim_telarray_stage.array_model.export_config_files = mocker.Mock()
    sim_telarray_stage.simulation_parameters.zenith_angle = 25.0
    sim_telarray_stage.simulation_parameters.azimuth_angle = 180.0
    mocker.patch(
        "simtools.chain.sim_telarray_stage.get_model_writer",
        return_value=mocker.Mock(
            telescope_model_files_exported=False, array_model_file_exported=False, nsb_settings=None
        ),
    )

    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.get_file_name.side_effect = lambda file_type, run_number: {
        "sim_telarray_log": f"log_{run_number}.log",
        "sim_telarray_histogram": f"hist_{run_number}.hist",
        "sim_telarray_output": f"output_{run_number}.simtel.gz",
    }[file_type]

    result = sim_telarray_stage._common_run_command(run_number=1)

    assert isinstance(result, list)
    expected = "hist_1.hist" if write_hdata else "/dev/null"
    assert f"histogram_file={expected}" in result
    assert "-W" in result
    assert any("telescope_theta=25.0" in str(item) for item in result)


def test_calibration_run_options_pedestals(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {
        "run_mode": "pedestals",
        "number_of_events": 500,
    }
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert isinstance(result, list)
    assert "-C" in result
    assert "Altitude=2200.0" in result
    assert "pedestal_events=500" in result


def test_calibration_run_options_pedestals_nsb_only(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {
        "run_mode": "pedestals_nsb_only",
        "number_of_events": 800,
    }
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert isinstance(result, list)
    assert "pedestal_events=800" in result
    assert any("fadc_noise=0.0" in str(item) for item in result)
    assert any("gain_variation=0.0" in str(item) for item in result)


def test_calibration_run_options_pedestals_flasher_dc(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {
        "run_mode": "pedestals_flasher_dc",
        "number_of_events": 700,
    }
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert "pedestal_events=700" in result
    assert not any("laser_events" in str(item) for item in result)


def test_calibration_run_options_pedestals_dark(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {
        "run_mode": "pedestals_dark",
        "number_of_events": 600,
    }
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert isinstance(result, list)
    assert "dark_events=600" in result


def test_calibration_run_options_with_nsb_scaling(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {
        "run_mode": "pedestals",
        "number_of_events": 1000,
        "nsb_scaling_factor": 1.5,
    }
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert isinstance(result, list)
    assert "nsb_scaling_factor=1.5" not in result


def test_calibration_run_options_with_stars(sim_telarray_stage, mocker):
    mock_config = mocker.Mock()
    mock_config.args = {
        "run_mode": "pedestals",
        "number_of_events": 1000,
        "stars": 0,
    }
    _set_context_config(sim_telarray_stage, mock_config)

    mock_param = mocker.Mock()
    mock_param.to_value.return_value = 1800.0
    sim_telarray_stage.array_model.site_model.get_parameter_value_with_unit.return_value = (
        mock_param
    )

    result = sim_telarray_stage._calibration_run_options()

    assert isinstance(result, list)
    assert "stars=0" in result


def test_common_run_command_puts_include_directories_before_model_directory(
    sim_telarray_stage, mocker
):
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.get_file_name.return_value = "file"
    sim_telarray_stage.runner_service.load_files.return_value = {}
    mocker.patch(
        "simtools.chain.sim_telarray_stage.get_model_writer",
        return_value=mocker.Mock(
            telescope_model_files_exported=False, array_model_file_exported=False, nsb_settings=None
        ),
    )
    sim_telarray_stage.include_directories = ("/scaled/qe-table",)
    mocker.patch.object(sim_telarray_stage, "_uses_weak_pointing", return_value=False)

    command = sim_telarray_stage._common_run_command(run_number=1)

    config_dir = str(sim_telarray_stage.array_model.get_config_directory())
    assert command.index("-I/scaled/qe-table") < command.index(f"-I{config_dir}")


def test_include_directories_default_is_empty(sim_telarray_stage):
    assert sim_telarray_stage.include_directories == ()


def test_make_run_command_sets_min_photons_when_overridden(sim_telarray_stage, mocker):
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {}
    mocker.patch.object(sim_telarray_stage, "_common_run_command", return_value=["sim_telarray"])
    mocker.patch.object(sim_telarray_stage, "_shower_run_options", return_value=[])
    mocker.patch.object(
        sim_telarray_stage.simulation_parameters, "is_calibration_run", return_value=False
    )

    sim_telarray_stage.min_photons = 0
    command = sim_telarray_stage.make_run_command(
        run_number=1, input_file="in.dat", bypass=OpticsBypass(level=3)
    )
    assert command[command.index("min_photons=0") - 1] == "-C"
    assert command[-1] == "in.dat"

    sim_telarray_stage.min_photons = None
    command = sim_telarray_stage.make_run_command(run_number=1, input_file="in.dat")
    assert not any("min_photons" in item for item in command)


@pytest.mark.parametrize("bypass_optics", [None, 1, 3])
def test_nsb_settings_use_pointing_zenith_with_bypassed_optics(
    sim_telarray_stage, mocker, bypass_optics
):
    """NSB scaling follows the pointing zenith angle, also when optics are bypassed."""
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {}
    writer = mocker.Mock(
        telescope_model_files_exported=False, array_model_file_exported=False, nsb_settings=None
    )
    mocker.patch("simtools.chain.sim_telarray_stage.get_model_writer", return_value=writer)
    mocker.patch.object(sim_telarray_stage, "_uses_weak_pointing", return_value=False)
    mocker.patch.object(sim_telarray_stage, "_shower_run_options", return_value=[])
    mocker.patch.object(
        sim_telarray_stage.simulation_parameters, "is_calibration_run", return_value=False
    )

    sim_telarray_stage.make_run_command(
        run_number=1, input_file="in.dat", bypass=OpticsBypass(level=bypass_optics)
    )

    assert writer.nsb_settings.zenith_angle == sim_telarray_stage.simulation_parameters.zenith_angle


def test_nsb_settings_rejected_after_telescope_config_export(sim_telarray_stage, mocker):
    """Changed NSB settings must not be applied after telescope configuration files exist."""
    sim_telarray_stage.runner_service = mocker.Mock()
    sim_telarray_stage.runner_service.load_files.return_value = {}
    writer = mocker.Mock(
        telescope_model_files_exported=True, array_model_file_exported=False, nsb_settings=None
    )
    mocker.patch("simtools.chain.sim_telarray_stage.get_model_writer", return_value=writer)
    mocker.patch.object(sim_telarray_stage, "_uses_weak_pointing", return_value=False)
    mocker.patch.object(sim_telarray_stage, "_shower_run_options", return_value=[])
    mocker.patch.object(
        sim_telarray_stage.simulation_parameters, "is_calibration_run", return_value=False
    )

    with pytest.raises(ValueError, match="NSB settings changed after configuration export"):
        sim_telarray_stage.make_run_command(run_number=1, input_file="in.dat")


def test_zero_transmission_tables_of_sites_and_model_versions_stay_intact(
    ecsv_atmosphere_models, run_context
):
    """Sites and model versions sharing an output directory keep their own tables."""
    tables = [
        _zero_transmission(case.array_model.site_model, run_context)
        for case in ecsv_atmosphere_models
    ]

    assert len(set(tables)) == len(ecsv_atmosphere_models)
    for case, table in zip(ecsv_atmosphere_models, tables, strict=True):
        assert table.read_text(encoding="utf-8").splitlines() == [
            f"# H1= {case.altitude}",
            f"{case.wavelength} 0",
            "1000 0",
        ]
