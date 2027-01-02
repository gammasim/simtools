"""CORSIKA as a simulation stage (air showers and Cherenkov photons)."""

import logging
import shlex
import stat
import sys
from pathlib import Path
from uuid import uuid4

from simtools.chain.stage_types import StreamTo
from simtools.chain.stages import CatalogStage
from simtools.corsika import build_options
from simtools.job_execution.process_accounting import build_accounting_command
from simtools.job_execution.runner_services import RunnerServices


class CorsikaStage(CatalogStage):
    """
    CORSIKA air-shower simulation stage.

    Writes the CORSIKA input card and the commands that run CORSIKA. Streamed output is passed
    through CORSIKA's output pipe to downstream commands. Photon-stream chains without sim_telarray
    use a supervised stream fan-out; ``multipipe_corsika`` handles sim_telarray chains and their
    cooperative sequential processing.

    Parameters
    ----------
    corsika_config : CorsikaConfig
        CORSIKA configuration.
    label : str
        Instance label.
    sequential : bool
        Run photon-stream consumers one at a time after spooling; sim_telarray chains use
        multipipe_corsika's cooperative sequential mode.
    save_output : bool
        Also save the streamed CORSIKA output to a compressed file.
    """

    streams = True

    def __init__(
        self, corsika_config, label=None, sequential=False, save_output=False, context=None
    ):
        """Initialize CorsikaStage."""
        self._logger = logging.getLogger(__name__)
        self.corsika_config = corsika_config
        self.label = label
        self.sequential = sequential
        self.save_output = save_output
        self.context = context or corsika_config.context
        self.direct_stream = False
        self.stream_status_file = None
        self.runner_service = RunnerServices(
            corsika_config, run_type="corsika", label=label, context=self.context
        )
        self.stream_service = RunnerServices(
            corsika_config, run_type="multi_pipe", label=label, context=self.context
        )
        self.file_list = None

    @classmethod
    def instances(cls, inputs, label=None):
        """Return the CORSIKA stage of a run (the first shower configuration defines it)."""
        stage = cls(
            inputs.shower_configurations[0],
            label=label,
            sequential=inputs.args.get("sequential", False),
            save_output=inputs.args.get("save_corsika_output", False),
            context=inputs.context,
        )
        stage.direct_stream = inputs.chain is not None and (
            bool(inputs.chain.with_role("corsika_input", "stream"))
            and not inputs.chain.with_role("corsika_input", "multipipe")
        )
        return [stage]

    def prepare(self, run_number, input_file=None, output=None):
        """
        Write the CORSIKA input card (and stream configuration) and return the run lines.

        Parameters
        ----------
        run_number : int
            Run number.
        input_file : None
            CORSIKA reads no input product.
        output : StreamTo or None
            Downstream commands receiving the CORSIKA output stream; None writes the
            CORSIKA output file.

        Returns
        -------
        list[str]
            Shell lines running CORSIKA.
        """
        if input_file is not None:
            raise ValueError("CORSIKA does not read an input product.")
        self.file_list = self.runner_service.load_files(run_number=run_number)
        run_dir = self.runner_service.get_file_name("corsika_output", run_number=run_number).parent
        if any(character in str(run_dir) for character in ("\n", "\r")):
            raise ValueError("CORSIKA output directory cannot contain line breaks.")
        streamed = isinstance(output, StreamTo)
        if streamed:
            self.file_list.update(self.stream_service.load_files(run_number=run_number))
            corsika_output = self._write_stream(run_number, output or StreamTo(()))
        else:
            corsika_output = self.runner_service.get_file_name(
                "corsika_output", run_number=run_number
            )
        if any(character in str(corsika_output) for character in ("\n", "\r")):
            raise ValueError("CORSIKA output path cannot contain line breaks.")
        corsika_input = self.runner_service.get_file_name("corsika_input", run_number=run_number)
        self.corsika_config.generate_corsika_input_file(streamed, corsika_input, corsika_output)

        accounting_command = build_accounting_command(
            [self._corsika_executable()],
            self.runner_service.get_file_name("corsika_resources", run_number=run_number),
            "corsika",
            run_number,
            model_version=self.corsika_config.array_model.model_version,
            log_file=self.runner_service.get_file_name("corsika_log", run_number=run_number),
            input_file=corsika_input,
        )
        run_lines = [
            f"export CORSIKA_DATA={shlex.quote(str(run_dir))}",
            'mkdir -p "$CORSIKA_DATA"',
            'cd "$CORSIKA_DATA" || exit 2',
            "",
            "# Running corsika",
            shlex.join(accounting_command),
        ]
        if self.stream_status_file is not None:
            run_lines.append(
                shlex.join(
                    [
                        sys.executable,
                        "-m",
                        "simtools.chain.stream_fanout",
                        "--check-status",
                        str(self.stream_status_file),
                    ]
                )
            )
        return run_lines

    def _write_stream(self, run_number, output):
        """Write the output-pipe script and, when needed, multipipe configuration."""
        multipipe_file = self.stream_service.get_file_name(
            "multi_pipe_config", run_number=run_number
        )
        multipipe_script = self.stream_service.get_file_name(
            "multi_pipe_script", run_number=run_number
        )
        direct_stream = self.direct_stream and bool(output.commands)
        self.stream_status_file = None
        if direct_stream:
            self.file_list.pop("multi_pipe_config", None)
            consumer_commands = list(output.commands)
            if self.save_output:
                corsika_output = self.runner_service.get_file_name(
                    "corsika_output", run_number=run_number
                )
                consumer_commands.append(f"zstd > {shlex.quote(str(corsika_output))}")
            fanout_command = [
                sys.executable,
                "-m",
                "simtools.chain.stream_fanout",
            ]
            status_file = multipipe_script.with_name(
                f"{multipipe_script.name}.{uuid4().hex}.status"
            )
            self.stream_status_file = status_file
            if self.sequential:
                fanout_command.append("--sequential")
            for command in consumer_commands:
                fanout_command.extend(["--command", command])
            accounting_command = build_accounting_command(
                fanout_command,
                self.stream_service.get_file_name("multi_pipe_resources", run_number=run_number),
                "multipipe",
                run_number,
                model_version=self.corsika_config.array_model.model_version,
            )
            script_text = "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set +e",
                    shlex.join(accounting_command),
                    "status=$?",
                    f"printf '%s\\n' \"$status\" > {shlex.quote(str(status_file))}",
                    'exit "$status"',
                ]
            )
        else:
            with open(multipipe_file, "w", encoding="utf-8") as file:
                for command in output.commands:
                    file.write(f"{command}\n\n")
                if self.save_output:
                    corsika_output = self.runner_service.get_file_name(
                        "corsika_output", run_number=run_number
                    )
                    file.write(f"zstd > {shlex.quote(str(corsika_output))}\n")
            self._logger.info(f"Multipipe script: {multipipe_file}")

            multipipe_command = [
                self.context.software.sim_telarray_path / "bin/multipipe_corsika",
                "-c",
                multipipe_file,
            ]
            if self.sequential:
                multipipe_command.append("--sequential")
            accounting_command = build_accounting_command(
                multipipe_command,
                self.stream_service.get_file_name("multi_pipe_resources", run_number=run_number),
                "multipipe",
                run_number,
                model_version=self.corsika_config.array_model.model_version,
            )
            script_text = shlex.join(accounting_command)
        multipipe_script.write_text(script_text, encoding="utf-8")
        multipipe_script.chmod(multipipe_script.stat().st_mode | stat.S_IEXEC)
        return multipipe_script

    def _corsika_executable(self):
        """Return the CORSIKA executable for the configured atmosphere geometry."""
        if self.corsika_config.use_curved_atmosphere:
            geometry = "curved"
        else:
            geometry = "flat"
        executable = Path(build_options.corsika_executable(self.context.software, geometry))

        he_model, le_model = self.context.software.corsika_interaction_models
        transition_energy = self.context.args.get("corsika_hadronic_transition_energy")
        transition_description = (
            "CORSIKA default"
            if transition_energy is None
            else f"{transition_energy.to_value('GeV')} GeV"
        )
        self._logger.info(
            "Resolved CORSIKA configuration: HE=%s LE=%s HILOW=%s geometry=%s executable=%s",
            he_model,
            le_model,
            transition_description,
            geometry,
            executable,
        )
        return executable

    def output_file(self, run_number):
        """Return the CORSIKA output file."""
        return self.runner_service.get_file_name("corsika_output", run_number=run_number)

    def environment(self):
        """Return the CORSIKA interaction-model environment variables."""
        he_model, le_model = self.context.software.corsika_interaction_models
        environment = {
            "SIMTOOLS_CORSIKA_HE_INTERACTION": he_model,
            "SIMTOOLS_CORSIKA_LE_INTERACTION": le_model,
        }
        transition_energy = self.context.args.get("corsika_hadronic_transition_energy")
        if transition_energy is not None:
            environment["SIMTOOLS_CORSIKA_HADRONIC_TRANSITION_ENERGY_GEV"] = str(
                transition_energy.to_value("GeV")
            )
        return environment

    def get_resources(self, runtime=None):
        """Return computing resources used."""
        return self.runner_service.get_resources(runtime=runtime)
