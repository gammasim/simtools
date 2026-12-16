"""Tests for the binary stream fan-out utility."""

import io
import shlex
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.runners.stream_fanout import check_status, main, run_fanout

POPEN = "simtools.runners.stream_fanout.subprocess.Popen"
KILLPG = "simtools.runners.stream_fanout.os.killpg"


class _FakeStdin:
    def __init__(self, error=None):
        self.error = error

    def write(self, _chunk):
        if self.error is not None:
            raise self.error

    def close(self):
        return None


class _FakeProcess:
    pid = 123

    def __init__(self, stdin=None, status=0):
        self.stdin = stdin
        self.status = status

    def wait(self):
        return self.status


def test_fanout_broadcasts_in_bounded_chunks(tmp_test_directory):
    payload = bytes(range(256)) * 1000
    output_paths = [Path(tmp_test_directory) / "first.bin", Path(tmp_test_directory) / "second.bin"]
    commands = [f"cat > {shlex.quote(str(path))}" for path in output_paths]

    assert run_fanout(commands, io.BytesIO(payload), chunk_size=1024) == 0
    assert [path.read_bytes() for path in output_paths] == [payload, payload]


def test_sequential_fanout_spools_then_runs_consumers_in_order(tmp_test_directory):
    payload = b"complete stream data"
    first_output = Path(tmp_test_directory) / "first.bin"
    second_output = Path(tmp_test_directory) / "second.bin"
    completed_first = Path(tmp_test_directory) / "first-finished"
    commands = [
        f"cat > {shlex.quote(str(first_output))}; touch {shlex.quote(str(completed_first))}",
        f"test -f {shlex.quote(str(completed_first))} && cat > {shlex.quote(str(second_output))}",
    ]

    assert run_fanout(commands, io.BytesIO(payload), sequential=True) == 0
    assert first_output.read_bytes() == payload
    assert second_output.read_bytes() == payload


def test_fanout_reports_required_consumer_failure():
    commands = ["cat >/dev/null", "cat >/dev/null; exit 7"]

    assert run_fanout(commands, io.BytesIO(b"stream data")) != 0


def test_fanout_reports_failure_when_consumer_closes_input_with_pending_bytes(mocker):
    class ClosedInput:
        def write(self, _chunk):
            return None

        def close(self):
            raise BrokenPipeError

    class SuccessfulConsumer:
        stdin = ClosedInput()

        def wait(self):
            return 0

    mocker.patch(
        "simtools.runners.stream_fanout.subprocess.Popen", return_value=SuccessfulConsumer()
    )

    assert run_fanout(["consumer"], io.BytesIO(b"small stream")) != 0


def test_fanout_closes_consumers_when_input_fails():
    class FailedInput:
        def read(self, _size):
            raise RuntimeError("input read failed")

    with pytest.raises(RuntimeError, match="input read failed"):
        run_fanout(["cat >/dev/null"], FailedInput())


def test_fanout_terminates_process_group_when_input_fails(mocker):
    class Consumer:
        pid = 123
        stdin = io.BytesIO()

        def wait(self):
            return -15

    kill_process_group = mocker.patch("simtools.runners.stream_fanout.os.killpg")
    mocker.patch("simtools.runners.stream_fanout.subprocess.Popen", return_value=Consumer())

    class FailedInput:
        def read(self, _size):
            raise RuntimeError("input read failed")

    with pytest.raises(RuntimeError, match="input read failed"):
        run_fanout(["consumer"], FailedInput())
    kill_process_group.assert_called_once()


def test_fanout_rejects_empty_consumers():
    with pytest.raises(ValueError, match="needs at least one consumer command"):
        run_fanout((), io.BytesIO(b""))


def test_check_status_requires_a_zero_status_marker(tmp_test_directory):
    status_file = Path(tmp_test_directory) / "consumer.status"

    assert check_status(status_file) == 1
    status_file.write_text("7\n", encoding="utf-8")
    assert check_status(status_file) == 1
    status_file.write_text("0\n", encoding="utf-8")
    assert check_status(status_file) == 0


def test_fanout_rejects_non_positive_chunk_size():
    with pytest.raises(ValueError, match="chunk size must be positive"):
        run_fanout(["cat >/dev/null"], io.BytesIO(b"stream"), chunk_size=0)


def test_sequential_fanout_reports_required_consumer_failure():
    commands = ["cat >/dev/null", "cat >/dev/null; exit 7"]

    assert run_fanout(commands, io.BytesIO(b"stream data"), sequential=True) == 1


def test_concurrent_fanout_terminates_started_consumers_when_startup_fails(mocker):
    kill_process_group = mocker.patch(KILLPG)
    mocker.patch(POPEN, side_effect=[_FakeProcess(stdin=_FakeStdin()), OSError("no spawn")])

    with pytest.raises(OSError, match="no spawn"):
        run_fanout(["first", "second"], io.BytesIO(b"stream"))
    kill_process_group.assert_called_once_with(123, signal.SIGTERM)


def test_concurrent_fanout_reports_consumer_without_input_pipe(mocker):
    mocker.patch(POPEN, return_value=_FakeProcess(stdin=None))

    assert run_fanout(["consumer"], io.BytesIO(b"stream")) == 1


def test_concurrent_fanout_reports_consumer_write_error(mocker):
    mocker.patch(POPEN, return_value=_FakeProcess(stdin=_FakeStdin(BrokenPipeError())))

    assert run_fanout(["consumer"], io.BytesIO(b"stream")) == 1


def test_sequential_fanout_reports_consumer_without_input_pipe(mocker):
    mocker.patch(POPEN, return_value=_FakeProcess(stdin=None))

    assert run_fanout(["consumer"], io.BytesIO(b"stream"), sequential=True) == 1


def test_sequential_fanout_reports_consumer_write_error(mocker):
    mocker.patch(POPEN, return_value=_FakeProcess(stdin=_FakeStdin(BrokenPipeError())))

    assert run_fanout(["consumer"], io.BytesIO(b"stream"), sequential=True) == 1


def test_sequential_fanout_terminates_consumer_when_feeding_raises(mocker):
    kill_process_group = mocker.patch(KILLPG)
    mocker.patch(POPEN, return_value=_FakeProcess(stdin=_FakeStdin(RuntimeError("feed failed"))))

    with pytest.raises(RuntimeError, match="feed failed"):
        run_fanout(["consumer"], io.BytesIO(b"stream"), sequential=True)
    kill_process_group.assert_called_once()


def test_fanout_ignores_consumer_process_group_that_already_exited(mocker):
    mocker.patch(KILLPG, side_effect=ProcessLookupError)
    mocker.patch(POPEN, return_value=_FakeProcess(stdin=_FakeStdin()))

    class FailedInput:
        def read(self, _size):
            raise RuntimeError("input read failed")

    with pytest.raises(RuntimeError, match="input read failed"):
        run_fanout(["consumer"], FailedInput())


@pytest.mark.parametrize("extra_args", [[], ["--sequential"]])
def test_main_broadcasts_stdin_to_consumer(monkeypatch, tmp_test_directory, extra_args):
    output = Path(tmp_test_directory) / "main.bin"
    argv = ["stream_fanout", "--command", f"cat > {shlex.quote(str(output))}", *extra_args]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"payload")))

    assert main() == 0
    assert output.read_bytes() == b"payload"


def test_main_returns_consumer_failure(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["stream_fanout", "--command", "cat >/dev/null; exit 3"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"payload")))

    assert main() == 1


def test_main_checks_status_marker(monkeypatch, tmp_test_directory):
    status_file = Path(tmp_test_directory) / "consumer.status"
    monkeypatch.setattr(sys, "argv", ["stream_fanout", "--check-status", str(status_file)])

    status_file.write_text("0\n", encoding="utf-8")
    assert main() == 0
    status_file.write_text("5\n", encoding="utf-8")
    assert main() == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["stream_fanout", "--check-status", "status", "--command", "cat"],
        ["stream_fanout", "--check-status", "status", "--sequential"],
        ["stream_fanout"],
    ],
)
def test_main_rejects_invalid_argument_combinations(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2
