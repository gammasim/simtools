"""Run several stream consumers and propagate their failures."""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

CHUNK_SIZE = 65536


def run_fanout(commands, input_stream=None, chunk_size=CHUNK_SIZE, sequential=False):
    """Broadcast a binary input stream to required shell commands.

    Consumers run concurrently unless ``sequential`` is true. Input is read in fixed-size chunks,
    so memory use does not grow with the size of the stream. Every consumer is required to exit
    successfully.

    Parameters
    ----------
    commands : iterable of str
        Shell commands that consume the stream on stdin.
    input_stream : binary file-like object, optional
        Input source; defaults to stdin.
    chunk_size : int
        Maximum number of input bytes held by the broadcaster at once.
    sequential : bool
        Spool the stream to a temporary file, then run each consumer in order.

    Returns
    -------
    int
        Zero if every consumer succeeds, one otherwise.
    """
    commands = tuple(commands)
    if not commands:
        raise ValueError("Stream fan-out needs at least one consumer command.")
    if chunk_size < 1:
        raise ValueError("Stream fan-out chunk size must be positive.")

    source = input_stream or sys.stdin.buffer
    if sequential:
        return _run_sequential(commands, source, chunk_size)

    return _run_concurrent(commands, source, chunk_size)


def _run_concurrent(commands, source, chunk_size):
    """Broadcast input to concurrently running required consumers."""
    processes = _start_consumers(commands)
    try:
        failed = _broadcast(processes, source, chunk_size)
        for process in processes:
            failed = _close_input(process) or failed
        statuses = [process.wait() for process in processes]
    except BaseException:
        _close_consumers(processes)
        raise
    return int(failed or any(status != 0 for status in statuses))


def _spawn_consumer(command):
    """Start one consumer shell reading from a pipe in its own session."""
    return subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", command],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )


def _start_consumers(commands):
    """Start one consumer per command; terminate any started consumers if one cannot start."""
    processes = []
    try:
        for command in commands:
            processes.append(_spawn_consumer(command))
    except OSError:
        _close_consumers(processes)
        raise
    return processes


def _broadcast(processes, source, chunk_size):
    """Write every input chunk to all consumers; return True if any consumer rejected input."""
    failed = False
    while True:
        chunk = source.read(chunk_size)
        if not chunk:
            return failed
        for process in processes:
            failed = _write_to_consumer(process, chunk) or failed


def _write_to_consumer(process, chunk):
    """Write one chunk to a concurrent consumer; return True if it cannot accept input."""
    if process.stdin is None:
        return True
    try:
        process.stdin.write(chunk)
    except OSError:
        _close_input(process)
        return True
    return False


def _run_sequential(commands, source, chunk_size):
    """Spool input and feed each required consumer in command order."""
    failed = False
    with tempfile.TemporaryFile(mode="w+b") as spool:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            spool.write(chunk)

        for command in commands:
            spool.seek(0)
            process = _spawn_consumer(command)
            try:
                failed = _feed_consumer(process, spool, chunk_size) or failed
                failed = process.wait() != 0 or failed
            except BaseException:
                _close_consumers([process])
                raise
    return int(failed)


def _feed_consumer(process, source, chunk_size):
    """Feed one consumer until EOF or its input pipe closes."""
    failed = False
    while True:
        chunk = source.read(chunk_size)
        if not chunk:
            break
        if process.stdin is None:
            failed = True
            break
        try:
            process.stdin.write(chunk)
        except OSError:
            failed = True
            _close_input(process)
            break
    return _close_input(process) or failed


def _close_consumers(processes):
    """Terminate consumers, close their inputs, and wait for them after an error."""
    for process in processes:
        _terminate_process(process)
    for process in processes:
        _close_input(process)
    for process in processes:
        process.wait()


def _close_input(process):
    """Close one consumer input, ignoring errors from a consumer that already exited."""
    input_stream = process.stdin
    process.stdin = None
    if input_stream is not None:
        try:
            input_stream.close()
        except OSError:
            return True
    return False


def _terminate_process(process):
    """Terminate a consumer process group after a stream error."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def main():
    """Run consumers supplied on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", action="append")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--check-status")
    args = parser.parse_args()
    if args.check_status:
        if args.command or args.sequential:
            parser.error("--check-status cannot be combined with consumer commands.")
        return check_status(args.check_status)
    if not args.command:
        parser.error("at least one --command is required.")
    return run_fanout(args.command, sequential=args.sequential)


def check_status(status_file):
    """Return failure if a TELFIL child status marker is missing or nonzero."""
    try:
        status = int(Path(status_file).read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        sys.stderr.write(
            f"Cannot read successful CORSIKA stream status from {status_file}: {exc}\n"
        )
        return 1
    if status != 0:
        sys.stderr.write(f"CORSIKA stream consumer exited with status {status}.\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
