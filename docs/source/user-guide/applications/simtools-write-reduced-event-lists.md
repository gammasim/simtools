# simtools-write-reduced-event-lists

This application supports the `local` (default) and `htcondor` execution backends. See
[Execution backends](../execution_backends.md) for HTCondor setup and configuration.

```{eval-rst}
.. automodule:: simtools.applications.write_reduced_event_lists
   :members:
   :exclude-members: main
```

## Overview

Converts sim_telarray event files (``*.simtel.zst``) into a
compact, analysis-oriented FITS product. It removes waveform- and pixel-level
data while retaining the event-level quantities needed for trigger-rate,
effective-area, and Monte Carlo statistics studies. Input files can be supplied
directly, through one text file, or through a glob pattern matching several text
files; several input files can be combined into one output file.

Each output file contains the following root-level datasets:

- ``SHOWERS``: simulated energy, core position, shower direction, event IDs, and
  area weights for shower records.
- ``TRIGGERS``: array pointing and the telescope lists for triggered records.
- ``FILE_INFO``: one row per input file with file IDs and simulation settings,
  including particle, energy, viewcone, core-scatter, pointing, and NSB values.
- ``METADATA``: standard simtools product metadata.
- ``SIMULATION_METADATA``: versioned provenance for the input files and simulation
  software, including counts of simulated and triggered records for the output and each input.

The ``file_id`` column joins ``SHOWERS`` and ``TRIGGERS`` to ``FILE_INFO``;
``TRIGGERS`` can contain fewer rows than ``SHOWERS`` because it records only
triggered events. Tables are stored as FITS binary tables, with physical
columns carrying their Astropy units.

## Input and output

| Role | Argument | Format | Description |
| --- | --- | --- | --- |
| Input | `input_files` | sim_telarray | One or more `*.simtel.zst` files. |
| Input | `input_file_list` | Text file | One sim_telarray output file per line. |
| Input | `input_file_list_pattern` | Glob pattern | Text files containing one sim_telarray output file per line. |
| Output | `output_path` | Directory | Reduced-event FITS files with embedded metadata. |

Provide exactly one of `input_files`, `input_file_list`, or `input_file_list_pattern`. A pattern
processes each matching list independently and submits all resulting output batches together. Use
`max_workers` to control parallel output-file processing.

`--files_per_reduced_event_file 10` groups up to ten inputs per output within each list.
The compressed size depends on the event count and trigger content.

The writer streams shower rows to the incomplete output and buffers up to 32 MiB of
trigger rows in memory. Larger buffers spill to one temporary file per writer. Use
`--tmpdir` to select an existing writable directory visible to the worker. Otherwise
the writer uses `SIMTOOLS_WORKER_SCRATCH_DIRECTORY`, then `_CONDOR_SCRATCH_DIR`, then
the output file's directory. The incomplete product stays beside the final file
for atomic publication.

By default a corrupt input fails the batch. With `--skip_corrupt_files`, the worker
discards the partial output and retries without the affected file when the reader
reports a premature end of input, bad gzip data, a Zstandard corruption or
checksum error, or malformed EventIO data. Files without a run or event header,
without showers, or with showers lacking simulated events are also excluded. Each
retry rebuilds file IDs, event totals and simulation metadata from the remaining
inputs in their original order. If no inputs remain, the job fails. Other errors, including storage failures, still fail the job. The reader
does not perform a separate integrity scan.

Each batch attempt runs in a child process. If neither its bytes read nor its CPU time
change for `--read_stall_timeout` seconds (for example a blocked read from dCache), the
attempt is killed and the batch restarts from scratch, up to `--read_stall_attempts`
times; then the job fails. Killed attempts can leave `.incomplete-*` files behind.

Review each `<output>.skipped.json` report before using the results. It lists the
excluded input paths and reasons. A successful job with exclusions covers fewer
inputs than requested. To restore full coverage, repair the inputs and rerun the
original batch. A clean successful run removes the previous report. If a retry
fails, any existing product and its report remain in place. The failed attempt's
report may have an `.incomplete-<id>` suffix.

For FITS write failures unrelated to input corruption, the retained incomplete
file includes the application activity ID and the per-write staging ID in its name.
The activity ID matches the UUID in the generated
`write_reduced_event_lists_<activity_id>.log` file.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: write_reduced_event_lists
   :no-heading:
```

## Example

```bash
python src/simtools/applications/write_reduced_event_lists.py \
    --input_file_list_pattern "/lustre/fs25/group/cta/prod6/north/reduced_event_list/*.txt" \
    --output_path /lustre/fs25/group/cta/prod6/north/reduced_event_list \
    --files_per_reduced_event_file 10 \
    --backend htcondor \
    --backend_config htcondor.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: write_reduced_event_lists.yml
```

## Input file format

`simulation_file_format` selects the reader used for the input simulation files.
The default `eventio` supports current CORSIKA IACT and sim_telarray files,
including their supported compression formats. The reduced FITS tables keep
fixed fields and units independently of the input format.

See [configuration and file formats](../../developer-guide/simulation_formats.md)
for adding another reader. Only `eventio` is supplied currently.
