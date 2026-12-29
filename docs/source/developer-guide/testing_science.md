# Science tests

Science tests provide extensive physics validation for new releases of `simtools`,
`CORSIKA`, `sim_telarray` and any other `simtools` dependency.
The `simtools-run-science-tests` provides the runner tool to access and run the reusable tests
as defined in [simtools-tests](https://github.com/gammasim/simtools-tests).

The runner executes selected production, derivation, and comparison workflows from those definitions:

```text
science-test-template/
  catalogue.yml          test definitions and dependencies
  sites/*.yml            site templates
  workflows/             application workflows
  acceptance/            required products and numerical rules
  run_time.yml           optional shared container runtime
```

Each release has a `science_tests` directory containing `release.yml`, `context.yml`,
optional `sites/*.yml` overrides, and generated `reports/`. The release selects required sites;
shared site templates supply defaults. The context provides the candidate and production-configuration
paths; a baseline path is required only for comparison tests.

## Setup and run

Create a release directory from the shared templates:

```console
simtools-run-science-tests --release_dir /path/to/release/science_tests --setup \
  --baseline_version v0.38.0 --simulation_models_git_revision v0.18.0
```

This copies `release.yml`, every `sites/*.yml` template, and `context.yml`. The optional setup
values set the baseline and model ref in `release.yml`, and the baseline directory in `context.yml`.
Edit `context.yml` and
review the release and site settings. The runner uses `<release_dir>/context.yml` by default.

Set an absolute shared storage root in your local environment before running:

```console
export SIMTOOLS_SCIENCE_TESTS_ROOT=/path/to/shared/science_tests
```

Alternatively, set `SIMTOOLS_SCIENCE_TESTS_ROOT=/path/to/shared/science_tests` in an untracked `.env`
in the working directory, or use `--env_file` to select a different environment file. Keep the
filesystem-specific root in local configuration and reference it in the committed context:

```yaml
__SCIENCE_CANDIDATE_PATH__: ${SIMTOOLS_SCIENCE_TESTS_ROOT}/vX.Y.Z
__SCIENCE_BASELINE_PATH__: ${SIMTOOLS_SCIENCE_TESTS_ROOT}/vA.B.C
__PRODUCTION_CONFIGURATION_PATH__: ${SIMTOOLS_SCIENCE_TESTS_ROOT}/production-configuration/data
__SCIENCE_CONTAINER_IMAGE_PATH__: ${SIMTOOLS_SCIENCE_TESTS_ROOT}/vX.Y.Z/simtools-vX.Y.Z.sif
__CORSIKA_INTERACTION_TABLE_PATH__: ${SIMTOOLS_SCIENCE_TESTS_ROOT}/corsika7-interaction-tables/interaction-tables
simulation_models_git_path: ${SIMTOOLS_SCIENCE_TESTS_ROOT}/simulation-models
```

Replace the release versions and image filename with the intended candidate and baseline. For a
checked-out model repository, use `simulation_models_path` instead of `simulation_models_git_path`.
The runner resolves `${SIMTOOLS_SCIENCE_TESTS_ROOT}` when loading the context, before path
validation, preflight, and workflow preparation. An unset, empty, or relative root is an error when
referenced; contexts using explicit absolute paths remain supported. The effective workflows
record the resolved paths. All paths must be accessible at the same location on the submit host
and inside Apptainer on the workers; use `--preflight` to check this before production submission.

```console
# Validate definitions without execution.
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/release/science_tests/context.yml --dry_run

# Generate and review the production grid.
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/release/science_tests/context.yml --test production.gamma.grid

# Submit production only after grid review.
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/release/science_tests/context.yml \
  --test production.gamma --allow_production --preflight

# Collect finished jobs, validate their products, and update the release report.
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/release/science_tests/context.yml \
  --test production.gamma.collect

# Explicitly derive products and compare them.
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/release/science_tests/context.yml \
  --test derive.trigger_histograms \
  --test compare.trigger_histograms --test compare.compute_resources
```

`--preflight` is recommended before production. It validates all configured host paths, then runs
one high-priority worker-side Apptainer canary per selected site using the production container
setup. If omitted, production still proceeds with a warning.

With `--resume_release`, the runner resolves dependencies, reuses reviewed grids and checks
baseline files before submitting worker canaries. For releases declaring provenance axes, it
checks grid metadata and rows against the model revision, software chain, simtools base version,
model version and interaction models. A development build can match its target base version.
The job seed depends on both interaction models, the other grid coordinates, base seed and run
index. Changing either interaction model gives independent seeds. Comparisons with randomly
seeded production require independent samples.

Repeat `--site` or `--test` to narrow execution. By default only named tests run; prerequisites must be selected
explicitly or their required products must already exist. Selected prerequisites run in dependency
order, and missing or incomplete inputs block dependents. Production submission returns `submitted`.
`production.gamma.collect` checks submitted jobs, collects finished jobs, validates the required
products, and records whether collection is pending or complete in the release summary. Rerun it
while jobs remain pending. `--overwrite` archives a failed, finished production for an explicit
retry with `--allow_production`.

Job grids are submitted in bursts of 250 with a 5 second pause between bursts. Override these
defaults with `submission_burst_size` and `submission_burst_delay_seconds` in the production
workflow configuration. To recover a failed collection, rerun its collect test with
`--recover_production`; this retries failed jobs only, up to three attempts, and preserves
successful jobs and archived partial outputs.

```console
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --test production.gamma.collect --recover_production
```

Use `--run_label non-linear` to isolate candidate products and reports under `variants/non-linear/`.
Use the same label for dependent tests and collection; explicitly configured paths are not redirected.

Workflows reference release and site values through placeholders such as
`__SCIENCE_CANDIDATE_SITE_PATH__`, `__SCIENCE_BASELINE_SITE_PATH__`, `__SCIENCE_REPORT_PATH__`,
`__SCIENCE_RELEASE_LABEL__`, `__SCIENCE_BASELINE_LABEL__`, and `__SCIENCE_MODEL_VERSION__`.
Tests whose workflow references a baseline placeholder require a baseline path in the context.
An application referencing `__SCIENCE_CAMERA_TELESCOPE__` runs once for each telescope listed in
the site's `camera_telescopes`:

```yaml
camera_telescopes: [LSTN-01, LSTN-02]
```

A catalogue entry with `expand_flasher_scan: true` derives flasher response inputs and event
plots from the simulation's `flasher_photons` and `number_of_events`. The workflow contains one
full-simulation template, one response-analysis template and one event-plot template, in that order.
When telescope placeholders are used, each telescope gets its own matched set of steps.
For this expansion, telescope-specific configuration overrides apply to the simulation template;
the response and plot steps derive their intensity settings from it.
Use `__FLASHER_RUN__` in the analysis template's simtel file path and
`__FLASHER_PHOTONS__` in the plot output path. Omit `simtel_file` from the plot template;
the runner supplies it. The runner expands one file and plot per level;
multiple levels require `max_workers` of at least 2 to produce separate files. The file template
must lie below the simulation output path and include
`/run__FLASHER_RUN__/sim_telarray/`.

`configuration_overrides` in `release.yml` sets application configuration values for all
applications of one test, for example:

```yaml
configuration_overrides:
  compare.trigger_histograms:
    compare_by: []
```

## Comparison modes and references

By default, comparisons read the products of the `baseline` release. A release can declare the
mode, reference and acceptance of each test instead, for example when the baseline lacks products:

```yaml
baseline: vA.B.C
references:
  other_chain:
    release: vX.Y.Z-reference
    declared_axis: simulation_software
comparisons:
  compare.bias_curves: {mode: regression, acceptance: advisory}
  compare.trigger_histograms: {mode: cross_chain, reference: other_chain, acceptance: required}
  flasher_dc.scan: {mode: absolute, acceptance: required}
  flasher_response.scan: {mode: reference_only, acceptance: required}
```

| Mode | Use |
| --- | --- |
| `regression` | Compare with the baseline, or with the named reference release. |
| `cross_chain` | Compare with a named reference made with another simulation chain. |
| `absolute` | Apply an acceptance rule that needs no reference products. |
| `reference_only` | Record products for later releases. |

A reference is a release of its own. Its `science_tests` directory and its data directory lie
beside those of the baseline, so run its production and derivation with the same commands.
Its provenance must differ from the candidate only in `declared_axis`. If a release declares
`comparisons`, every required test that reads baseline products needs an entry.

Declared tests can have these statuses in addition to `pass`, `warn`, `fail` and `incomplete`:

| Status | Meaning | Blocks qualification |
| --- | --- | --- |
| `underpowered` | Statistical precision is insufficient for a verdict. | Yes |
| `advisory` | An `advisory` test deviates, has a warning or is underpowered; review it. | No |
| `reference_created` | A `reference_only` test recorded its products. | No |
| `no_reference` | A `reference_only` comparison was not run because it needs a reference. | No |

A missing product of a declared reference is always `incomplete`.

## Individual tests

Run `telescope_throughput` separately for each release, using that release's science-test directory,
context, container image, and model source. Each run writes one result directory per telescope
under its configured release data directory. For example, select a site and run:

```console
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/release/science_tests/context.yml --site north \
  --test telescope_throughput
```

Once both releases have results, configure the baseline and candidate paths in the candidate
release context and run `--test compare.telescope_throughput`. The comparison reads the existing
results and publishes `report.pdf` and `science-comparison.json` to
`reports/<site>/compare.telescope_throughput/` in that release directory. Its analysis image must
contain `simtools-compare-science-results`. Execution logs and effective workflows remain below
`$SIMTOOLS_SCIENCE_TESTS_ROOT/<release>/work/science-tests/`.

Atmosphere comparisons use `compare.atmospheres`, which runs independently for North and South.
Each site workflow exports its configured reference and candidate profile and transmission
parameter versions to separate directories, then compares those ECSV files. These inputs come
from the release's configured model source; they do not use the software release baseline path.
The science-test report includes `atmosphere_profiles.pdf`, `atmosphere_transmission.pdf`, and
`atmosphere_summary.json`. Select parameter versions in each site's `replacements` in
`science-test-template/sites/`; the release's site files can override them. The atmosphere summary
acceptance check requires common transmission wavelengths. Review the figures and values for
scientific suitability; a passing structural check does not set physical difference limits.

For example, run both sites with:

```console
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --test compare.atmospheres --site north --site south
```

Expected products and acceptance rules are declared in the template. Missing products are
`incomplete`; numerical acceptance breaches and advisory rules are `warn` and require review.
Warnings do not qualify a release. Every required test must pass, or have a non-blocking status
declared by its [comparison mode](#comparison-modes-and-references).
Missing configured comparison metrics produce warnings; duplicate measurements are errors.
All acceptance deviations are collected in a small `acceptance.md` report linked from the
release summary, with PDF page links where available. Complete scalar results remain in CSV.
The release summary and small acceptance reports are written under `reports/`; production data and
science-test artifacts remain under the external candidate or baseline paths.
Summary generation does not scan candidate or baseline data. If those files change outside the
runner, rerun the affected tests to refresh their results.

The runner records effective execution settings with each external workflow.

## Browse an offline review

Set `SIMTOOLS_SCIENCE_TESTS_ROOT` to the same absolute storage root used by the
runner when the context references it. Place a `review.yml` beside `release.yml`.

```yaml
telescopes: [MSTN-01]
calibration_devices: [MSFN-01]
associations:
  MSFN-01: [MSTN-01]
sites: [North]
layouts:
  - {site: North, name: CTAO-North-Alpha}
computing_resources: true
```

Use exact model names. Associate devices and groups only with known instruments.
Each member retains its own results. An association identifies the source telescope
and does not establish a separate calibration-device measurement.

```bash
simtools-review-science-tests --release_dir "$release/science_tests" --output_dir tmp-review
```

Open `tmp-review/README.md`. The selection controls presentation only.
The runner's release verdict and site statuses remain authoritative. A missing,
dry-run or mismatched summary cannot supply current measurements. Each test
uses its declared reference, so an unavailable baseline need not hide a different
comparison. Restore the matching definitions and original context to review an
archived campaign. No simulation or comparison jobs are submitted.

Use a separate, empty directory for the first build. Keep its local
`.science-review.json` manifest for subsequent builds. The command refuses to
replace edited or unrelated files. Copy only reviewed Markdown and linked PNGs
to the release's `review/` directory.
