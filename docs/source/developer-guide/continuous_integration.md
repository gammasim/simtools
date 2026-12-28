# Continuous Integration

The simtools continuous integration tests, lints, and builds code, documentation and binaries. The CI is based on GitHub Actions and defined in the `.github/workflows` directory. This page documents the simtools CI workflows.

## Summary

| Workflow | PR | PR (path filter) | PR (types) | Push | Release | Schedule |
|---|---:|---:|---:|---|---:|---:|
| `CI-docs` | x | - | opened, ready_for_review | - | x | - |
| `CI-linter` | x | - | opened, synchronize | - | - | nightly |
| `CI-unittests` | x | `docs/**`, `tests/integration_tests/**` | opened, synchronize | - | x | nightly |
| `CI-integrationtests` | x | `docs/**`, `tests/unit_tests/**` | opened, synchronize | - | x | nightly |
| `CI-differential` | x | `docs/**`, `tests/unit_tests/**` | opened, synchronize, labeled | - | - | - |
| `CI-obdeect-canary` | - | - | - | - | - | nightly |
| `CI-test-benchmarks` | - | - | - | main | - | nightly |
| `CI-schema-validation` | x | `src/simtools/schemas/model_parameters`, `src/simtools/schemas/test_config` | - | - | - | - |
| `CI-software-update` | - | - | - | - | - | monthly |
| `build-simtools-prod` | - | - | - | `main` (path filter), RC tags | x | weekly (no deploy) |
| `build-simtools-dev` | - | - | - | `main` (path filter), RC tags | x | nightly (deploys latest) |
| `changelog` | x | - | opened, labeled, unlabeled, ready_for_review | - | - | - |
| `pypi` | - | - | - | - | x | - |

All workflows can be triggered manually (`workflow_dispatch`).

## Unit tests

Unit tests are testing the code on a module and function level, see the
[unit tests](testing_unit.md) documentation for more details.

Unit tests are implemented in the CI in the [CI-unittests.yml](.github/workflows/CI-unittests.yml) workflow.
Unit tests are running for different python versions and installation types (mamba, pip).
There is a scheduled run of unit tests over the main branch each night, which includes also a random-order execution of the tests (to find inter-dependencies between modules).

:::{important}
Simtools uses the CTAO sonar quality gates for code quality. Passing those gates is a requirement for merging code into the main branch.
See the [simtools sonar project page](https://sonar-ctao.zeuthen.desy.de/dashboard?id=gammasim_simtools_0d23837b-8b2d-4e54-9a98-2f1bde681f14) for the current status.
:::

## Integration tests

Integration tests are testing the main functionality of simtools applications.
Every application should have integration tests covering the most common and
important use cases. See the [integration tests](testing_integration.md)
documentation for more details.

The CI Integration tests is defined in the [CI-integrationtests.yml](.github/workflows/CI-integrationtests.yml) workflow.  Integration tests are running for two different model versions.

## Differential outputs

The `CI-differential` workflow runs the integration-test applications on the pull-request base
and head and compares their outputs. The job `Compare integration outputs` writes the
differences to the job summary and the `differential-output-report` artifact; it fails only if
the comparison itself fails. The job `Approve output changes` fails if outputs differ and the
pull request does not have the `expected-output-change` label. After adding the label, re-run
only this job.

## obdeect compatibility

The `CI-obdeect-canary` workflow runs the unit tests nightly against the latest obdeect release
and obdeect `main` instead of the version pinned in `dependency_versions.yml`. A failure
indicates a change that the next obdeect version update must handle; it does not affect
pull-request checks. See [dependency versions](dependency_versions.md).

## Test resource benchmarks

The `CI-test-benchmarks` workflow runs serial unit and integration test
invocations on `ubuntu-24.04` and publishes wall-time, CPU-time, and peak-RSS
histories to the
[test resource benchmark dashboard](https://gammasim.github.io/simtools/dev/test-resources/).
It runs after merges and nightly; it does not affect pull-request correctness
status.

## Linting

Consistent code style is enforced by running the following linters:

- linters defined as pre-commit workflow, see [.pre-commit-config.yaml](../.pre-commit-config.yaml)
- files are checked for non-ascii characters
- linting of pyproject.toml
- linting of CITATION.cff
- running pylint on the code
- linting Docker files using [hadolint](https://github.com/hadolint/hadolint)
- validate env files
- check for natural language

## Schema file validation

All schema files are validated using the `validate_file_using_schema.py` tool of simtools.
Schema CI is define in [CI-schema-validation.yml](.github/workflows/CI-schema-validation.yml).

## Documentation

Documentation is built using sphinx after every merge to main.
The documentation is built into the [CI-docs.yml](.github/workflows/CI-docs.yml) workflow.

## Binary builds

Binary builds are done in two ways:

- containers for CORSIKA and sim_telarray are built in the GitLab CI of the [simulation-containers](https://gitlab.cta-observatory.org/cta-computing/dpps/simpipe/simulation_software/simulation-containers) repository
- containers for simtools production, see [build-simtools-prod.yml](.github/workflows/build-simtools-prod.yml)
- containers for simtools development, see [build-simtools-dev.yml](.github/workflows/build-simtools-dev.yml)

Builds are done for the platform linux/amd64.

## Deployment

The Pypi deployment for each release is done using the [pypi.yml](.github/workflows/pypi.yml) workflow.
