---
name: integration-test-running
description: Run or debug simtools integration tests in a container, including local environment and test-resource setup. Use integration-testing to write workflow configurations.
---

# Running integration tests

Follow `AGENTS.md` and `docs/source/developer-guide/testing_integration.md`.
Run integration tests in a development container containing CORSIKA7 and
sim_telarray. On macOS use Podman as described in `docker/README.md`; on Linux
use an Apptainer image containing both programs. Check the image and runtime
are available; do not install software without authorization. The Podman
example mounts the parent of the simtools checkout; adjust mounts as needed so
all input paths are accessible inside the container.

For Linux, the existing development image can be entered from the checkout:

```bash
apptainer shell --writable-tmpfs --bind "$PWD:/workdir/external" \
  docker://ghcr.io/gammasim/simtools-dev:latest
source /workdir/env/bin/activate
cd /workdir/external
pip install --no-build-isolation -e .
```

Bind the model, test-resource and interaction-table directories too when they
are outside the checkout. Prefer a pinned image for reproducibility. Confirm the
editable install imports this checkout and that the required simulators are
available in the container. Do not silently substitute a different environment.

Before collection, check the ignored `.env` against `.env_template` and adjust
its paths for the container, preserving unrelated settings and secrets:

- `SIMTOOLS_SIMULATION_MODELS_PATH` points to the intended model checkout, or
  select a Git source with `--simulation_models_git_path` and
  `--simulation_models_git_revision` instead of a filesystem source.
- `SIMTOOLS_TESTS_PATH` points to the simtools-tests checkout or its resource
  directory; the version comes from `dependency_versions.yml`.
- `SIMTOOLS_CORSIKA_INTERACTION_TABLE_PATH` points to the interaction-tables
  directory. Check CORSIKA and sim_telarray settings against the image too.

Existing environment variables take precedence over `.env`; verify the
effective settings and that paths exist inside the container. Do not print
secrets. The harness validates configured paths even when selecting a subset.

Run the affected cases first, then the suite when required by the task:

```bash
pytest --no-cov -v -k "simtools-<app-name>_<test_name>" \
  tests/integration_tests/test_applications_from_config.py
pytest --no-cov tests/integration_tests/
```

Use the developer guide and `.github/workflows/CI-integrationtests.yml` for
model-version selections and CI parallelism. Inspect application logs and
report the selected image, model and resource versions, commands, results, and
missing prerequisites. Standalone CORSIKA7 or sim_telarray operation is a
separate task; consult their applicable documentation and container setup.
