# simtools-generate-test-resources

```{eval-rst}
.. automodule:: simtools.applications.generate_test_resources
   :members:
   :exclude-members: main
```

The application reads download and workflow configurations from the release-specific
configuration file directory in the `simtools-tests` repository.

## Parallel generation

Local runs use `--n_workers` to run independent workflows concurrently.
For HTCondor, install the `htcondor` extra in the submitting environment.
From the shared `simtools-tests` checkout, run

```bash
simtools-generate-test-resources \
    --simtools_version "$resource_version" \
    --test_directory . \
    --runtime_environment_file "simtools-tests/$resource_version/integration_tests/run_time.yml" \
    --backend htcondor
```

The submit host downloads inputs once, then waits for one job per workflow.
Each job runs its steps in order and collects its outputs. HTCondor controls
concurrency. Use `--backend_config` for scheduler settings such as `request_cpus`
and `request_memory`. Workers need access to the same Python environment,
working directory, runtime executable, image and input paths. With an Apptainer
runtime file, leave the backend's `container_image` unset so the worker launches
Apptainer once per application.

Use `__INTEGRATION_TESTS_DIRECTORY__/tmp/` for intermediate files. Each workflow
gets a separate directory. Give collected files distinct destination names.
Inspect workflow logs and scheduler records under `integration_tests/log_files/`.
To retry one workflow after downloading its inputs, pass its filename with
`--config_file`.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: generate_test_resources
   :no-heading:
```
