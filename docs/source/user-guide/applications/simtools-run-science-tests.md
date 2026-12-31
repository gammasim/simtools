# simtools-run-science-tests

```{eval-rst}
.. automodule:: simtools.applications.run_science_tests
   :members:
   :exclude-members: main
```

Run selected science tests using a release configuration and a separate file containing production
paths. See [Science tests](../../developer-guide/testing_science.md) for configuration files,
production requirements, and result interpretation.

```console
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --context_file /path/to/context.yml --dry_run
```

To run a release with its prerequisites, generate the production grids first and inspect
the rows. Check both sites without submitting jobs, then explicitly authorize submission.

```console
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --test production.gamma.grid production.bias_curves.grid
simtools-run-science-tests --release_dir /path/to/release/science_tests --resume_release --dry_run
simtools-run-science-tests --release_dir /path/to/release/science_tests \
  --resume_release --allow_production
```

Repeat the last command after an interruption. Resumption requires matching submission plans
and preserves reviewed grids. It runs worker preflight and waits up to 24 hours per collection.
A held job requires investigation before continuing. Use the same release, paths and run label.
A plain dry run plans workflows without requiring their products.

Use `--max_workers` to override the number of parallel intensity runs in flasher
simulation steps. It must be at least 2 so that each intensity retains its separate
output file; omit it to use the workflow setting.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: run_science_tests
   :no-heading:
```
