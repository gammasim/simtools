# simtools-maintain-simulation-model-add-production

```{eval-rst}
.. automodule:: simtools.applications.maintain_simulation_model_add_production
   :members:
   :exclude-members: main
```

Build a simulation-model production from its `info.yml`, or check a stored production against it.

The production tables of the new version are copied from its base version (the last entry of
`model_version_history`) and changed as listed under `changes:`. Each entry is one of:

- `version` and `activity_id`: the record is copied from the parameter-setting output
  (`output/<instrument>/<activity path>/<activity_id>/`), optionally with `activity_path`;
- `version` and `value`: the record is written from the value;
- `version`: the record must already exist in the model;
- `version: null`: the record is removed from the element's production table.

Records are written as JSON with sorted keys and two-space indentation. An existing record file
must be identical to the new content, unless `--ignore_existing_parameter_version` is given.

The complete production is resolved and validated after the build.

Setting outputs are read from a local checkout (`--setting_repository_path`) or from the Git
repository of `info.yml`, at the tag given by `--setting_workflows_git_tag` or the one in
`info.yml`.

Create the `info.yml` of a new version first with `--initialize_from`, then build it:

```console
simtools-maintain-simulation-model-add-production \
  --simulation_models_path /path/to/repository \
  --model_version 8.0.1 --initialize_from 8.0.0 --initialize_update_type patch_update

simtools-maintain-simulation-model-add-production \
  --simulation_models_path /path/to/repository \
  --model_version 8.0.1 --setting_repository_path /path/to/parameter-setting
```

With `--check`, nothing is written. Every production table is resolved through the model reader
with descriptor validation, and all missing or invalid records are reported (any production). If
`info.yml` lists a `model_version_history` base, the stored production tables and the records
referenced by `info.yml` are also compared with the rebuilt content and all differences are
reported; productions without a base skip only this comparison.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: maintain_simulation_model_add_production
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: maintain_simulation_model_add_production_check.yml
```
