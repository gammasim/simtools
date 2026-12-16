# simtools-create-setting-workflow

```{eval-rst}
.. automodule:: simtools.applications.create_setting_workflow
   :members:
   :exclude-members: main
```

Prepare a simple model-parameter setting from a value, version, instrument, and scientific
description. Run from the parameter-setting repository, or select its root with `--output_path`.

The value is a JSON record value in the shape given by the parameter descriptor, with units
for unitful fields. For example:

```console
simtools-create-setting-workflow \
  --instrument LSFN-design --parameter light_source.emission.pulse_shape \
  --value '{"type": "gaussian_exponential", "decay_time": {"value": 0.4, "unit": "ns"}, "sigma": {"value": 1.59, "unit": "ns"}}' \
  --parameter_version 1.0.1 \
  --description "Set pulse shape, width, and decay time"
```

```console
simtools-create-setting-workflow \
  --instrument LSTN-design --parameter software.telescope_simulation.photon_threshold \
  --value '{"value": 121}' --parameter_version 2.0.1 \
  --description "Updated photon threshold" --run
```

The command creates `input/INSTRUMENT/<record path>/ACTIVITY/config.yml` and `input.meta.yml`,
where the record path of `software.telescope_simulation.photon_threshold` gives the nested directories.
It generates IDs, timestamps, contact defaults, and an unambiguous site automatically.
Use `--site` for instruments shared between sites and `--source_url` for a reference.
The source reference is included in the scientific description and output metadata.
Select a model repository with the usual `--simulation_models_path` or Git-source options.

Without `--run`, only the inputs are prepared. With it, the existing workflow runner writes
the parameter JSON and metadata under `output/INSTRUMENT/<record path>/ACTIVITY/`.
Identical inputs reuse their workflow; conflicting values, descriptions, contacts, or runtime
definitions require a new parameter version. Retrying a prepared workflow uses the same
activity output directory. No additional execution or provenance directories are created.

Each new workflow receives a `runtime.yml` based on the repository's `runtime.default.yml`
(or on `--workflow_runtime_file`, if given). When the default leaves the image or model revision
explicitly empty, workflow creation selects the latest stable simtools or simulation-models
release and records its image digest or Git commit. This lookup requires network access. Explicit
values are preserved. Omit `image` to run with the locally installed simtools package; in that
case, provide an exact 40-character simulation-models commit. An explicitly supplied runtime file
must contain the required revisions. The generated file holds the resolved runtime.

The image lookup uses the release's first production combination and its generic CPU variant.
The latest releases are selected independently; specify a tested pair in the default when needed.
The model repository and image registry are taken from the installed dependency catalog.
To reuse a workflow after the defaults or releases change, pass its existing `runtime.yml` with
`--workflow_runtime_file`.
For example, a resolved file can contain:

```yaml
runtime_environment:
  image: ghcr.io/gammasim/simtools-prod@sha256:IMAGE_DIGEST
  simulation_models:
    git_revision: 1.2.3
```

Preparation fails if neither `runtime.default.yml` nor `--workflow_runtime_file` is available.
No container is started during preparation. With `--run`, the workflow's `runtime.yml` is used.
File and structured parameters use the existing derivation/submission applications.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: create_setting_workflow
   :no-heading:
```
