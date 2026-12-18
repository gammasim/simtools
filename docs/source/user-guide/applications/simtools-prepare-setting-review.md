# simtools-prepare-setting-review

```{eval-rst}
.. automodule:: simtools.applications.prepare_setting_review
   :members:
   :exclude-members: main
```

Summarize executed setting workflows for review. Run from the parameter-setting repository, or
select its root with `--repository_path`. Pass one or more activity IDs with
`--setting_activity_id`; these are the directory names below `output/INSTRUMENT/<activity path>/`.

```console
simtools-prepare-setting-review \
  --repository_path /path/to/parameter-setting \
  --setting_activity_id 5d1e7c52-6b7a-4c1e-9d55-7a1f0c2b9e01
```

For each activity, the command reads the parameter JSON files and reports the instrument,
parameter, version, and value. File parameters are listed as a link to the data file.
A workflow is marked as derived when its `input/.../config.yml` lists an application other than
`simtools-submit-model-parameter-from-external`.

## Output

The command writes the following files without changing the parameter outputs:

- `REVIEW.md` in the review directory, with all activities combined,
- `production_changes.yml`, containing the `changes:` block for the production `info.yml`.

The review directory defaults to `review/<first activity ID>` below the repository root; select
another location with `--review_directory`. Existing `REVIEW.md` files are overwritten. The
command stops if one instrument parameter is set by more than one activity or version; select a
single activity in that case.

`REVIEW.md` starts with a table of instrument, parameter, version, value, previous value,
previous model version, and kind (`set` or `derived`). Each parameter then has its own section:

- the derivation chain (derived parameters only),
- plots (PNG, JPG, SVG, GIF), embedded directly after the derivation line,
- a bullet list of the model parameter files (JSON and, for file parameters, the data file),
  the metadata files (`*.meta.yml`), and the plots and PDF documents.

The file ends with a "Production changes" section containing the contents of
`production_changes.yml` in a code block.

Links are absolute URLs to the file on the checked-out branch of the repository, for example
`https://HOST/GROUP/REPO/-/blob/BRANCH/output/INSTRUMENT/PARAMETER/ACTIVITY/plot.png?ref_type=heads`.
The web base is derived from the `origin` remote (SSH and HTTP(S) remotes are both accepted; a
port in the remote URL is dropped), and the branch is the checked-out branch. The command fails if
HEAD is detached or `origin` is missing. The links point to the pushed branch, so they work in a
merge-request description once the files are on that branch.

## Previous values

The previous value is the value of the most recent earlier version of the parameter that was
used by a production older than the one being prepared (the first such production, searching
from the newest). The table shows this value with its parameter version, and the model version
of that production. Both columns are empty for a first submission, or if no production is given.

The production is taken from `--info_file` (its model version is the directory name, and the
simulation models repository is three levels above the production directory). Override this with
`--review_model_version` and `--simulation_models_path_for_review`.

## Updating the production info.yml

The `changes:` block is printed to the log. Merge it into the production `info.yml` manually, or
pass the file with `--info_file`:

```console
simtools-prepare-setting-review \
  --repository_path /path/to/parameter-setting \
  --setting_activity_id 5d1e7c52-6b7a-4c1e-9d55-7a1f0c2b9e01 \
  --info_file /path/to/simulation-models/productions/8.0.0/info.yml
```

Only the `changes:` block is edited; comments and other content are preserved. For each
instrument parameter the log reports `added`, `updated`, or `unchanged`. An existing entry gets
the new `version` and `activity_id`; a `value` and `unit` on it are removed, because an entry may
have only one source. Other keys on the entry are removed; the entry keeps `version`, `activity_id`, and
`activity_path` (the latter only when the activity output is not stored at the record path). The result is re-read before the file is written; if it does not
match, the file is left unchanged. Without `--info_file`, `info.yml` is never modified.

## Next steps

Push the parameter-setting output to its remote repository, then generate the production with
`simtools-maintain-simulation-model-add-production`. That application downloads the parameters
from the remote repository by branch or tag, so unpushed outputs are not found.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: prepare_setting_review
   :no-heading:
```
