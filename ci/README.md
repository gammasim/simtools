# Companion refs in CI

CI of the gammasim repositories can use matching development branches of the other
repositories without editing CI files.

## Rule

For each companion repository, CI uses the first of these refs:

1. The override variable `COMPANION_<NAME>_REF` (GitLab "Run pipeline" variable or job env;
   in GitHub workflows the repository variable of the same name, mapped to `env` in the
   simtools workflows that resolve refs).
2. The branch with the same name as the current branch, if it exists in that repository.
   This applies to branch and merge request or pull request pipelines only. It is skipped
   for tag pipelines, default-branch pipelines (`main`, `master`, `CI_DEFAULT_BRANCH`) and
   when `COMPANION_REFS=off`.
3. The default ref of the consumer's CI file (for example `main`, a release or a SHA).

Companion branches must have the same name in all repositories.

## Names

Repository URLs are defined once, in `dependency_versions.yml`:

| Key (CLI) | NAME (variable) | URL in `dependency_versions.yml` |
|---|---|---|
| `simtools` | `SIMTOOLS` | `simtools.source-url` |
| `obdeect` | `OBDEECT` | `obdeect.source-url` |
| `simtools-tests` | `SIMTOOLS_TESTS` | `simtools-tests.source-url` |
| `simulation-models` | `SIMULATION_MODELS` | `model-repository.repository-url` |
| `simulation-models-dev` | `SIMULATION_MODELS_DEV` | `model-repository.development-repository-url` |
| `parameter-setting` | `PARAMETER_SETTING` | `parameter-setting.source-url` |

## Usage in consumer repositories

Copy `ci/companion_refs.sh` to `.ci/companion_refs.sh` in the consumer repository. It
fetches `ci/companion_refs.py` and `dependency_versions.yml` from simtools (same-name branch,
else `main`; override with `COMPANION_SIMTOOLS_CI_REF`) and runs it with the given arguments:

```sh
sh .ci/companion_refs.sh install --simtools-default main
ref=$(sh .ci/companion_refs.sh resolve parameter-setting --default main)
sh .ci/companion_refs.sh report --strict
```

- `resolve KEY --default REF` prints the ref on stdout and the reason on stderr.
- `install` runs one `pip install` call. Add `--extras tests`, `--simtools-source PATH`
  (with `--editable`), `--obdeect-only` or `--dry-run` as needed.
- `report` prints one line per repository. It writes `COMPANION_<NAME>_REF` lines to
  `$GITHUB_ENV` and a table to `$GITHUB_STEP_SUMMARY` when these are set. It warns about
  each development ref (a branch that is not a SHA or a tag). `--strict` exits 1 then.

## Requirements

Python 3.10 or later and `git`. The script uses the standard library and PyYAML (installed with
pip if missing).
