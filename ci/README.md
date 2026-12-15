# Companion refs in CI

CI of the gammasim repositories can use matching development branches of the other
repositories without editing CI files.

## Rule

For each companion repository, CI uses the first of these refs:

1. The override variable `COMPANION_<NAME>_REF` (GitLab "Run pipeline" variable, GitHub
   `vars` or `workflow_dispatch` input, or job env).
2. The branch with the same name as the current branch, if it exists in that repository.
   This applies to branch and merge request or pull request pipelines only. It is skipped
   for tag pipelines, default-branch pipelines (`main`, `master`, `CI_DEFAULT_BRANCH`) and
   when `COMPANION_REFS=off`.
3. The default ref of the consumer's CI file (for example `main`, a release or a SHA).

Companion branches must have the same name in all repositories.

## Names

| Key (CLI) | NAME (variable) | Repository |
|---|---|---|
| `simtools` | `SIMTOOLS` | github.com/gammasim/simtools |
| `obdeect` | `OBDEECT` | github.com/gammasim/obdeect |
| `simtools-tests` | `SIMTOOLS_TESTS` | github.com/gammasim/simtools-tests |
| `simulation-models` | `SIMULATION_MODELS` | gitlab.cta-observatory.org, simulation-models |
| `simulation-models-dev` | `SIMULATION_MODELS_DEV` | gitlab.cta-observatory.org, simulation-models-dev |
| `parameter-setting` | `PARAMETER_SETTING` | gitlab.cta-observatory.org, simulation-model-parameter-setting |

## Usage in consumer repositories

Copy `ci/companion_refs.sh` to `.ci/companion_refs.sh` in the consumer repository. It
fetches `ci/companion_refs.py` from simtools (same-name branch, else `main`; override with
`COMPANION_SIMTOOLS_CI_REF`) and runs it with the given arguments:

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

Python 3.10 or later and `git`. The script uses only the standard library.
