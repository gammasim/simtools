#!/bin/sh
# Run simtools' ci/companion_refs.py: use companion development branches in CI.
# Copied verbatim into consumer repositories; source and documentation:
# https://github.com/gammasim/simtools/blob/main/ci/README.md
# The script is taken from the simtools branch with the same name as the current branch if it
# exists, else from main (override: COMPANION_SIMTOOLS_CI_REF). Needs git and python.
set -eu

# The only location this script needs: where simtools (script and dependency catalog) lives.
SIMTOOLS_REPOSITORY=gammasim/simtools

branch="${COMPANION_BRANCH:-${CI_MERGE_REQUEST_SOURCE_BRANCH_NAME:-${CI_COMMIT_BRANCH:-${GITHUB_HEAD_REF:-}}}}"
if [ -z "$branch" ] && [ "${GITHUB_REF_TYPE:-}" = branch ]; then
    branch="${GITHUB_REF_NAME:-}"
fi

ref="${COMPANION_SIMTOOLS_CI_REF:-}"
if [ -z "$ref" ]; then
    ref=main
    if [ -n "$branch" ] && [ "$branch" != main ] && [ "$branch" != master ] \
        && [ "$branch" != "${CI_DEFAULT_BRANCH:-}" ] && [ "${GITHUB_REF_TYPE:-}" != tag ] \
        && [ -z "${CI_COMMIT_TAG:-}" ] && [ "${COMPANION_REFS:-on}" != off ] \
        && GIT_TERMINAL_PROMPT=0 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 \
            ls-remote --exit-code --heads "https://github.com/$SIMTOOLS_REPOSITORY.git" \
            "refs/heads/$branch" >/dev/null 2>&1; then
        ref="$branch"
    fi
fi

script_dir=$(mktemp -d)
# Same layout as in simtools: companion_refs.py reads the repository URLs from
# ../dependency_versions.yml.
python - "$SIMTOOLS_REPOSITORY" "$ref" "$script_dir" <<'PY'
import sys
import urllib.parse
import urllib.request
from pathlib import Path

repository, ref, script_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
base = f"https://raw.githubusercontent.com/{repository}/{urllib.parse.quote(ref, safe='/')}"
for name in ("ci/companion_refs.py", "dependency_versions.yml"):
    target = script_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base}/{name}", timeout=60) as response:
        target.write_bytes(response.read())
PY
echo "companion_refs.py from simtools@$ref" >&2
python "$script_dir/ci/companion_refs.py" "$@"
