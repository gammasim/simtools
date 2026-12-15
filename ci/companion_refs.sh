#!/bin/sh
# Run simtools' ci/companion_refs.py: use companion development branches in CI.
# Copied verbatim into consumer repositories; source and documentation:
# https://github.com/gammasim/simtools/blob/main/ci/README.md
# The script is taken from the simtools branch with the same name as the current branch if it
# exists, else from main (override: COMPANION_SIMTOOLS_CI_REF). Needs git and python.
set -eu

branch="${COMPANION_BRANCH:-${CI_MERGE_REQUEST_SOURCE_BRANCH_NAME:-${CI_COMMIT_BRANCH:-${GITHUB_HEAD_REF:-}}}}"
if [ -z "$branch" ] && [ "${GITHUB_REF_TYPE:-}" = branch ]; then
    branch="${GITHUB_REF_NAME:-}"
fi

ref="${COMPANION_SIMTOOLS_CI_REF:-}"
if [ -z "$ref" ]; then
    ref=main
    if [ -n "$branch" ] && [ -z "${CI_COMMIT_TAG:-}" ] && [ "${COMPANION_REFS:-on}" != off ] \
        && git ls-remote --exit-code --heads https://github.com/gammasim/simtools.git \
            "refs/heads/$branch" >/dev/null 2>&1; then
        ref="$branch"
    fi
fi

script_dir=$(mktemp -d)
python - "$ref" "$script_dir/companion_refs.py" <<'PY'
import sys
import urllib.parse
import urllib.request

ref, target = sys.argv[1], sys.argv[2]
url = (
    "https://raw.githubusercontent.com/gammasim/simtools/"
    f"{urllib.parse.quote(ref, safe='/')}/ci/companion_refs.py"
)
with urllib.request.urlopen(url, timeout=60) as response, open(target, "wb") as output:
    output.write(response.read())
PY
echo "companion_refs.py from simtools@$ref" >&2
python "$script_dir/companion_refs.py" "$@"
