#!/usr/bin/env bash

# Install the obdeect meta-package and its components from the companion branch.
# TEMPORARY (simulation-models-refactoring): revert to released obdeect / main before merge
# Remove this script and its calls in the workflows to return to the PyPI release.
set -euo pipefail

obdeect_branch="202612-simulation-models-refactoring"  # TEMPORARY (simulation-models-refactoring): revert to released obdeect / main before merge
obdeect_repo="git+https://github.com/gammasim/obdeect.git@${obdeect_branch}"
components=(camera propagation ray_tracing shower sources stream)

# The meta-package is required so that "obdeect>=0.17" from simtools is satisfied by the branch.
requirements=("obdeect @ ${obdeect_repo}")
for component in "${components[@]}"; do
  requirements+=("obdeect-${component//_/-} @ ${obdeect_repo}#subdirectory=src/${component}")
done

bash .github/scripts/install_python_dependencies.sh "${requirements[@]}"
