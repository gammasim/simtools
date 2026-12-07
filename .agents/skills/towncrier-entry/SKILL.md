---
name: towncrier-entry
description: Write a concise simtools Towncrier changelog fragment for a pull request.
---

# Towncrier entry

Follow `AGENTS.md`, `docs/source/developer-guide/pull_requests.md`, and the
`[tool.towncrier]` configuration in `pyproject.toml`. Inspect the final change
and write a short, user-facing description of its effect. Do not edit
`CHANGELOG.md` directly.

Choose the category that best describes the change: `feature` for new
capabilities, `bugfix` for corrected behavior, `api` for public API changes,
`doc` for documentation, `model` for simulation model changes, and
`maintenance` for other upkeep. Follow the repository configuration if the
available categories change. If a change has distinct effects in multiple
categories, write separate fragments when that makes the release notes clearer.

Find the actual PR number using the supplied PR context or
`gh pr view --json number --jq .number` for the current branch. If no PR exists,
estimate the next shared GitHub issue/PR number:

```bash
latest=$(gh api --paginate --slurp -X GET 'repos/{owner}/{repo}/issues' \
  -f state=all -f per_page=100 | jq -er '[.[][] | .number] | max // 0')
echo "Estimated next GitHub issue/PR number: $((latest + 1))"
```

Write the entry to `docs/changes/<pr-number>.<type>.md`, using the actual
number when available and the estimate otherwise. Inspect an existing file at
that path and preserve unrelated content. Report the path and category. When
using an estimate, state that it is provisional and verify and rename the file
once the actual PR number is known. If the estimate cannot be obtained, report
the blocker; do not invent a number. Do not create a PR without authorization.
