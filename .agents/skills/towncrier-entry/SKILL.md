---
name: towncrier-entry
description: Write a concise simtools Towncrier changelog fragment for a pull request.
---

# Towncrier entry

Follow `AGENTS.md`, `docs/source/developer-guide/pull_requests.md`, and the
`[tool.towncrier]` configuration in `pyproject.toml`. Write a short,
user-facing description of the final change, without implementation detail.
Do not edit `CHANGELOG.md` directly.

Use `docs/changes/<pr-number>.<type>.md`, where type is `api`, `bugfix`, `doc`,
`feature`, `maintenance`, or `model`. Use the actual pull request number, not
an issue number. Check for an existing PR for the current branch with
`gh pr view --json number --jq .number` when needed. A predicted next GitHub
number is not reserved and is not a PR number: if no PR exists, prepare the
text and report the filename as pending; add the correctly named fragment once
the actual number is known. Do not create a PR without authorization.
