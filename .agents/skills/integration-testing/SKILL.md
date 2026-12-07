---
name: integration-testing
description: Create, update, or debug simtools integration test workflow YAML configurations.
---

# Integration testing

Follow `AGENTS.md` and `docs/source/developer-guide/testing_integration.md`.
For execution and container setup, use the `integration-test-running` skill.

## Design

- Cover each use case with typical settings. Keep the complete GitHub CI suite
  under 10 minutes: use minimal statistics and measure affected cases and suite.
- Use the latest schema document in
  `src/simtools/schemas/application_workflow.metaschema.yml` for new configs;
  preserve existing schema versions unless migration is requested. Consult the
  matching document for supported fields and validation syntax.
- Prefer one focused workflow per file, an installed `simtools-*` command, a
  stable unique `test_name`, and relative output paths. Set seeds, labels,
  event counts, and worker counts for deterministic, efficient runs.
- Validate meaningful output content. Use `simtools-tests` references when
  practical and semantic checks otherwise. Generate references using
  `docs/source/developer-guide/testing_resources.md`; shared resource changes
  require authorization.

## Workflow options

The schema is authoritative for application-level keys. In particular:

- `simulation_matrix` selects axis choices from
  `tests/integration_tests/simulation_matrix.yml`.
  `simulation_matrix_overrides` applies configuration, output validations, or
  an `xfail` reason to a generated variant. Follow the variant key and merge
  rules in `testing_integration.md`.
- `differential_test` selects a case for differential output checks.
  `exclude_from_resource_benchmark` supplies a reason for excluding it from CI
  resource benchmarks.
- `xfail` gives an expected-failure reason for the whole application workflow;
  `xfail_network_error` applies only to recognized network failures.
  `skip_integration_test` supplies a skip reason.
- `model_version_use_current`, `run_for_all_model_versions`, and configuration
  `by_version` control version-dependent cases. Use `preparation` and
  `${prepared:path}` for temporary model-parameter inputs, and `docs`,
  `test_use_case`, and `test_requirement` for documentation and markers.

Use `${static:path}`, `${generated:path}`, and `${downloaded:path}` for
versioned test resources. The resource version comes from `resource-version`
in `dependency_versions.yml`; update that catalog entry to select another
resource directory. Declare output artifacts with `test_outputs` and
choose explicit `validations` suited to the product. Consult the guide and
schema for options, and inspect nearby configs and the integration harness when
behavior is unclear.
