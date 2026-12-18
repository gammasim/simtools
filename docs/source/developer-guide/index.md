# Developer Guide

## Contribute

This section outlines how to contribute effectively to the `simtools` project.

- [Getting Started as Developer](getting_started_as_developer.md): Set up your development environment.
- [First Steps](developer_guidelines.md): How to begin contributing.
- [Coding Guidelines](coding_guidelines.md): Code style and best practices.
- [Architecture Rules](architecture.md): Package layers, extension points, API, and test policy.
- [Pull Requests](pull_requests.md): How to open a PR via [GitHub](https://github.com/gammasim/simtools/pulls).
- [Documentation](documentation.md): Contributing to user and developer documentation.
- [Model schemas](model_schemas.md): Validate model parameter descriptors, records and production tables.
- [Model access](model_access.md): Read the simulation model and resolve model parameters.
- [Simulation formats](simulation_formats.md): Add configuration writers and result readers.
- [Simulation chain](extending/simulation-chain.md): Extend a simulation stage or ray-tracing backend.
- [Testing](testing.md): Unit, integration, and science tests.

## Automatic Processes

- [Continuous Integration](continuous_integration.md): Automated testing and checks.
- [Deployment](releases.md#release-and-deploy): Automated deployment of releases.

## Containers

All software components of `simtools` are available as OCI-compatible container images.

- [Running simtools containers](../user-guide/getting_started.md#container-images)
- [Building simtools images](simtools_build_images.md):
- [Dependency versions and provenance](dependency_versions.md): Maintain reproducible software
  versions and inspect container manifests.
- [CTAO DataProducts metadata](ctao_datamodel.md): Maintain compatibility with ctao-datamodel.

## Preparing simtools Releases

- [Prepare and Deploy](release.md): How to prepare and deploy a new release of `simtools`.

```{toctree}
:hidden:
:maxdepth: 1
getting_started_as_developer.md
developer_guidelines.md
coding_guidelines.md
architecture.md
pull_requests.md
documentation.md
testing.md
simulation_formats.md
model_schemas.md
model_access.md
extending/simulation-chain.md
continuous_integration.md
simtools_build_images.md
dependency_versions.md
ctao_datamodel.md
release.md
```
