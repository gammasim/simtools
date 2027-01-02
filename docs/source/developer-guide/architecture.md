# Architecture Rules

These rules apply to new and changed code. Reviewers refer to them.

## Layers and imports

The package is organized in layers. A module may import only from its own or a
lower layer. Library code never imports `simtools.applications`, and
production code never imports test helpers.

Import-linter enforces the package layers, and Ruff checks private cross-module
imports.

Foundation modules `constants`, `version` and `statistics` import nothing from
`simtools`; `tests/unit_tests/test_foundation_modules.py` checks this rule. The
`runtime` package holds `context` and `dependencies`.

The layers, from top to bottom, as enforced by the import-linter contract in
`pyproject.toml`:

```text
9  applications       thin CLI wrappers
8  application setup  application, configuration, testing
7  workflows          chain, workflows, parameter_setting, production_configuration,
                      science_tests, reporting
6  software catalog   simulation_software
5  simulation engines corsika, simtel, ray_tracing, camera, job_execution,
                      atmosphere, build_catalog
4  visualization      receives data, never computes it
3  model              model (site/telescope/array), model_repository, layout
2  data               io, data_model (schemas, metadata), sim_events readers, runtime
1  histogram          histogram
0  utilities          utils
```

Visualization must not import `model`, `ray_tracing` or `camera` directly; the
data to draw is passed in.

Plotting modules receive arrays, tables or dataclasses and draw them.
Rebinning, statistics and comparison metrics belong in the module that
computes them, so they can be tested without matplotlib.

## Adding is data, not code

Prefer data over code for anything that is expected to grow:

- A new model parameter is a schema in `schemas/model_parameters/` plus model
  data. Simulator-specific names and formats belong in schema fields
  (`simulation_software`, `internal_parameter_name`). Add code only for a new
  output format.
- A shared file product (suffix, default name) is an entry in
  `resources/file_types.yml`; the files of a simulation program are entries of that program
  in `resources/simulation_software.yml`.
- A simulation program, a stage of a simulation chain, its options, the data products that
  connect stages, the efficiency factors a stage applies and the light-source types are entries
  in `resources/simulation_software.yml`. Code refers to a stage by its role (for example
  `thins_photons` or `source`), not by its name.
- A simple line or histogram plot is a `plot_tables` configuration.

## Extension points

Each axis where simtools grows has one extension point:

| Axis | Extension point |
| --- | --- |
| Model parameter | schema YAML in `schemas/model_parameters/` |
| Simulation configuration writer and result reader | see [Simulation formats](simulation_formats.md) |
| Ray-tracing backend | `RayTracingBackend` Protocol in `ray_tracing/backends/interface.py`, declared by the `ray_tracing_backend` field of a software entry in `resources/simulation_software.yml`; see [Extend the simulation chain](extending/simulation-chain.md#ray-tracing-applications) |
| Event-file format | `EventReader` Protocol in `sim_events/formats/readers.py` |
| Model-repository storage | `ModelStorage` Protocol in `model_repository/storage.py` |
| Execution backend | `ExecutionBackend` Protocol in `job_execution/backends/base.py`, registered in `job_execution/backends/registry.py` |
| Simulation stage | entry in `resources/simulation_software.yml` with its `implementation` class; see [Extend the simulation chain](extending/simulation-chain.md#add-or-change-a-stage) |
| Plot | `plot_tables` and `plot_configuration.metaschema.yml` |
| Application | `ApplicationDefinition` plus the `[project.scripts]` entry |

New extension points use a small `typing.Protocol` and a module-level dict
mapping names to implementations (with lazy imports for optional
dependencies). Do not add `register_*` functions, factories or plug-in
machinery outside these axes. Engine-specific vocabulary (CORSIKA keywords,
sim_telarray option names) stays inside the engine's package; other code uses
physics terms.

Scheduler-specific vocabulary and configuration keys stay inside the execution
backend implementations and their schemas. Other code obtains a backend with
`get_backend` and selects behavior through its capability attributes and hooks
(for example `supports_resume` or `job_runtime`), never through its name.
Import-linter forbids importing a concrete backend module outside the registry,
and the `scheduler-vocabulary` pre-commit hook rejects HTCondor terms in
`src/simtools` outside the backend, registry and HTCondor schemas.

### Adding a simple plot

Use `plot_tables.plot` to render a line or histogram plot from library code. The
configuration follows `plot_configuration.metaschema.yml`; table data can come
from an ECSV file or model parameters. For example, with `response.ecsv` in the
data directory:

```python
from pathlib import Path

from simtools.visualization import plot_tables

config = {
    "type": "example_response",
    "title": "Detector response",
    "xtitle": "Wavelength [nm]",
    "ytitle": "Response",
    "tables": [
        {
            "file_name": "response.ecsv",
            "label": "Response",
            "column_x": "wavelength",
            "column_y": "efficiency",
        }
    ],
}
plot_tables.plot(config, Path("response.png"), data_path=Path("data"))
```

The same configuration can be stored as `plot_configuration` in a model
parameter schema for plots generated by simtools applications.

## Public API

A name is public when it is documented in the API reference and does not start
with an underscore. A leading underscore means private to its module: do not
import it from another module; make it public or move it instead. Use
`__all__` only in package `__init__.py` files that re-export names; do not
define per-module `__all__` lists.

Before v1.0, API changes do not keep compatibility aliases. Remove or rename
names directly and list each change in the changelog.

## Test policy

- Unit tests do not use checked-in or downloaded test resources. Generate
  inputs in `tmp_test_directory` from the packaged schemas; reduced-event and
  trigger-histogram tables come from `tests/unit_tests/builders/tables.py`,
  and in-memory model repositories from `MemoryStorage`.
- Mock only true external boundaries: external programs (CORSIKA,
  sim_telarray, container engines, HTCondor), network access, model sources
  (through the shared model-reader fixtures in `tests/unit_tests/conftest.py`),
  and time, UUID or randomness when determinism is needed. Use
  `monkeypatch.setenv` for environment variables.
- Do not add patches of other `simtools.*` internals. Test public behavior;
  shape code as plain functions on arrays, tables or dataclasses so that it
  needs no mocks.
- File-format compatibility with real CORSIKA and sim_telarray output belongs
  in integration tests.
