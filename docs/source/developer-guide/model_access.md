# Model access

simtools reads the simulation model through `ModelRepository`. A repository is read-only and
holds no model state of its own; it resolves production tables into bundles, and a model
object (`ModelParameter` and its subclasses) keeps the bundles of one element.

## Selecting the model

The source is set by environment variables. Set one of them:

| Variable | Meaning |
| --- | --- |
| `SIMTOOLS_SIMULATION_MODELS_PATH` | Checkout directory that contains `simulation-models/`, or the `simulation-models` directory itself. |
| `SIMTOOLS_SIMULATION_MODELS_GIT_PATH` | Local Git repository, read at `SIMTOOLS_SIMULATION_MODELS_GIT_REVISION`. Without a revision, the model-repository revision of the dependency catalog is used. |

Setting both variables is an error.

`simtools.model_repository.source` turns the selection into a serializable source
configuration (`{"path": ...}` or `{"repository": ..., "revision": ...}`) and returns the
repository for it. Repositories are cached per source configuration:

- `source_config_from_environment()` returns the configuration, or `None` when unset;
- `repository_from_source_config(config)` returns the repository of a configuration;
- `repository_from_environment()` returns the configured repository and raises when none is set.

Worker processes receive the source configuration in the serialized run context and reopen the
same repository.

`simtools.model_repository.reader.resolve_model_reader(model_reader=None, context=None)` returns
the repository in this order: the explicit argument, the repository of the run context, the
environment. It returns `None` when no source is configured.

## ModelRepository

`simtools.model_repository.repository.ModelRepository` is created with `from_files(path)` or
`from_git(repository_path, revision)`. Its methods:

| Method | Returns |
| --- | --- |
| `model_versions()` | Production model versions, sorted by version number. |
| `production_table_names(version)` | Names of the production tables of a version (elements, designs, `OBS-<site>`, `global`). |
| `production_table(version, name)` | A copy of the stored production table. |
| `resolve(version, name)` | `ResolvedModel`: applicable records after design inheritance, the sorted `absent` paths cleared by `null`, and the tables they reference. |
| `bundle(version, name)` | In-memory `Bundle` of a resolved table (cached per repository; copy before changing it). |
| `site_of(version, element)` | `OBS-North` or `OBS-South` of a telescope, from `telescope.position` or from the name. |
| `write_bundle(version, name, output_dir)` | Writes one bundle directory (`model.json` and `assets/`); the directory must not exist. |
| `write_telescope_bundles(version, telescope, output_dir)` | Writes the telescope, its site and `global` bundles. |
| `release_info(version)` | The release record of a version from `simulation-models/releases/<version>.json`, or `None` if the file does not exist. |

`source_config` and `source_name` identify the repository.

A repository is a directory tree with this layout (relative to the checkout):

```text
simulation-models/
  productions/<model_version>/<table>.json
  releases/<model_version>.json
  model_parameters/<owner>/<dotted/path>/<leaf>-<parameter_version>.json
  model_parameters/<owner>/<dotted/path>/<tables>.ecsv
```

Errors in the model (missing records or assets, design cycles, path conflicts, unsafe names,
identity mismatches) raise `ModelRepositoryError`, a `ValueError`.

## Bundles

`simtools.model_repository.bundle.Bundle` holds the resolved parameters of one table:

- `has(path)`, `record(path)`, `value(path, default=None)`, `parameter_version(path)`;
- `table_text(path, field="table")` and `table(path, field="table")` for table references;
- `set_value(path, value, parameter_version=None)` replaces a value in memory only.

A bundle is also written as a directory with `Bundle.from_directory(dir)`. The directory format
is described in [Model parameters](../data-model/model_parameters.md#resolved-bundles).

## Model objects

`simtools.model.model_parameter.ModelParameter` is the base class of `TelescopeModel`, `SiteModel`
and `CalibrationModel`. It is created with a model version and either an array element name
(telescope, design or light source) or a site. It loads three bundles: the element's bundle,
the site bundle (`OBS-<site>`) and the `global` bundle. A path is looked up in that order.

| Method | Purpose |
| --- | --- |
| `value(path)` | Record value as stored (for example `{"value": 3.48, "unit": "m"}`). |
| `quantity(path, field=None)` | Astropy Quantity of a `{value, unit}` node; `field` is a dotted sub-field (for example `ground.x`). |
| `table(path, field="table")`, `table_text(path, field="table")` | Table as Astropy Table or ECSV text. |
| `has(path)`, `parameter_version(path)`, `paths()` | Lookup and listing of resolved paths. |
| `override(path, value)` | Validates the value against the path descriptor and replaces it in memory. The repository is not changed; other models are not affected. |
| `sim_telarray_parameters()` | sim_telarray entries by name (`value`, `unit`, `type`, `file`, and provenance `path`, `parameter_version`, `owner`), and ECSV text by table file name. |

Unresolved paths raise `InvalidModelParameterError`.

Overrides are passed as `overwrite_model_parameter_dict={element: {path: value}}`. The element
key is the model's element name, its design, `OBS-<site>` or `global`; other keys are ignored.

A value is the whole record value, or a field of it (`"<path>.<field>"`). A value with a
`version` key selects a stored version of the record instead: for example
`{"LSTN-01": {"telescope.camera.signal_chain.pulse_shape": {"version": "2.0.0"}}}` uses record
version 2.0.0 (with its table) of the element that holds the record, as a production table would.
Further keys replace fields of that record value. The selected record is validated against the
descriptor; an unknown version raises `ValueError`.

## sim_telarray export

sim_telarray needs its own parameter names and table file names. The mapping from model paths
to these names is in `simtools/model/model_export.py` and `simtools/model/export_*.py`; the
sim_telarray types, units, configuration names and table contracts are in
`resources/sim_telarray_parameters.yml` (read by `simtools/model/sim_telarray_registry.py`):

- `to_sim_telarray_parameters(instrument, site, global_)` for telescope models;
- `to_sim_telarray_site_parameters(site, global_)` for site models.

Both take bundles (or bundle directories). `ModelParameter.sim_telarray_parameters()` calls them.
All other code uses model paths, units and fields of the model.

## Test model

Unit tests use the shared `model_repository` fixture: a subset of model version 8.0.0 under
`tests/unit_tests/resources/model/` (see its README). Tests of model access use this fixture
and the element fixtures (`telescope_model_lst`, `site_model_north`, ...) rather than mocks.
