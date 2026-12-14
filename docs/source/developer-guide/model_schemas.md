# Model schemas

Model parameters use hierarchical paths such as `telescope.camera.signal_chain.pedestal`. The
schemas that validate them are packaged under `simtools/schemas/`. A path identifies one
versioned parameter; named fields inside a grouped value do not have independent parameter
versions.

## Layout

- `schemas/model/`: shared documents (`parameter.metaschema.yml`,
  `definitions.schema.yml`, `record.schema.yml`, `production.schema.yml`,
  `resolved_bundle.schema.yml`).
- `schemas/model_parameters/<path as directories>/<leaf>.schema.yml`: one descriptor per
  parameter path, for example `telescope/camera/signal_chain/pedestal.schema.yml`. The
  `parameter` field equals the dotted path of the file.
- Parameter roots are `array`, `telescope`, `light_source`, `software`, `physics`
  and `conditions`.
- `resources/sim_telarray_parameters.yml` is the sim_telarray registry: the sim_telarray type,
  unit and file flag of each exported parameter, its configuration name, metadata mode and
  table serialization contracts. It is not a model descriptor.

## Validation layers

- `parameter.metaschema.yml` checks descriptors. Each descriptor declares its path, schema
  version, description and a Draft 2020-12 `value_schema`.
- `record.schema.yml` checks the record envelope (parameter, instrument, parameter version,
  schema version and value). The value is checked against the matching descriptor.
- `production.schema.yml` checks selection trees and design references. Namespace nodes group
  paths; leaves select a parameter version or clear it with `null`.
- `definitions.schema.yml` defines shared quantities, distributions, variations and table-file
  references. Shared references resolve through local registry resources; nothing is
  retrieved from the network.
- `resolved_bundle.schema.yml` checks bundle files (`model.json`).

Schemas describe allowed values, units and representations. Unknown object fields, invalid
units and negative Gaussian widths are rejected. Array-valued quantities and mixed-column units
have explicit schemas.

## Applicability and absence

A descriptor's `selector` declares alternative branches, and its `applies_to` mapping names the
selector values under which the parameter applies. For example, PMT-specific parameters apply
only to PMT photodetectors. When an element changes a selector, inherited inapplicable branches
are masked and the inputs of the selected branch are required.

An element inherits its design's selections unless it selects its own. An explicit `null`
clears a path only when the descriptor declares `optional: true`. Zero, neutral efficiency and
absent hardware are different states; the descriptor defines how an explicit absence is
represented.

## Shared values and simulation choices

Shared means and declared variations do not require per-channel measurements. Gain-valued
records use the declared gain-channel identifiers; missing or unexpected channels are errors.

An obscuration description can keep a parametrised transmission and a detailed structure as
named representations. `selection_required: true` declares that a simulation must choose one of
the `available` representations, and a simulation-ready model pins the choice.

Schemas check representation, not scientific equivalence. Consumers check frames, table
contents, interpolation, complete inputs, derived-value dependencies and backend capabilities.

## Table-valued parameters

A table-valued parameter stores `{"table": "<file>.ecsv"}` in its record, with the file next to
the record. The descriptor declares the required columns in a `table` section; each entry has
`name`, `unit` (astropy unit string, or `null` for a dimensionless column) and `datatype`
(`int64`, `float64`, `bool` or `string`). Columns that are not listed may be present.

## Validation

The packaged descriptors are validated against `model/parameter.metaschema.yml` with
`simtools-validate-file-using-schema` (CI workflow `CI-schema-validation`):

```console
simtools-validate-file-using-schema \
    --file_directory src/simtools/schemas/model_parameters --file_name '*.schema.yml' \
    --schema_file model/parameter.metaschema.yml --data_type schema
```

Model records are validated against their descriptors with `--data_type model_parameter`.
A model repository checkout is validated with `simtools-maintain-simulation-model-add-production
--check`, which compares the production tables and records of a model version with its `info.yml`
and validates every resolved table (integration test configuration
`maintain_simulation_model_add_production_check.yml`).
