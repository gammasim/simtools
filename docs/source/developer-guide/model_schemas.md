# Model schemas

Model parameters use hierarchical paths such as `telescope.camera.signal_chain.pedestal`. The
schemas that validate them are packaged under `simtools/schemas/`. A path identifies one
versioned parameter; named fields inside a grouped value do not have independent parameter
versions.

## Layout

- `schemas/model/`: shared documents (`parameter.metaschema.json`,
  `definitions.schema.json`, `record.schema.json`, `production.schema.json`,
  `resolved_bundle.schema.json`).
- `schemas/model_parameters/<path as directories>/<leaf>.schema.yml`: one descriptor per
  parameter path, for example `telescope/camera/signal_chain/pedestal.schema.yml`. The
  `parameter` field equals the dotted path of the file.
- Parameter roots are `site`, `array`, `telescope`, `light_source`, `software`, `physics`
  and `conditions`.
- `resources/sim_telarray_parameters.yml` is the sim_telarray registry: the sim_telarray type,
  unit and file flag of each exported parameter, its configuration name, metadata mode and
  table serialization contracts. It is not a model descriptor.

## Validation layers

- `parameter.metaschema.json` checks descriptors. Each descriptor declares its path, schema
  version, description and a Draft 2020-12 `value_schema`.
- `record.schema.json` checks the record envelope (parameter, instrument, parameter version,
  schema version and value). The value is checked against the matching descriptor.
- `production.schema.json` checks selection trees and design references. Namespace nodes group
  paths; leaves select a parameter version or clear it with `null`.
- `definitions.schema.json` defines shared quantities, distributions, variations and table-file
  references. Shared references resolve through local registry resources; nothing is
  retrieved from the network.
- `resolved_bundle.schema.json` checks bundle files (`model.json`).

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

## Validation tests

`tests/integration_tests/data_model/test_model_schemas.py` validates an installed model. The tests
are skipped unless these environment variables are set:

- `SIMTOOLS_MODEL_VALIDATION_PATH`: the `simulation-models` directory. Every record (envelope,
  value and table columns) is checked against its descriptor; descriptors must match the
  installed paths; production tables are checked against `production.schema.json` and reference
  installed versions. A descriptor of a selector alternative may have no records when no installed
  selector record selects one of its `applies_to` values (for example the traced camera window
  while all installed window types are `filter`).
- `SIMTOOLS_MODEL_BUNDLE_PATH`: directory of one model version, with one subdirectory per
  instrument that contains `model.json` (the layout written by simtools). Each bundle is checked
  against `resolved_bundle.schema.json` and its values against their descriptors.

Records that contradict the documented conventions are listed in the test module and are not
accepted by loosening the schemas; the tests fail when a listed record is fixed.
