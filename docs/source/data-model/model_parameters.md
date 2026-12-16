# Simulation Model Parameters

## Overview

The simulation model describes the CTAO instruments and sites with hierarchical parameter
paths. A path is a dotted name built from lowercase segments, for example
`telescope.optics.primary.segmented.mirror_panel` or `environment.nsb.scaling`. Its roots are
`array`, `telescope`, `light_source`, `software`, `physics` and `environment`.

Three kinds of files define the model. The shared schema documents and the parameter
descriptors are packaged with simtools; the records and production tables are in the
simulation-model repository (`simulation-models/`), which simtools reads at run time.

| File | Content |
| --- | --- |
| `schemas/model_parameters/<path as directories>.schema.yml` | Descriptor: allowed values, units, optionality and table columns of one path. |
| `simulation-models/model_parameters/<owner>/<path>/<leaf>-<version>.json` | Record: one value of a path, with its parameter version. |
| `simulation-models/model_parameters/<owner>/<path>/<table>.ecsv` | Table referenced by a record. |
| `simulation-models/productions/<model_version>/<table>.json` | Production table: the parameter versions an element, design, site or `global` uses. |

The shared documents that validate these files are described in
[Model schemas](../developer-guide/model_schemas.md).

## Descriptors

A descriptor is a YAML document, one per parameter path:

```yaml
---
schema_version: 1.0.0
parameter: telescope.camera.signal_chain.sampling_rate
description: Sampling rate for the camera model.
value_schema:
  type: object
  additionalProperties: false
  required:
  - value
  - unit
  properties:
    value:
      type: number
    unit:
      const: GHz
```

- `parameter` equals the dotted path; the file is `<path as directories>.schema.yml`.
- `value_schema` is a Draft 2020-12 JSON schema of the record value. Quantities are
  `{"value", "unit"}` nodes; the unit is fixed or constrained by the schema.
- `optional: true` allows an explicit `null` in a production table, set as the whole value of the
  path, that clears the value inherited from the design (the parameter is then absent for that
  element). Without the key, a value is required whenever the path applies and `null` is
  rejected. The flag does not decide whether a design provides the path; `selector` and
  `applies_to` do.
- `selector` and `applies_to` describe alternative branches of a value, for example the
  photodetector type. `table` lists the required columns of a table.

The value shape of a path is therefore read from its descriptor, not from the record.

Units are data, not part of names: parameter paths, record fields and table columns carry no unit
suffixes such as `_cm` or `_deg`. A physical value in a record is a quantity node with `value`
and `unit` keys, described in the descriptor with the shared definitions (for example
`urn:simtools:model:definitions:1.0.0#/$defs/length_quantity`); a table column gives its unit in
the descriptor's `unit` field.

## Records

A record stores one value of one path and one parameter version:

```json
{
  "parameter": "telescope.camera.signal_chain.sampling_rate",
  "instrument": "MSTx-FlashCam",
  "parameter_version": "1.0.0",
  "schema_version": "1.0.0",
  "value": {"value": 0.25, "unit": "GHz"}
}
```

- `parameter` and `parameter_version` identify the entry; the file name is
  `<leaf>-<parameter_version>.json`.
- `instrument` is the owner: an element, a design, `OBS-<site>` or `global`.
- `schema_version` is the descriptor version the value conforms to.
- A table-valued value is `{"table": "<file>.ecsv"}`; the table file is stored next to the record.

A value is one of:

- a scalar, a list or an object, as the descriptor declares;
- a quantity node `{"value": ..., "unit": ...}`;
- a selection node, for example `{"selected": "pmt"}`, whose branches are described by the
  descriptor;
- a table reference `{"table": "<file>.ecsv"}`.

## Production tables

A production table lists, for one owner and one model version, which parameter version each
path uses. The tables are the `simulation-models/productions/<model_version>/` files:

```json
{
  "production_table_name": "LSTN-01",
  "model_version": "8.0.0",
  "design": "LSTN-design",
  "parameters": {
    "telescope": {
      "camera": {"signal_chain": {"sampling_rate": "1.0.0"}},
      "position": "1.0.0"
    }
  }
}
```

- `production_table_name` is the owner: a telescope or light-source name, a design name
  (for example `LSTN-design`), `OBS-North` or `OBS-South`, or `global`.
- `design` names the table the owner inherits from. Paths of the owner replace inherited
  paths; an inherited path is cleared by `null`.
- `parameters` is a tree of namespaces; each leaf is a parameter version or `null`.

Design tables are inheritance sources only. A telescope table is resolved with its design and
its site table; `global` applies to every element.

## Resolved bundles

Resolving a production table gives its applicable records after design inheritance. A bundle
is written as a directory:

```text
<bundle>/
  model.json
  assets/<owner>/<dotted.path>/<table>.ecsv
```

`model.json` has the fields `format` (`ctao.simulation-model.resolved`), `format_version`,
`model_version`, `instrument`, `design` (`null` for `global`), `parameters` and `absent`.
Each entry of `parameters` has `value`, `parameter_version`, `owner` (the table that defines
the record) and `schema_version`. `absent` lists the paths cleared by `null`. Table references in
`value` are bundle-relative paths under `assets/`. The layout is described by
`resolved_bundle.schema.yml`.

## Overrides

A model can change values in memory without changing the repository. Overrides are given per
element as `{element: {path: value}}`. The element is the model's element name, its design,
`OBS-<site>` or `global`. Each value is validated against the descriptor of its path.

## Using parameters in code

Code reads model parameters through `ModelParameter` methods (`value`, `quantity`, `table`,
`has`, `parameter_version`, `override`). See
[Model access](../developer-guide/model_access.md).

The sim_telarray configuration uses different names and units. `simtools/model/model_export.py`
and `simtools/model/export_*.py` map the model paths to them, using the sim_telarray registry
(`resources/sim_telarray_parameters.yml`); no other module uses sim_telarray names.
