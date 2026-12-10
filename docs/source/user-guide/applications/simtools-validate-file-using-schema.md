# simtools-validate-file-using-schema

For `--schema_file`, use a local file path, a URL, or a name relative to the
schemas bundled with simtools, such as `sim_telarray_parameters/num_gains.schema.yml`.
Bundled schemas work from any working directory without a source checkout.
An existing local file takes precedence over a bundled schema with the same
relative name; absolute paths always refer to the specified file.

```{eval-rst}
.. automodule:: simtools.applications.validate_file_using_schema
   :members:
   :exclude-members: main
```

## Overview

This application validates YAML, JSON, ECSV, and supported structured HDF5 products against
simtools schemas. Use `file_name` for one file, or use `file_directory` where supported to validate
files in a directory.

When `schema_file` is omitted for model-parameter validation, simtools uses its bundled
model-parameter schemas. The `data_type` option selects the validation mode:

| `data_type` | Purpose |
| --- | --- |
| `data` | Validate ordinary data files. |
| `metadata` | Validate metadata files. |
| `schema` | Validate a schema document against a metaschema. |
| `model_parameter` | Validate model-parameter files using the model-parameter schemas. |
| `reduced_event_data` | Validate a reduced-event HDF5 product. |
| `trigger_histograms` | Validate a trigger-histogram HDF5 product. |

Pass `schema_file` when the schema is not selected automatically. Use `check_exact_data_type` to
require the exact declared data type, and `ignore_software_version` to skip software-version
checks where appropriate.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: validate_file_using_schema
   :no-heading:
```

## Examples

### Data and metadata

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_ecsv_validate_data.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_ecsv_validate_metadata.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_json_validate_data.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_json_validate_data_schema_from_meta.yml
```

### Model parameters

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_json_validate_model_parameter.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_json_validate_data_from_directory.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_validate_directory_of_model_parameters.yml
```

### Schemas

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_json_validate_schema-0.2.0.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_json_validate_schema-0.3.0.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_yml_validate_schema.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: validate_file_using_schema_yml_validate_schema_schema_from_meta.yml
```
