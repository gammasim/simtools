# simtools-submit-model-parameter-from-external

```{eval-rst}
.. automodule:: simtools.applications.submit_model_parameter_from_external
   :members:
   :exclude-members: main
```

```{eval-rst}
The value is validated against the descriptor of the parameter path and written as a
model record (JSON) with the parameter path, instrument, parameter version, schema version
and value. Metadata is written as a yaml sidecar.

**Command line arguments**

parameter (str)
    Dotted parameter path.
value (str)
    Record value as JSON, in the shape given by the parameter descriptor.
instrument (str)
    Instrument name.
site (str)
    Site location.
parameter_version (str)
    Parameter version.
input_meta (str, optional)
    Input metadata file(s) (yml format).

**Example**

Submit the elevation-axis height of an LST (a quantity record):

.. code-block:: console

    simtools-submit-model-parameter-from-external \\
        --parameter telescope.positioner.elevation_axis_height \\
        --value '{"value": 2.5, "unit": "m"}' \\
        --instrument LSTN-01 \\
        --site North \\
        --parameter_version 1.0.0 \\
        --input_meta elevation_axis_height.metadata.yml
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: submit_model_parameter_from_external
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: submit_model_parameter_from_external_submit_asum_threshold.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: submit_model_parameter_from_external_submit_focus_offset.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: submit_model_parameter_from_external_submit_mirror_list.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: submit_model_parameter_from_external_submit_num_gains_wildcards.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: submit_model_parameter_from_external_submit_reference_point_altitude.yml
```
