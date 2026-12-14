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
    instrument name.
site (str)
    site location.
parameter_version (str)
    Parameter version.
input_meta (str, optional)
    input meta data file (yml format)

**Example**

Submit the number of gains for the LSTN-design readout chain:

.. code-block:: console

    simtools-submit-model-parameter-from-external \\
        --parameter telescope.camera.signal_chain.gain_channels \\
        --value '["high_gain", "low_gain"]' \\
        --instrument LSTN-design \\
        --site North \\
        --parameter_version 0.1.0 \\
        --input_meta num_gains.metadata.yml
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
