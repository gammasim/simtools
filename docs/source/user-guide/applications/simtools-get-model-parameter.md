# simtools-get-model-parameter

```{eval-rst}
.. automodule:: simtools.applications.get_model_parameter
   :members:
   :exclude-members: main
```

```{eval-rst}
The application reads one model parameter record by its dotted parameter path (for example
``telescope.optics.primary.segmented.facets``) for an element or observatory of a model version.
The record holds the parameter version, the schema version and the value.

The output is either printed (default) or written to a JSON file with ``--output_file``.
Table-valued parameters keep their table reference in the value; the table itself is not
exported.

**Command line arguments**

parameter (str, required)
    Dotted parameter path.

parameter_version (str, optional)
    Required parameter version; the application fails if the model has another version.

model_version (str, required)
    Model version.

site (str, required)
    South or North.

telescope (str, optional)
    Telescope name (for example LSTN-01). Without a telescope the observatory record is read.

output_file (str, optional)
    Output file name for the record (JSON); a metadata sidecar is written next to it.

**Raises**

ValueError if the parameter is not defined for the element or the version does not match.

**Example**

Print the ground and UTM position record of MSTN-09 for a model version.

.. code-block:: console

    simtools-get-model-parameter --parameter telescope.position \\
            --site North --telescope MSTN-09 \\
            --model_version 8.0.0

Write the record of the observatory array layouts to a JSON file.

.. code-block:: console

    simtools-get-model-parameter --parameter array.layout \\
            --site North \\
            --model_version 8.0.0 \\
            --output_file array_layout.json
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: get_model_parameter
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: get_model_parameter_array_element_position_ground.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: get_model_parameter_site_parameter.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: get_model_parameter_telescope_model_version.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: get_model_parameter_telescope_parameter_version.yml
```
