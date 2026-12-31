# simtools-analyze-pedestals

```{eval-rst}
.. automodule:: simtools.applications.analyze_pedestals
   :members:
   :exclude-members: main
```

The statistics pool all ADC samples of all pedestal events per pixel and gain channel.
Compare two sets of summaries with `simtools-compare-science-results --comparison_type pedestals`.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: analyze_pedestals
   :no-heading:
```

## Integration example

```{eval-rst}
.. simtools-integration-example::
   :file: analyze_pedestals.yml
```
