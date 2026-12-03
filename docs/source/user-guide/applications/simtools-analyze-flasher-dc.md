# simtools-analyze-flasher-dc

Compare matched DC pedestal files against a relative photon map. Rates are in GHz and the
first file must have zero DC rate. The output contains per-pixel monitoring rates, expected
DC rates, residuals, mean waveform baselines, within-waveform variances and disabled flags.
The JSON summary averages only pixels with positive map entries. Disabled flags include
trigger-current exclusions and do not identify nonexistent pixels by themselves.

```{eval-rst}
.. automodule:: simtools.applications.analyze_flasher_dc
   :members:

.. simtools-cli-help::
   :application: analyze_flasher_dc
   :no-heading:
```
