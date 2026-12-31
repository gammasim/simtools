# simtools-validate-calibration-devices

```{eval-rst}
.. automodule:: simtools.applications.validate_calibration_devices
   :members:
   :exclude-members: main
```

Writes `calibration_device.yml` (uniformity of the camera illumination, pulse widths, beam
width, blocked fraction, requirements and measurements), `flasher_illumination.ecsv` and
`flasher_pulse_shape.ecsv`. The values are recorded without a verdict. The assumptions are those
of {mod}`science_tests.calibration_devices`.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: validate_calibration_devices
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: validate_calibration_devices_lstn-01.yml
```
