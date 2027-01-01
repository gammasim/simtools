# simtools-analyze-flasher-response

```{eval-rst}
.. automodule:: simtools.applications.analyze_flasher_response
   :members:
   :exclude-members: main
```

Analyze raw HG and LG calibration waveforms from a flasher intensity sequence.
The application writes per-event and summary ECSV tables and a PDF containing
peak, ADC sum, width, and mean-waveform plots. Error bars show event-to-event
standard deviations; the peak curve is the mean of individual-event peaks.

Supply one file per intensity, or one file containing all steps in declared
order. `events_per_level` gives the requested counts; one value broadcasts to
all steps. With one file per level, fewer recorded events are accepted, including
zero. The summary reports recorded and expected counts; a zero-event level has
unavailable (`NaN`) measurements rather than zero signal. Response statistics
use recorded events only and can be biased by the trigger. For a single file
containing multiple levels, a nonzero event count must match exactly so that level
assignment is unambiguous; an entirely empty file is reported as zero for every level. The illumination axis is the requested photon count,
not detected p.e.

Monitoring pedestals are converted to per-sample values separately for both
gains. If monitoring is unavailable, provide an explicit per-sample pedestal.
There is no automatic baseline estimate from possibly saturated pulse tails.
The summary table also gives the pulse timing of the mean waveform of each step, pixel and gain,
measured on the contiguous pulse containing the maximum, with linear interpolation between
samples at threshold crossings:

- `rise_time_ns`: 10 to 90 % of the peak;
- `fall_time_ns`: 90 to 10 % of the peak;
- `mean_time_ns`: signal-weighted mean time between the 10 % crossings, counted from the first
  sample;
- `fwhm_ns`: full width at half maximum.

A quantity is `NaN` without recorded events, with a non-positive peak, or if a crossing it needs
lies outside the readout window. At intensities where the signal does not exceed the noise,
the values describe noise fluctuations; the science-test entity reports omit timing at
intensities with a mean charge not above 5 times the median `adc_sum_noise` of the channel,
the cut of the flasher response comparison.

`adc_sum_noise` is the pedestal noise of the ADC sum: the monitoring noise per sample
times the square root of the number of samples (samples taken as uncorrelated);
it is `NaN` without monitoring noise.
A pulse lacking width crossings inside the readout window is flagged as truncated;
its ADC sum covers only the recorded window.

With one file per intensity, `flasher_camera_summary.ecsv` gives the response of all pixels per
intensity and gain: trigger fraction (triggered over simulated events), mean photoelectrons and
charge per pixel, pixel-to-pixel spread of the mean charge, event-to-event resolution of the
camera mean charge and saturated pixel fraction (of the gain-switched charge: the fraction
where the channel in use clips). With `--model_version` and `--site`, the ADC
ceiling of the telescope model also gives the gain-switched charge: the high-gain charge of a
pixel, or, if its trace reaches the ceiling, the low-gain charge times the measured ratio of the
two gains. Charges are the sum over the full readout window and refer to triggered events.

Intensities below 0.5 photoelectrons per pixel also give the charge per photoelectron and the
pixel charge spectrum (`flasher_spe_spectrum.ecsv`). Read out every event for such intensities
with the chain option `sim_telarray:forced_readout=true` of `simtools-simulate-flasher`.
obdeect writes triggered events only.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: analyze_flasher_response
   :no-heading:
```

## Workflow

Run the configurations under `tests/integration_tests/config/` with
`simtools-run-application --config_file <workflow.yml> --replace __OUTPUT__=<directory>`.
The direct-injection and full-simulation configurations run the existing flasher
application followed by the analyzer. Use more events and intensity levels for
statistical studies. Synthetic response tables test software behavior; comparison
with measured curves requires measured tables and matching camera settings.

The saturation scan workflows record a longer readout window to include broadened
pulses. For whole-camera bright flashes, set `MAX_PHOTOELECTRONS=25000000` before
running the workflow; the integration test sets this capacity automatically.
The full-simulation smoke test uses photon bunches of 100 for speed. Use bunches
of one and more events when studying photon statistics or comparing measurements.
The direct-injection workflow also writes a matched linear/clipped control under
`linear/`, with the non-linear pulse tables disabled.

```{eval-rst}
.. simtools-integration-example::
   :file: validate_saturation_direct_injection_lst.yml
```
