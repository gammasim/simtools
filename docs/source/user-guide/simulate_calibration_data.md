# Simulate Calibration Data

simtools supports calibration simulations needed to configure, validate, and monitor CTAO
instrument response models. This section summarizes the main calibration simulation use cases.
Detailed command-line usage is documented in the [Applications](applications.md) reference.

## Pedestal events

Pedestal simulations provide camera baseline and noise information. They are used to study dark
pedestals, NSB-dependent pedestal shifts, and readout behavior without air-shower input.

## Flashers

Flasher simulations model controlled light delivered to the camera. They are used for gain
calibration, timing alignment, and cross-checks of photo-detection and readout response.

### FlashCam DC flasher

The DC flat-fielding device provides continuous light. Its properties, including wavelength and
angular distribution, are defined by the selected simulation model. The simulation represents its
contribution as an additional per-pixel rate:

```text
dc_background_rate_i approximately = R_dc * w_i * qe_rel_i
```

* ``R_dc``: nominal photoelectron rate in GHz for average photon illumination and
  nominal pixel detection efficiency.
* ``w_i``: relative photon illumination at the light-cone entrance (mean 1 over
  existing pixels with photons).
* ``qe_rel_i``: relative pixel detection efficiency applied by sim_telarray.

The DC term is divided by sim_telarray's NSB scaling, mirror and camera degradation, and
photo-electron collection efficiency. Pixel-to-pixel relative detection efficiency is
then applied to the combined background. A constant NSB off-axis response
(``telescope.camera.night_sky.off_axis_response``) is required.

Set the DC rate to zero for an "off" run. The difference between matching "on" and "off" runs
isolates the DC contribution, approximately ``R_dc * w_i * qe_rel_i``.

Run matching DC on and off simulations as shown in
{doc}`applications/simtools-simulate-flasher`. Choose a model version and array layout whose
telescopes have the intended DC device and relative pixel map configured. To derive a map for a
model, see {doc}`applications/simtools-derive-flasher-dc-relative-photons`.

The relative map is the photon count per pixel before the light cones, from a Lambertian source traced
with obdeect. It does not include quantum efficiency, light-cone angular acceptance or shadowing by
the camera body and structures yet.

## Muons

Muon simulations provide optical throughput calibration inputs based on ring images. The resulting
datasets support mirror and camera efficiency studies in pipeline validation workflows.

## Illuminators

Illuminator simulations describe external calibrated light sources used to probe telescope optics
and camera response under controlled conditions.
