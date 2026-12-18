# simtools-derive-camera-window-transmittance

```{eval-rst}
.. automodule:: simtools.applications.derive_camera_window_transmittance
   :members:
   :exclude-members: main
```

## Description

Derives the `telescope.camera.window.traced.internal_transmittance` table of a telescope model
from two other parameters of the same model: `telescope.camera.window.filter.transmission` (the
measured window transmission) and `telescope.camera.window.traced.refractive_index`.

The measured filter contains the reflection losses of the two window surfaces and the
absorption in the window material. A traced window (obdeect) computes the reflections itself
from the refractive index, so its transmittance table must contain only the absorption.
The application therefore divides the filter by the transmission of two surfaces,

    transmittance(λ) = transmission(λ) / (1 - R(λ))²,   R = ((n - 1) / (n + 1))²,

with n the refractive index at each filter wavelength, and clips values above one to one. The
refractive index is interpolated linearly and held constant outside its table; a table with a
single row is a constant refractive index.

Use `--refractive_index_file` to supply a refractive-index table in place of the model parameter.
The result is an ECSV table with a provenance sidecar in the same directory. To use the result in
a setting workflow, pass it to `simtools-submit-model-parameter-from-external`.

The derivation assumes the filter measures only the window at normal incidence and that the
measured sample has the same thickness as the modeled window. It rejects angular filter tables
and ignores multiple reflections inside the plate.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: derive_camera_window_transmittance
   :no-heading:
```

## Example

```{eval-rst}
.. simtools-integration-example::
   :file: derive_camera_window_transmittance.yml
```
