# simtools-evaluate-camera-window-optics

Compare star images for three cases: no window traced (the filter transmission only),
a traced flat window, and a traced spherical window. The flat window is a spherical window with
infinite radius: same thickness, material tables and flange plane (outer face at the flange
plane). The application uses identical photons for all cases and scans a fixed radial camera
direction from the centre to the instrumented camera edge. It reports the weighted image centre,
D80, window transmission and the ray angles. The wavelength and number of photons are
configurable.

- **reference:** the window is not refracted (`telescope.camera.window.model` selects `filter`).
  The model's wavelength-only `telescope.camera.window.filter.transmission` is applied once as a
  constant weight (the sim_telarray-style treatment).
- **flat, spherical:** the window is traced (`traced`) with Snell refraction, Fresnel losses and
  bulk absorption from the `telescope.camera.window.traced.*` tables. The filter transmission is
  not applied.

The main result is the spherical-minus-flat change of centroid and D80
(`*_vs_flat_*` columns); the `*_vs_reference_*` columns compare each traced window with the
no-window treatment. The ring between aperture and outer diameter is transparent: for the
spherical window it is a flat ring at the height of the cap edge (`flat_rim`), for the flat window
the plate extends to the outer diameter; the fillet between cap and flange is not represented.
The star is at infinity, and the same effective focal length converts focal-plane displacements
to sky angles in all cases. Window transmission is averaged over light reaching the window; it is
distinct from the total telescope effective area.

Photon angles are set by the mirror panels: a ray reaches the window only after reflection from a
panel, so the angle to the optical axis lies between the angles to the innermost and outermost
panels, widened by the field offset. The table records the observed minimum and maximum angle
(`ray_angle_*_deg`, measured on the reference rays before any window), the expected panel range
(`panel_ray_angle_range_deg` in the metadata, 1 deg tolerance) and a flag
`ray_angle_within_panel_range`; a warning is logged when the check fails. The ray angle equals the
incidence angle on the flat window; the incidence angle on the spherical surface is not recorded.

The summary table `camera_window_centroid_summary.ecsv` (also logged) gives the camera-axis x and y
centroid shifts per offset in degrees and focal-plane millimetres for flat minus no window,
spherical minus no window and spherical minus flat. The result table `camera_window_optics.ecsv`
records the inputs and all measurements. The figure
`camera_window_optics.png` compares image shifts, D80 and transmission; `camera_window_images.png`
shows flat and spherical images at the centre, an intermediate offset and the edge.

```{eval-rst}
.. automodule:: simtools.applications.evaluate_camera_window_optics
   :members:
   :exclude-members: main
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: evaluate_camera_window_optics
   :no-heading:
```

## Example

```{eval-rst}
.. simtools-integration-example::
   :file: evaluate_camera_window_optics.yml
```

The study requires a single-mirror telescope, spherical window geometry, and a wavelength-only
filter table. It
stops if an obscurer interrupts a photon within the window, because that photon's full window
transmission cannot be determined. The window parameters in the LST models are development placeholders: the flange offset has no
source, and the radius of curvature, refractive index and the thickness behind the transmittance
table are assumptions (see the setting workflows' `input.meta.yml`). The result is a model
comparison, not a measured PSF or a
validated prediction for the outer window region.
