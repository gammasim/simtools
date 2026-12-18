# simtools-derive-flasher-dc-relative-photons

```{eval-rst}
.. automodule:: simtools.applications.derive_flasher_dc_relative_photons
   :members:
   :exclude-members: main
```

```{eval-rst}
Derive the relative photon map of a DC flat-fielding device (e.g. ``MSFx-FlashCam-DC``) with obdeect
ray tracing. The Lambertian light of the device (365 nm) is traced pulse by pulse to the camera plane.
Photons are counted per pixel before the light cones, each with its obdeect weight (in [0, 1]); the
per-pixel count is the sum of weights, and the map is normalised to a mean of 1 over existing pixels
with photons. Pixels that are nonexistent, HV-disabled or without photons are 0. The error of each
pixel is ``sqrt(sum of squared weights) / mean``, which reduces to ``sqrt(N) / mean`` for unit weights.

The output is the table of relative photons per pixel (columns ``pixel_id`` and ``relative_photons``) and
the model record ``light_source.emission.dc_illumination.relative_photons_at_pixel`` of the device, which
references the table and keeps the pixel rate of the model (``light_source.emission.dc_illumination.pixel_rate``). With ``--plot``, the application also writes a camera image and a
radial projection of existing pixels against distance from the camera centre in metres.

Pixel assignment uses the camera model: a photon belongs to the nearest pixel centre if it lies inside
that pixel (hexagon with flat-to-flat diameter, or square with side equal to the pixel diameter).
Light in the gaps between pixels is not counted.

The pulses are traced in ``--max_workers`` parallel worker processes (default 1). Pulses are split into
contiguous chunks, and each pulse keeps its own seed, so the output does not depend on the number of workers.
Workers use the ``fork`` start method, so the application runs in parallel on Linux and macOS only.

Not included yet: quantum efficiency, light-cone angular acceptance, electronics, and shadowing by the
camera body and structures.

**Example**

.. code-block:: console

    simtools-derive-flasher-dc-relative-photons \\
        --telescope MSTx-FlashCam \\
        --site North \\
        --model_version 8.0.0 \\
        --number_of_events 1000 \\
        --max_workers 4 \\
        --plot --output_path dc_photons

```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: derive_flasher_dc_relative_photons
   :no-heading:
```
