(camera)=

# Camera

### camera_efficiency

The `camera_efficiency` module calculates telescope throughput and NSB rates from validated model
tables. A {ref}`TelescopeModel <telescope-model>` and a few physical parameters (zenith angle,
etc.) are required inputs.

```{eval-rst}
.. automodule:: camera.camera_efficiency
   :members:
```

### camera_efficiency_calculator

```{eval-rst}
.. automodule:: simtools.camera.camera_efficiency_calculator
   :members:
```

### camera_efficiency_workflow

```{eval-rst}
.. automodule:: simtools.camera.camera_efficiency_workflow
   :members:
```

### flasher_dc_pixel_map

```{eval-rst}
.. automodule:: simtools.camera.flasher_dc_pixel_map
   :members:
```

## Single photon-electron spectral analysis

### single_photon_electron_spectrum

```{eval-rst}
.. automodule:: camera.single_photon_electron_spectrum
   :members:
```

## Trace analysis

### trace_analysis

```{eval-rst}
.. automodule:: camera.trace_analysis
   :members:
```

## window_transmittance

Camera-window transmittance derived from the measured camera filter.

```{eval-rst}
.. automodule:: simtools.camera.window_transmittance
   :members:
```

## flasher_camera_response

```{eval-rst}
.. automodule:: simtools.camera.flasher_camera_response
   :members:
```

## waveform_metrics

```{eval-rst}
.. automodule:: simtools.camera.waveform_metrics
   :members:
```

## event_images

```{eval-rst}
.. automodule:: simtools.camera.event_images
   :members:
```

## Camera-model backends

The camera-model export is selected by backend name through the simulation software catalog
(``camera_model_backend``). Callers use the request type and the contract; backend modules are
loaded by name.
Backends may also provide the in-memory export capability. The obdeect backend supports it;
the sim_telarray backend implements the write contract only.

```{eval-rst}
.. automodule:: simtools.camera.backends.interface
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.sim_telarray
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.backend
   :members:
```

### obdeect camera model

The obdeect exporter translates the simulation model using sim_telarray reference conventions.
When a model parameter is absent, values taken from the reference defaults are identified in the
exported provenance by their source and checked source revision. Array trigger groups follow the
same reference interpretation; its common-multiplicity requirement applies to this export.

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model_spe
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model_geometry
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model_optics
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.array_trigger
   :members:
```

## image_parameters

```{eval-rst}
.. automodule:: simtools.camera.image_parameters
   :members:
```
