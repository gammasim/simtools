(simtelarray)=

# sim_telarray

Support modules for running sim_telarray. Model parameters are exported to
sim_telarray configuration files; importing model parameters from sim_telarray
configuration files is not supported.

## bias-curve-generator

(bias-curve-generator-1)=

```{eval-rst}
.. automodule:: simtel.bias_curve_generator
   :members:
```

## nsb-trigger-calculator

(nsb-trigger-calculator-1)=

```{eval-rst}
.. automodule:: simtel.nsb_trigger_calculator
   :members:
```

## simtel_config_writer

(simtel-config-writer-1)=

```{eval-rst}
.. automodule:: simtel.simtel_config_writer
   :members:
```

## sim_telarray_metadata

The CTAO DataProducts metadata bridge maps resolved production settings to the installed model's
FITS keywords; the module also validates sim_telarray metadata against the meta-parameter registry.

(simtel-validate-metadata-1)=

```{eval-rst}
.. automodule:: simtel.sim_telarray_metadata
   :members:
```

## metadata_reader

```{eval-rst}
.. automodule:: simtel.metadata_reader
   :members:
```


## simtel_seeds

(simtel-seeds-1)=

```{eval-rst}
.. automodule:: simtel.simtel_seeds
   :members:
```

## segmentation

```{eval-rst}
.. automodule:: simtel.segmentation
   :members:
```

## photon_bunch_file

```{eval-rst}
.. automodule:: simtel.photon_bunch_file
   :members:
```

## shower_transmission

```{eval-rst}
.. automodule:: simtel.shower_transmission
   :members:
```

## simtel_file_writer

(simtel-file-writer-1)=

```{eval-rst}
.. automodule:: simtel.simtel_file_writer
   :members:
```

## table_serializers

Schema-declared contracts determine the column selection, units, ordering, and
numeric representation of temporary sim_telarray tables. The serializers reject
incomplete contracts and invalid matrix grids before creating a configuration.

```{eval-rst}
.. automodule:: simtel.table_serializers
   :members:
```

## simtel_io_metadata

(simtel-io-metadata-1)=

```{eval-rst}
.. automodule:: simtools.sim_events.simtel_io_metadata
   :members:
```

## file_inspector

```{eval-rst}
.. automodule:: simtel.file_inspector
   :members:
```

## simtel_event_reader

(simtel-event-reader-1)=

```{eval-rst}
.. automodule:: simtel.simtel_event_reader
   :members:
```


## multi_illuminator_simulator

(multi-illuminator-simulator)=

```{eval-rst}
.. automodule:: simtel.multi_illuminator_simulator
   :members:
```

## simulator_array

(simulate-array-1)=

```{eval-rst}
.. automodule:: simtel.simulator_array
   :members:
```

## simulator_light_emission

(simulate-light-1)=

Use `simulate()` or `prepare_run()` to run a light-emission chain. This runner uses the shared
runner base and does not expose `SimtelRunner`'s direct `run()` loop or per-run command seed
modifier.

```{eval-rst}
.. automodule:: simtel.simulator_light_emission
   :members:
```

## simulator_ray_tracing

(simulate-ray-tracing-1)=

```{eval-rst}
.. automodule:: simtel.simulator_ray_tracing
   :members:
```

## pulse_shapes

(pulse_shapes-1)=

```{eval-rst}
.. automodule:: simtel.pulse_shapes
   :members:
```

## Native configuration and file formats

```{eval-rst}
.. automodule:: simtel.model_writer
   :members:

.. automodule:: simtel.light_emission_config_writer
   :members:
```

## pulse_response

```{eval-rst}
.. automodule:: simtools.simtel.pulse_response
   :members:
```

```{eval-rst}
.. automodule:: simtools.simulation_software.obdeect.simtel
   :members:
```
