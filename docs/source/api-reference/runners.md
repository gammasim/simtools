(runners)=

# Runners for simulation software

Support modules for running simtools, CORSIKA, and sim_telarray.

## Science workflows

```{eval-rst}
.. automodule:: science_tests
   :members:
```

## simtools_runner

(simtools-runner-1)=

```{eval-rst}
.. automodule:: runners.simtools_runner
   :members:
```

## stages

(simulation-stages)=

Simulation stages (e.g. CORSIKA, sim_telarray), the data products connecting them, and
simulation chains.

```{eval-rst}
.. automodule:: runners.stages
   :members:
```

## stage_types

```{eval-rst}
.. automodule:: runners.stage_types
   :members:
```

## chain_runner

(chain-runner)=

```{eval-rst}
.. automodule:: runners.chain_runner
   :members:
```

## corsika_stage

(corsika-stage)=

```{eval-rst}
.. automodule:: runners.corsika_stage
   :members:
```

## stream_fanout

The obdeect CORSIKA stream fan-out uses bounded-memory concurrent consumers by default. In
sequential mode it spools the input stream and feeds each consumer in order. CORSIKA 7 and
sim_telarray sequential runs retain the cooperative ``multipipe_corsika`` behavior.

```{eval-rst}
.. automodule:: runners.stream_fanout
   :members:
```

## sim_telarray_stage

(sim-telarray-stage)=

```{eval-rst}
.. automodule:: runners.sim_telarray_stage
   :members:
```

## simtel_runner

(simtel-runner-1)=

```{eval-rst}
.. automodule:: simtel.simtel_runner
   :members:
```

## runner_services

(runner-services1)=

```{eval-rst}
.. automodule:: job_execution.runner_services
   :members:
```

## setting_workflow

```{eval-rst}
.. automodule:: runners.setting_workflow
   :members:
```

## setting_review

Summaries of executed setting workflows for review and generation of production info.yml changes.

```{eval-rst}
.. automodule:: runners.setting_review
   :members:
```

## runtime_releases

```{eval-rst}
.. automodule:: runners.runtime_releases
   :members:
```

## Simulation software

```{eval-rst}
.. automodule:: simulation_software.atmosphere
   :members:

.. automodule:: simulation_software.flasher_stream
   :members:

.. automodule:: simulation_software.light_sources
   :members:

.. automodule:: simulation_software.optics
   :members:

.. automodule:: simulation_software.programs
   :members:

.. automodule:: simulation_software.obdeect.atmosphere
   :members:

.. automodule:: simulation_software.obdeect.optics
   :members:

.. automodule:: simulation_software.obdeect.sources
   :members:

.. automodule:: simulation_software.obdeect.streams
   :members:
```

## Simulation chain stages

```{eval-rst}
.. automodule:: runners.adapter_stages
   :members:

.. automodule:: runners.atmosphere_stage
   :members:

.. automodule:: runners.camera_stage
   :members:

.. automodule:: runners.chain_spec
   :members:

.. automodule:: runners.light_emission_runner
   :members:

.. automodule:: runners.light_source_stages
   :members:

.. automodule:: runners.light_source_simulation
   :members:

.. automodule:: runners.multi_illuminator_simulator
   :members:

.. automodule:: runners.optics_stage
   :members:
```

### flasher_dc_photons

```{eval-rst}
.. automodule:: simtools.runners.flasher_dc_photons
   :members:
```
