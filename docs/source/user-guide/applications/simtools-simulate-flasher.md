# simtools-simulate-flasher

```{eval-rst}
.. automodule:: simtools.applications.simulate_flasher
   :members:
   :exclude-members: main
```

```{eval-rst}
The flasher simulation allows for two different run modes:

1. Direct injection of light into the camera (bypassing the telescope optics).
2. Simulation of light emission from the source using the light-emission package from sim_telarray.

Full-simulation flat-fielding uses the source geometry and angular distribution to illuminate
the camera, but sets ``Bypass_Optics=1`` in sim_telarray, bypassing telescope optics in this case.
Both modes produce sim_telarray events for standard analysis or
visualization with 'simtools-plot-simtel-events'.

**Simulation chain**

In full-simulation mode, ``--simulation_software`` lists the stages that simulate one telescope
(default ``light_emission sim_telarray``: the sim_telarray LightEmission program, then
sim_telarray). Each stage is ``STAGE`` or ``STAGE:KEY=VALUE,...``; the chain starts with a light
source stage and has no ``corsika`` stage. The direct-injection run mode accepts only the default.

.. code-block:: console

    simtools-simulate-flasher --run_mode full_simulation --light_source_type flat_fielding \
    --model_version 7.0.0 --site North --telescopes MSTN-04 \
    --simulation_software obdeect_flasher sim_telarray:bypass_optics=camera_entrance

See :doc:`/components/obdeect` for the stages. With the ``obdeect_flasher`` stage, the tabulated
angular distribution, the beam pointing offset and the photon-number fluctuation of the flasher
model apply; these are not used by the sim_telarray light emission.

For multiple emitted-photon levels, ``--max_workers`` greater than one runs each level
as a separate simulation, with successive run numbers and output directories such as
``run000100/`` and ``run000101/`` below the output path. A single worker writes the
full sequence to one file. Size the worker count for the CPU, memory and disk resources
available; each level runs its own light-emission and sim_telarray chain.


**Photon counts and matching run modes**

The ``flasher_photons`` setting has a different meaning in each run mode:

.. list-table:: Photon count meanings by run mode
   :header-rows: 1

   * - Run mode
     - Meaning of ``flasher_photons``
   * - ``direct_injection``
     - Overrides the model parameter ``flasher_photons_at_pixel``, setting the injected photon
       count per pixel.
   * - ``full_simulation``
     - Sets the number of photons emitted by the flasher source and passed to sim_telarray.

For a matched comparison, determine the expected camera illumination for the chosen source,
wavelength, pulse, and telescope, then derive the direct per-pixel setting. Validate it with signal
distributions and a separate per-pixel mean and variance analysis; the comparison below summarizes
signals across pixels and events.

**Comparing signal outputs**

Compare the sim_telarray files with ``simtools-compare-productions`` in signal mode. Quote file
patterns so the application can expand them:

.. code-block:: console

    simtools-compare-productions \
        --comparison_level signal \
        --production direct_injection "/path/to/direct/*.simtel.zst" \
        --production full_simulation "/path/to/full/*.simtel.zst" \
        --telescope_name LSTN-01 \
        --output_path flasher-comparison

The ``signals.png`` plot compares integrated-signal distributions across pixels and events.
Its legend identifies productions only; it does not display means or match pixels between files.
For mean-based scaling, use
``simtools.production_configuration.comparison.collect_signal_metrics`` and calculate
``metrics.signals.mean()`` for each returned production metric, grouped by telescope. See
:doc:`simtools-compare-productions` for comparison options and outputs.

**Example Usage**

1. Simulate a single telescope:

    .. code-block:: console

        simtools-simulate-flasher --run_mode full_simulation \
        --light_source_type flat_fielding --model_version 7.0.0 \
        --site North --telescopes MSTN-04 --run_number 10

2. Simulate several telescopes:

    .. code-block:: console

        simtools-simulate-flasher --run_mode full_simulation \
        --light_source_type flat_fielding --model_version 7.0.0 \
        --site North --telescopes MSTN-04 MSTN-05 --run_number 10

3. Simulate all telescopes from an array layout:

    .. code-block:: console

        simtools-simulate-flasher --run_mode full_simulation \
        --light_source_type flat_fielding --model_version 7.0.0 \
        --site North --array_layout_name alpha --run_number 10

4. Simulate flashers for direct injection:

    .. code-block:: console

        simtools-simulate-flasher --run_mode direct_injection \
        --light_source MSFx-FlashCam --model_version 7.0.0 \
        --array_layout_name subsystem_msts --site South \
        --run_number 3 --number_of_events 20 \
        --flasher_photons 10 30 100 --max_workers 4

**Command Line Arguments**

run_mode (str, required)
    Run mode, either "direct_injection" or "full_simulation".
telescopes (str, optional)
    One or more telescope names (e.g. LSTN-01, MSTN-04, SSTS-04, ...).
    Use for single-telescope or multi-telescope simulations.
array_layout_name (str, optional)
    Name of the array layout. In full-simulation mode, all telescopes from this layout
    are simulated (one run per telescope).
site (str, required)
    Site name (North or South).
light_source (str, optional)
    Explicit calibration light source model, e.g. MSFx-FlashCam.
light_source_type (str, optional)
    Light source type, e.g. flat_fielding. Recommended for array-style simulations
    because the corresponding flasher model is read from the simulation-model repository
    for each telescope.
number_of_events (int, optional):
    Number of events to simulate (default: 1). Can be a single value or a list.
max_workers (int, optional)
    Maximum number of direct-injection intensity runs to execute concurrently
    (default: 1, sequential). This option applies to direct-injection mode.
max_photoelectrons (int, optional)
    Override sim_telarray's maximum photoelectrons per telescope event. The value must be
    at least 1,000 and less than 500,000,000. When omitted, sim_telarray's default or the
    ``MAX_PHOTOELECTRONS`` environment variable applies.
flasher_photons (int, optional)
    Photon intensity; its meaning depends on the run mode as described above. Can be a single
    value or a list for filter wheel sequences.
model_version (str, optional)
    Version of the simulation model.
run_number (int, optional)
    Run number to use (default: 1, required for direct injection mode).
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: simulate_flasher
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_direct_injection_lst_mst_north.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_direct_injection_lst_north_filter_wheel.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_direct_injection_lst_south.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_direct_injection_mst_flashcam.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_direct_injection_mst_nectarcam.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_full_simulation_alpha_north.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_full_simulation_lst_filter_wheel.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_full_simulation_lst_filter_wheel_single_event_value.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_full_simulation_lst_south.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_full_simulation_mst_flashcam.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_flasher_full_simulation_mst_nectarcam.yml
```

Use `--disable_nsb_autoscaling` to disable the zenith-dependent NSB correction.

```{eval-rst}
**FlashCam DC flasher example**

A DC flasher run adds the nominal ``flasher_dc_pixel_rate`` (GHz) times the relative
photon map (``flasher_dc_relative_photons_at_pixel``) to the NSB rate. sim_telarray
applies relative pixel detection efficiency to the combined background. Each telescope needs a configured
``flat_fielding_dc`` device. Use an array layout whose telescopes all have the intended DC device.
Use a model version containing the DC device and its pixel map. Run the DC "on" and "off" runs with identical settings. The
difference isolates the DC light. The DC LED is continuous; each event is a separate
pedestal readout window sampled while the LED is on or off.

.. code-block:: console

    # DC on
    simtools-simulate-flasher --run_mode dc \\
        --flasher_dc_pixel_rate 3 GHz \\
        --run_number 10 --number_of_events 1000 --label dc-on \\
        --instrument_seed 12345 --simulation_seed 12345 \\
        --array_layout_name your_mst_layout --site North \\
        --model_version "$MODEL_VERSION" \\
        --zenith_angle 20 --azimuth_angle 0

    # DC off
    simtools-simulate-flasher --run_mode dc \\
        --flasher_dc_pixel_rate 0 GHz \\
        --run_number 10 --number_of_events 1000 --label dc-off \\
        --instrument_seed 12345 --simulation_seed 12345 \\
        --array_layout_name your_mst_layout --site North \\
        --model_version "$MODEL_VERSION" \\
        --zenith_angle 20 --azimuth_angle 0

```
