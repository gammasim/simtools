# simtools-simulate-illuminator

```{eval-rst}
.. automodule:: simtools.applications.simulate_illuminator
   :members:
   :exclude-members: main
```

```{eval-rst}
Illuminators are calibration light sources not attached to a particular telescope.
Three modes of operation are supported:

1. Single pair: simulate one illuminator-telescope pair with positions from the model repository.
2. Single pair with configurable position: override the illuminator position and pointing.
3. Multi-pair: simulate all valid illuminator-telescope pairs from the visibility table
   in parallel, using a configurable number of CPU cores.

The stages of the simulation of each illuminator-telescope pair are set with
``--simulation_software`` (default ``light_emission sim_telarray``: the sim_telarray LightEmission
program, then sim_telarray). Each stage is ``STAGE`` or ``STAGE:KEY=VALUE,...``; the chain starts
with a light source stage and has no ``corsika`` stage, for example
``obdeect_illuminator obdeect_atmosphere obdeect_optics sim_telarray:bypass_optics=camera_only``.
See :doc:`/components/obdeect` for the stages.

**Example Usage**

1. Simulate illuminator with positions as defined in the simulation-model repository:

    .. code-block:: console

        simtools-simulate-illuminator --light_source ILLN-01 \
        --telescope MSTN-04 --site North \
        --model_version 7.0.0

2. Simulate at a configurable position (1km above array center) and pointing downwards:

    .. code-block:: console

        simtools-simulate-illuminator --light_source ILLN-01 \
        --light_source_position 0. 0. 1000. \
        --light_source_pointing 0. 0. -1. \
        --telescope MSTN-15 --site North \
        --model_version 7.0.0

    An explicit source position together with downward pointing ``(0, 0, -1)`` places
    the telescope at the array origin. Other setups use the model telescope position.
    Both backends use the model's ``telescope_sphere_radius``.

3. Simulate all valid pairs from the visibility table in parallel:

    .. code-block:: console

        simtools-simulate-illuminator --site North \
        --model_version 7.0.0 --simulate_all

4. Simulate all pairs for a specific illuminator only:

    .. code-block:: console

        simtools-simulate-illuminator --site North \
        --model_version 7.0.0 --simulate_all \
        --light_source ILLN-01

5. Simulate all pairs with explicit worker count:

    .. code-block:: console

        simtools-simulate-illuminator --site North \
        --model_version 7.0.0 --simulate_all \
        --max_workers 8

6. Simulate with a specific wavelength (e.g., 355 nm):

    .. code-block:: console

        simtools-simulate-illuminator --light_source ILLN-01 \
        --telescope MSTN-04 --site North \
        --model_version 7.0.0 --wavelength 355 nm

7. Simulate with multiple wavelengths:

    .. code-block:: console

        simtools-simulate-illuminator --light_source ILLN-01 \
        --telescope MSTN-04 --site North \
        --model_version 7.0.0 --wavelength 355 nm 473 nm

   Add ``--write_hdata`` to any illuminator command to write sim_telarray
   histogram files alongside the simulation output.

8. Simulate all pairs for all wavelengths in model (no wavelength specified):

    .. code-block:: console

        simtools-simulate-illuminator --site North \
        --model_version 7.0.0 --simulate_all

9. Using a config file with specific wavelengths:

    Create a config file (e.g., illuminator_config.yml):

    .. code-block:: yaml

        site: North
        model_version: 7.0.0
        light_source: ILLN-01
        telescope: MSTN-04
        wavelength: [355, 473]

    Then run:

    .. code-block:: console

        simtools-simulate-illuminator --config illuminator_config.yml

10. Summarize the camera images of one illuminator-telescope pair:

    .. code-block:: console

        simtools-simulate-illuminator --light_source ILLN-02 \
        --telescope LSTN-01 --site North --model_version 8.0.0 \
        --number_of_events 20 --wavelength 355 --image_summary

    ``illuminator_summary.ecsv`` holds the photoelectrons per event, the image centroid,
    length and width in camera coordinates (mean over events and standard error);
    ``illuminator_pixels.ecsv`` holds the photoelectrons per pixel. The summary needs
    photoelectrons in the output, so the chain must end in sim_telarray (not
    ``obdeect_camera``), exactly one ``--wavelength``, and at least two recorded events.
    ``simtools-compare-science-results --comparison_type illuminator`` compares these
    products.

**Command Line Arguments**

light_source (str, optional)
    Illuminator in array, e.g., ILLN-01. Required for single-pair mode.
    In multi-pair mode, used as a filter (simulate only pairs with this illuminator).
number_of_events (int, optional)
    Number of events to simulate.
flasher_photons (int, optional)
    Overwrite the model parameter flasher_photons.
wavelength (float or list of float, optional)
    Wavelength(s) in nanometers (unitless values are interpreted as nm).
    Must be one of the wavelengths supported by the illuminator model.
    Multiple wavelengths can be specified (space-separated on command line,
    or as a list in config file: wavelength: [355, 473]).
    If not specified, all model wavelengths will be simulated
    Each wavelength will be validated and simulated as a separate job.
telescope (str, optional)
    Telescope model name (e.g. LSTN-01, MSTN-04, ...). Required for single-pair mode.
    In multi-pair mode, used as a filter (simulate only pairs with this telescope).
site (str, required)
    Site name (North or South).
model_version (str, optional)
    Version of the simulation model.
simulate_all (flag, optional)
    Simulate all valid illuminator-telescope pairs from the visibility table.
max_workers (int, optional)
    Maximum number of parallel workers for multi-pair mode. Default: 60% of CPU cores.
    Set to 0 to use all available cores.
light_source_position (float, float, float, optional)
    Light source position (x,y,z) relative to the array center (ground coordinates) in
    m. If not set, the position from the simulation model is used.
image_summary (flag, optional)
    Write the image summary and pixel table (single-pair mode only).
light_source_pointing (float, float, float, optional)
    Light source pointing direction. If not set, the pointing from the simulation model is used.
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: simulate_illuminator
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_illuminator_configurable_position.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_illuminator_layout.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: simulate_illuminator_multi.yml
```
