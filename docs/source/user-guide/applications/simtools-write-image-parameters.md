# simtools-write-image-parameters

```{eval-rst}
.. automodule:: simtools.applications.write_image_parameters
   :members:
   :exclude-members: main
```

## Overview

Reads the camera events of a `simtools-simulate-prod` production (sim_telarray or obdeect
chain) and writes the image parameters of every telescope listed in the array trigger information
(telescopes read out without triggering are skipped). Each row also holds the shower energy,
height of the first interaction and core position, which identify the simulated shower. The
images are the true Cherenkov photo-electrons of each pixel: night-sky background, electronic
noise and gains do not enter. Pixels survive the tail-cut cleaning with at least `picture_threshold` photo-electrons, or
with at least `boundary_threshold` and a neighbouring picture pixel. Images with fewer than three
surviving pixels keep nan parameters.

The tables are compared with `simtools-compare-science-results --comparison_type image_parameters`.

## Input and output

| Role | Argument | Format | Description |
| --- | --- | --- | --- |
| Input | `production_path` | Directory | Production job manifests and camera-event files (or `input_files`). |
| Input | `input_files` | Files | Camera-event files instead of a production; run and pointing come from the file headers. |
| Input | `select` | `KEY=VALUE` | Optional repeated metadata selection (with `production_path`). |
| Input | `job_grid_file` | ECSV | Optional job grid listing the planned runs (with `production_path`). |
| Output | `output_path` | Directory | `<telescope>/image_parameters.fits.zst`, one row per image. |

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: write_image_parameters
   :no-heading:
```

## Example

```{eval-rst}
.. simtools-integration-example::
   :file: write_image_parameters.yml
```
