# simtools-production-generate-grid

```{eval-rst}
.. automodule:: simtools.applications.production_generate_grid
   :members:
   :exclude-members: main
```

## Overview

The application expands a grid of simulation configuration parameters to be used
for a simulation production.
Possible axes include particle type,
simulation model version, interaction models, and pointing directions such as azimuth, zenith,
hour angle, and declination.

The generated grid can be used as input for local production execution or workload-management
submission tools. Different levels of night-sky background (NSB) can be configured through the
production model version.

## Input/Output

The application reads and writes the following user-visible files:

| Role | Argument | Format | Purpose | Schema |
| --- | --- | --- | --- | --- |
| Input | `corsika_limits` | ECSV | Lookup table for CORSIKA simulation limits (optional). | [`corsika_limits_table.schema.yml`](https://github.com/gammasim/simtools/blob/main/src/simtools/schemas/corsika_limits_table.schema.yml). |
| Output | `output_file` | ECSV | Executable production job grid. | [`job_grid_density.schema.yml`](https://github.com/gammasim/simtools/blob/main/src/simtools/schemas/job_grid_density.schema.yml). |

## Off-axis point sources

The required `offset` axis places a point source away from the telescope pointing direction.
The pointing direction is the grid direction (azimuth/zenith or hour angle/declination), the
primary direction is the pointing direction displaced by the offset. The optional
`position_angle` axis sets the direction of the displacement and defaults to a single value of
0 deg. The position angle is measured around the pointing direction from the direction of
increasing altitude (0 deg) towards increasing azimuth (90 deg); any angle is allowed.

```bash
--axis "offset 0 deg 2 deg 3" --axis "position_angle 0 deg 270 deg 4"
```

Every combination of offset, position angle and direction is a separate grid point with its own
`grid_point_id` and seeds. Offset and position angle are written to the optional
`source_offset` and `source_position_angle` columns and are forwarded to `simulate_prod`
(`--source_offset`, `--source_position_angle`), where they set the CORSIKA primary direction
(`THETAP`/`PHIP`); the telescope pointing used by sim_telarray is unchanged. The position
angle is irrelevant at zero offset, so zero-offset points are generated once with a position
angle of 0 deg and keep the `grid_point_id` of on-axis runs.

Off-axis sources require point-source runs. A non-zero offset together with a non-zero maximum
view cone (configured or from the CORSIKA-limits lookup) raises an error; use
`view_cone: 0 deg 0 deg`.

## Defining the number of showers

`showers_per_run` defines the baseline number of CORSIKA showers in one job. It is required unless
`max_showers_per_run` is used with a total-shower target.
For every combination of primary, model version, interaction model, pointing, and energy interval,
the application first determines the showers in each generated job and then determines how many jobs
to create. The resulting value is written to the `showers_per_run` column; the unscaled configured
value is retained in `configured_showers_per_run`.

Choose one of the following allocation modes:

| Mode | Configuration | Result |
| --- | --- | --- |
| Fixed number of jobs | Set `number_of_runs`. | Creates that many jobs for every grid point and energy interval. The total is `number_of_runs * showers_per_run` after any per-run scaling. If omitted, one job is created. |
| Target number of showers | Set `total_showers` or use `double_gaussian` or `sigmoid` below. | Creates enough equal-sized jobs to meet the target at every grid point and energy interval. This cannot be used with `number_of_runs`. |

Add `max_showers_per_run` with a total-shower target to choose the smallest number of equal-sized jobs
that stays at or below the cap. The generated total is rounded up only enough to keep every job
equal. For example, a target of 2500 with a cap of 1000 creates three jobs of 834 showers (2502
showers total). This option can be set in YAML or passed as `--max_showers_per_run`.

Without `max_showers_per_run`, a total-shower target uses `showers_per_run` as the fixed job size and
rounds the target up to a whole number of jobs. For example,
`total_showers: 2500` and `showers_per_run: 1000` create three jobs of 1000 showers, for an actual
total of 3000. A warning reports each such adjustment; `max_total_showers_rounding_warnings` limits
how many of these warnings are emitted (20 by default).

The following options alter the shower allocation. Per-run scaling is applied before the number of
jobs is determined, so it affects the total when `number_of_runs` is used and the required number of
jobs when a total-shower target is used.

| Option | Choices or value | Effect |
| --- | --- | --- |
| `showers_per_run_power_law` | `INDEX REFERENCE_ENERGY` | Scales the baseline per-run value by `(E_mid / E_ref)^INDEX`, where `E_mid` is the logarithmic midpoint of the selected energy interval. The result is rounded up to an integer. Omit it, or use index `0`, to keep the per-run count independent of energy. |
| `showers_per_run_scaling` | `fixed` (default), `cosine_zenith` | `cosine_zenith` sets the per-run value to `ceil(N * cos(zenith))`; `fixed` leaves it unchanged. |
| `total_showers_scaling` | `fixed` (default), `zenith_scaled`, `double_gaussian`, `sigmoid` | `zenith_scaled` changes the `total_showers` target to `ceil(N * exp(F * (cos(zenith) - 1)))`, where `F` is `zenith_angle_scaling_factor` (3.9781 by default). `double_gaussian` and `sigmoid` use absolute targets defined below instead of `total_showers`. |

`total_showers_scaling` changes the requested total, whereas `showers_per_run_scaling` changes the
size of each job. They can be combined: the first sets a zenith-dependent target and the second sets
a zenith-dependent job size, after which the application rounds the number of jobs up as needed.

For `double_gaussian`, provide six values in `total_showers_gaussians`: amplitude, center, and
width for each Gaussian. Amplitudes are absolute shower counts; centers and positive widths are in
degrees. Amplitudes must be non-negative and not both zero. The target at local zenith angle
`z` is `ceil(A1 * exp(-0.5 * ((z - C1) / W1)^2) + A2 * exp(-0.5 * ((z - C2) / W2)^2))`.
Do not configure `total_showers` or `number_of_runs` with this mode. Configure
`showers_per_run` or `max_showers_per_run` as usual:

```yaml
total_showers_scaling: double_gaussian
total_showers_gaussians: [2890281.73785, 6.11448267087, 40.1879931154,
                         592601.933577, 35.7787468492, 6.00623936806]
max_showers_per_run: 100000
```

For `sigmoid`, provide `total_showers_sigmoid` as `[lower, amplitude, midpoint, width]`.
The target at local zenith angle `z` is
`ceil(lower + amplitude * expit((midpoint - z) / width))`, where
`expit(x) = 1 / (1 + exp(-x))`. The first two values are shower counts; midpoint and positive
width are in degrees. The asymptotes `lower` and `lower + amplitude` must be finite,
non-negative and not both zero. As with `double_gaussian`, omit `total_showers` and
`number_of_runs`, and configure `showers_per_run` or `max_showers_per_run`:

```yaml
total_showers_scaling: sigmoid
total_showers_sigmoid: [876615.792699, 1980127.36439, 47.9023544852, 6.01514025262]
max_showers_per_run: 100000
```

These functions are evaluated at every grid point, including outside the range of any data used
to fit them. Check the fit and resulting grid over the entire configured zenith range.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: production_generate_grid
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: production_generate_grid_ha_dec.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: production_generate_grid_ha_dec_density.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: production_generate_grid_horizontal.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: production_generate_grid_horizontal_density.yml
```

```{eval-rst}
.. simtools-integration-example::
    :file: production_generate_grid_horizontal_explicit.yml
```
