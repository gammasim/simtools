# simtools-validate-transmission

```{eval-rst}
.. automodule:: simtools.applications.validate_transmission
   :members:
   :exclude-members: main
```

The application writes two tables for one telescope.

`atmospheric_transmission.ecsv` gives the transmission of the site's
`atmospheric_transmission` table to the telescope platform
(`array_element_position_utm` altitude) and through the path inside the telescope (focal length
for single-mirror, zero for dual-mirror telescopes). The grid is 250 to 900 nm in steps of
10 nm, emission altitudes from 3 to 20 km a.s.l. and zenith angles from 0 to 67.5 deg, for a
flat and a CURVED atmosphere. The in-telescope part is not multiplied by the airmass.

`telescope_transmission.ecsv` gives the model parameter `telescope_transmission` against
off-axis angle from 0 to 5 deg.

The column `transmission` is the value of the software selected with `--transmission_backend`,
the column `reference` the independent expectation:

- `sim_telarray`: the sim_telarray interpolation (linear in the logarithm of the altitude,
  airmass `1/cos(zenith)`, also for CURVED input) and transmission formula, evaluated by
  simtools. sim_telarray is not run; both columns are equal.
- `obdeect`: photons of a written photon stream pass the atmosphere stage of the obdeect
  chain, and the telescope transmission is the ratio of the ray-tracing weights with the
  model's and with a unit `telescope_transmission`. The reference of the CURVED atmosphere is
  the slant path through a spherical atmosphere (Earth radius 6371315 m).

Compare results with `simtools-compare-science-results --comparison_type transmission`.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: validate_transmission
   :no-heading:
```

## Example

```{eval-rst}
.. simtools-integration-example::
   :file: validate_transmission_obdeect.yml
```
