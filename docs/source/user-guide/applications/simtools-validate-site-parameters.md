# simtools-validate-site-parameters

```{eval-rst}
.. automodule:: simtools.applications.validate_site_parameters
   :members:
   :exclude-members: main
```

The values are recorded, not tested. A row with a limit also states whether the value is within
it.

| Check | Values | Limit |
| --- | --- | --- |
| `geopotential` | closed-form against integrated geopotential height; geometric minus geopotential height of the profile levels; closed form against the `geopot.cc` fit of sim_telarray | 5 m for the first |
| `reference_point` | model UTM reference point against the CTAO layout document and against its latitude and longitude; element UTM positions converted from ground coordinates | 10 m and equal EPSG code for the layout document |
| `extinction` (South) | vertical extinction against Patat et al. 2011, with the Rayleigh term moved from 2635 m to 2150 m by the profile pressure | 0.01 mag |
| `nsb` | photon rate of the NSB reference spectrum, 300-600 nm, over the La Palma LONS value | 1 +- 0.229 |

```console
simtools-validate-site-parameters --site South --model_version 8.0.0
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: validate_site_parameters
   :no-heading:
```

## Example

```{eval-rst}
.. simtools-integration-example::
   :file: validate_site_parameters_south.yml
```
