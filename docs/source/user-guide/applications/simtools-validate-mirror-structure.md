# simtools-validate-mirror-structure

```{eval-rst}
.. automodule:: simtools.applications.validate_mirror_structure
   :members:
   :exclude-members: main
```

The application writes `mirror_structure_summary_<telescope>.yml` and
`mirror_reflectivity_<telescope>.ecsv` (reflectivity against wavelength). All values are model
inputs:

- mean reflectivity over 300-550 nm at the smallest tabulated incidence angle, for the primary
  and, for dual-mirror telescopes, the secondary mirror;
- for MSTs, the difference (percentage points) to the measured means 88.6 % (MLT) and 91.4 %
  (KPS1) of two facet types; the type mounted at each site is not confirmed;
- number of facets (primary segments) and geometric mirror area;
- camera-body width and the ratio of its cross section to the mirror area;
- whether the model has an explicit `telescope_structure`, and its number of elements. Without
  it, the shadowed fraction is one minus the on-axis value of `telescope_transmission`.

No acceptance limits apply to these values. Releases are compared with
`simtools-compare-science-results --comparison_type mirror_structure`.

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: validate_mirror_structure
   :no-heading:
```

## Examples

```{eval-rst}
.. simtools-integration-example::
    :file: validate_mirror_structure_mstn.yml
```
