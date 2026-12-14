# simtools-compare-science-results

```{eval-rst}
.. automodule:: simtools.applications.compare_science_results
   :members:
   :exclude-members: main
```

Compare telescope-throughput results of two releases without running a calculation. Each input
is a combined summary written by `simtools-validate-telescope-throughput`, the directory
containing it, or a directory with one such result directory per telescope. Use `--telescopes`
to restrict the comparison to selected telescopes.

`science-comparison.json` records, per telescope, the summary metadata of both results and,
for every summary metric, the values in the baseline unit, the absolute and relative change, and
whether a configured advisory tolerance (`--tolerance METRIC=VALUE`) is exceeded. A zero
baseline has no relative change. Differing summary metadata, missing metrics, or tolerances for
unknown metrics make the comparison `incomplete`; allow metadata keys to differ with repeated
`--compare_by` options.

`report.pdf` contains, per telescope, the scalar changes, the detected spectra of all channels
with wavelength tables in both results (for example shower, muon, and NSB), and the optical
efficiency components of each channel (mirror reflectivity and shadowing, camera filter and pixel
throughput, quantum efficiency, atmospheric transmission, and total efficiency) as absolute
values and relative changes. Unequal wavelength grids are diagnosed without resampling. Table
problems are reported as `table_diagnostics`; with `--require_wavelength_tables` they make the
comparison `incomplete`.

Use `--comparison_type bias_curves` for derived bias-curve ECSV tables. Each input can be a
`bias_curve.ecsv` file (with exactly one `--telescopes` selection) or a directory containing
`<telescope>/bias_curve.ecsv` files. The comparison linearly interpolates both rates on the shared
threshold range and reports the maximum relative deviation for `NSB rate (Hz)` and
`Proton rate (Hz)`. Tolerances use those exact metric names; they are advisory. Missing curves,
invalid tables, or curves without a shared threshold range make the comparison `incomplete`.

Use `--comparison_type flasher_response` for flasher response summaries. Each input is a directory
with one subdirectory per telescope holding `flasher_response_summary.ecsv`. Telescopes present in
both directories are compared; `--telescopes` restricts the comparison. For each telescope, the
mean charge, the charge dispersion (standard deviation relative to the mean), and the saturation
onset are compared per gain channel; the worst case over gains is reported. The saturation
reference of a channel is the lowest intensity whose mean charge exceeds 5 standard errors; the
onset is the lowest intensity above it where the charge per photon falls below
`--saturation_fraction` (default 0.95) of its reference value. Channels without a reference on
either side are listed under `skipped_channels`. `science-comparison.json` keeps the per-telescope
results under `comparisons`, adds `summary` (`n_telescopes`, `n_skipped_channels` and the maxima
`max_mean_charge_relative_difference`, `max_charge_rms_relative_difference`, and
`max_saturation_onset_relative_difference` when available) and lists telescopes present in only
one input under `unpaired_telescopes`. The report is a table page with one row per telescope.
Unpaired telescopes do not make the comparison `incomplete`.

Use `--comparison_type equivalence` to test candidate samples against reference samples per site
and test. Both inputs are YAML or JSON files with the structure `{site: {test_name: [floats]}}`;
`--baseline_path` holds the reference samples and `--candidate_path` the candidate samples,
paired by index within each test. Each test needs a relative margin given as
`--tolerance TEST=MARGIN`. The comparison uses the paired relative difference `candidate /
reference - 1`, its standard error and an equivalence (TOST) verdict with a power factor of 4:
`PASS`, `FAIL`, or `UNDERPOWERED`. Every configured margin applies to every site: a test with a margin that has no samples in
either file also gets verdict `MISSING`, so a requested comparison that did not run is counted in
`non_pass_count`. A test without a margin, without samples on one side, or with
different numbers of candidate and reference samples gets verdict `MISSING` and a diagnostic. The
comparison is `complete` when it runs; verdicts and diagnostics are recorded in the output. The
JSON file holds `comparisons[site][test]` (value, se, margin, lower, upper, verdict) and `summary`
with `non_pass_count` in total and per site under `sites`. The report is a table page with one row
per site and test.

```console
simtools-compare-science-results \
    --comparison_type bias_curves \
    --baseline_path /data/baseline/bias_curves \
    --candidate_path /data/candidate/bias_curves \
    --tolerance 'NSB rate (Hz)=0.05' \
    --tolerance 'Proton rate (Hz)=0.10' \
    --output_path comparison
```

```console
simtools-compare-science-results \
    --comparison_type flasher_response \
    --baseline_path /data/baseline/flasher_response \
    --candidate_path /data/candidate/flasher_response \
    --telescopes LSTN-01 \
    --saturation_fraction 0.95 \
    --output_path comparison
```

```console
simtools-compare-science-results \
    --comparison_type equivalence \
    --baseline_path /data/reference/equivalence_samples.yml \
    --candidate_path /data/candidate/equivalence_samples.yml \
    --tolerance triggered_count_ratio=0.05 \
    --tolerance trigger_probability=0.05 \
    --output_path comparison
```

```console
simtools-compare-science-results \
    --baseline_path /data/baseline/telescope_throughput \
    --candidate_path /data/candidate/telescope_throughput \
    --telescopes LSTN-01 LSTN-02 \
    --compare_by model_version \
    --tolerance cam_eff=0.05 \
    --output_path comparison
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: compare_science_results
   :no-heading:
```

## Integration example

```{eval-rst}
.. simtools-integration-example::
   :file: compare_science_results_telescope_throughput.yml
```

```{eval-rst}
.. simtools-integration-example::
   :file: compare_science_results_flasher_response.yml
```

```{eval-rst}
.. simtools-integration-example::
   :file: compare_science_results_equivalence.yml
```
