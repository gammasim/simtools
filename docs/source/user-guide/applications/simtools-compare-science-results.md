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
onset are compared per gain channel; the worst case over gains is reported. An intensity is
compared only if, on both sides, its mean charge exceeds 5 times the pedestal noise of the charge
(`adc_sum_noise` of the candidate; both sides use the same telescope model), it has at least two
events and a non-zero charge dispersion, and its pulse peak is not clipped (all events with the
same peak, a saturated ADC). Other intensities are listed with the reason under `skipped_points`.
The comparison also reads the `flasher_camera_summary.ecsv` files of both directories and of
their sibling `flasher_response.single_pe` directories and reports the largest differences under
`camera_response`. These are advisory: a quantity is flagged if it differs by more than its limit
(charge and charge per photoelectron 1 %, resolution 3 %, pixel spread 5 %, trigger and saturated
fraction 0.02) and by more than three times its statistical error; a difference without an
estimable error is reported but not flagged. Charges, resolution, pixel spread and charge per
photoelectron are compared only where all events triggered. Charges, resolution and pixel spread
also require a charge above the noise cut and not clipped (for the gain-switched charge: in the
channel in use). A telescope without camera results on one side is `no_reference`.

The saturation reference of a channel is the lowest unclipped intensity that passes the noise
cut; the onset is the lowest intensity above it with a clipped peak or a charge more than 3
standard errors below `--saturation_fraction` (default 0.95) times the reference charge per
photon. Channels without a reference on either side are listed under `skipped_channels`.
The pulse timing (`rise_time_ns`, `fall_time_ns`, `mean_time_ns`, `fwhm_ns`) is compared at the
same intensities, as an advisory check which does not change the status: a difference is above
the limit if it exceeds the larger of 10 % of the baseline value and 0.5 ns. For each gain,
`timing` holds per quantity the difference (candidate minus baseline) which is largest relative to
its limit; it is `null` if a summary has no timing columns.
`science-comparison.json` keeps the per-telescope results under `comparisons`, adds `summary`
(`n_telescopes`, `n_skipped_channels`, `n_skipped_points` and the maxima
`max_mean_charge_relative_difference`, `max_charge_rms_relative_difference`, and
`max_saturation_onset_relative_difference` when available) and lists telescopes present in only
one input under `unpaired_telescopes`. The report has a table page with one row per telescope, a
table page with the timing differences per telescope and gain, and a page listing the intensities that were not compared.
Unpaired telescopes do not make the comparison `incomplete`.

Use `--comparison_type optics` for ray-tracing results. Each input is a directory with one
subdirectory per telescope, each the output path of `simtools-validate-optics` holding exactly one
`results/ray_tracing_*.ecsv` table. For each off-axis angle, the relative changes of the PSF
diameter D80, the effective area and the effective focal length are compared. The advisory
tolerances are `d80` (default 0.02), `eff_area` (0.005) and `eff_flen` (0.0005). The effective
focal length is undefined on axis and not compared there. The report plots, per telescope, the
relative changes against the off-axis angle with their tolerances.

Use `--comparison_type pedestals` for pedestal summaries. Each input is a directory with one
subdirectory per telescope holding the `pedestal_summary.ecsv` of `simtools-analyze-pedestals`.
For each gain channel, the relative changes of the camera-median pedestal mean (`pedestal_mean`,
default 0.01) and RMS (`pedestal_rms`, default 0.05) are compared. `rms_outlier_fraction`
(default 0.05) is the largest accepted fraction of pixels whose RMS changes by more than the
`pedestal_rms` tolerance. The report tables, per telescope and gain channel, the changes of the
medians and the outlier fraction.

Use `--comparison_type transmission` for the tables of `simtools-validate-transmission`, one
subdirectory per telescope. It reports the largest absolute difference of the transmission
between the two inputs and, for the candidate, between `transmission` and `reference`. The
advisory absolute tolerances are `atmosphere` (default 1e-6), `atmosphere_curved` (1e-3,
candidate against its CURVED reference) and `telescope_transmission` (1e-6). The CURVED
atmosphere differs between sim_telarray (plane-parallel) and obdeect (slant path); if the two
inputs use different models, their difference is recorded without a tolerance.

Use `--comparison_type illuminator` for illuminator camera images. Each input is a directory with
one subdirectory per telescope holding the products of
`simtools-simulate-illuminator --image_summary`. The advisory tolerances are the relative
differences of `pe_total` (default 0.01, at least 5 standard errors), `length` and `width` (0.01),
and the `centroid` difference in pixel pitches (0.1, and at most 5 standard errors). The reduced
chi2 of the per-pixel image shares is recorded without a limit.

Use `--comparison_type mirror_structure` for mirror and structure summaries. Each input is a
directory with one subdirectory per telescope holding the summary of
`simtools-validate-mirror-structure`. The advisory relative tolerances are `reflectivity`
(default 0.05) for the reflectivity means and `structure` (default 0) for all other values. The
differences to measured reflectivities are not compared.

For these types, `--telescopes` restricts the comparison. Without it, all telescope directories
of both inputs are compared, and a telescope or result missing on one side makes the comparison
`incomplete`. The status is `no_reference` if the baseline directory does not exist; a missing
candidate directory makes the comparison `incomplete`.

Use `--comparison_type image_parameters` for the tables of
[simtools-write-image-parameters](simtools-write-image-parameters), one directory per telescope
holding `image_parameters.fits.zst`. Per zenith angle, the difference of the means of size, width,
length and time gradient, relative to the mean magnitude of the reference, has a margin of 1 %:
a value is flagged unless its 90 % interval lies inside the margin. Distance, skewness and
trigger multiplicity are recorded. Holm-corrected Kolmogorov-Smirnov tests (family-wise level
0.001) list differing distributions. Images are paired by azimuth, run and event number only if the
common events are the same showers (equal energy, height of the first interaction and core
position); otherwise, or if keys repeat, the samples are independent. The margins are provisional.

Use `--comparison_type equivalence` to test candidate samples against reference samples per
site and test. Supply the reference through `--baseline_path`, the candidate through
`--candidate_path` and margins through `--tolerance TEST=MARGIN`.

For production products, point both paths at the respective site `derived` directories.
Supply only the margins for the desired observables. A comparison with only
`nsb_bias_rate` needs no gamma production. Gamma margins alone need no NSB tables.
Run numbers alone cannot establish matching seeds, so directory comparisons use
independent runs. The gamma comparison reads sibling `gamma` production manifests and reduced event files, counting
events with at least two distinct triggered telescopes. It pools each run across its energy
range and compares independent runs separately by energy range, pointing and exposure.
Use `triggered_count_ratio` for relative counts and `trigger_probability` for the absolute
difference in fractions. For `nsb_bias_rate`, each telescope and threshold with a baseline
mean of at least 100 Hz is compared using the run counts and equal per-run exposure from
`bias_curves/*/nsb_rates.ecsv`. Runs without a count at a threshold are excluded. The table has no
per-run exposure, so a row whose event total or rate error is inconsistent with equal exposures
is rejected. Proton rates do not enter this gate.

For sample files, supply YAML or JSON with the structure `{site: {test_name: [floats]}}`.
Lists are paired by index. The test uses the mean paired relative difference
`candidate / reference - 1` and a relative margin.

For independent runs, replace the list on each side with a mapping such as
`{method: unpaired_difference, values: [0.12, 0.13, 0.11]}`. Supply one value per
independent run after pooling events within each group. Both sides must specify
the same method but may have different run counts. Use `unpaired_difference`
for the candidate mean minus the reference mean (absolute probability margin)
and `unpaired_ratio` for their ratio minus one (relative count or rate margin).
A ratio requires a positive reference mean. Names like `trigger_probability/low`
inherit the `trigger_probability` margin unless given their own. The JSON includes
the method and both run counts. The 90 percent interval uses Welch-Satterthwaite
degrees of freedom and a Student t quantile. The ratio uses a delta-method
approximation, which requires a well-determined reference mean. A single run
on either side yields `UNDERPOWERED`.

The equivalence test uses a power factor of 4. Each comparison receives a verdict of
`PASS`, `FAIL`, or `UNDERPOWERED`. Every configured margin applies to every site.
Missing margins, absent samples on either or both sides, and unequal lengths for paired
samples yield `MISSING` with a diagnostic. The comparison is `complete` when it runs.
The JSON file holds `comparisons[site][test]` (value, se, margin, lower, upper, verdict)
and `summary` with `non_pass_count` in total and per site under `sites`. This count includes
missing comparisons. The total is divided into `underpowered_count` and `failed_count`
(`FAIL` or `MISSING`). The report table has one row per site and test.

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
