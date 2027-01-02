# Applications

`simtools` are applications that execute a well defined task.
The naming convention for simtools is `simtools-<application name>`, where `<application name>` is the name of the application in lower-case snake_case format.

## Configuration

Applications in simtools accept configuration in the following order of precedence,
from highest to lowest:

1. command-line arguments
2. configuration files (in YAML format)
3. process environment variables
4. the local `.env` file (or the file selected with `--env_file`)
5. the optional user defaults file `~/.config/simtools/config`
6. application defaults

To illustrate this, the example below sets the path pointing towards the directory for all data products.

Set the output directory using a command-line argument:

```console
<application_name> --output_path <path name>
```

Set the output directory using a configuration file in YAML format:

```yaml
config_file: <path name>
```

Load the YAML configuration file into the application with:

```console
<application_name> --config <my_config.yml>
```

Configuration parameter read from a environmental variable:

```console
EXPORT SIMTOOLS_OUTPUT_PATH="<path name>"
```

The user defaults file uses the same `SIMTOOLS_` variable names and dotenv format as `.env`.
For example, add `SIMTOOLS_OUTPUT_PATH="/path/to/output"` to `~/.config/simtools/config` to
use that directory across applications. Settings for options unavailable in an application
are ignored. Higher-priority sources override lower-priority values.
The file applies in the environment where an application runs; host user defaults are not
automatically passed to container workflow steps. Configure those steps in the workflow or
through the runtime environment instead.
Configuration parameters are generally expected in lowercase snake_case.
Configuration parameters for each application are printed to screen when executing the application
with the `--help` option.

A configuration file must use the same option names displayed by that command's `--help`;
unsupported path keys are rejected.

To inspect the available values for an option, use `--show_options <option>`; for example,
`simtools-simulate-prod --show_options primary` lists the configured primary-particle names.
This also works for options without a dedicated provider: simtools prints the option help and any
finite choices declared by argparse.

## List of applications

```{toctree}
:glob: true
:maxdepth: 1

simtools-analyze-flasher-dc <applications/simtools-analyze-flasher-dc>
simtools-analyze-flasher-response <applications/simtools-analyze-flasher-response>
simtools-analyze-pedestals <applications/simtools-analyze-pedestals>
simtools-compare-atmospheres <applications/simtools-compare-atmospheres>
simtools-compare-productions <applications/simtools-compare-productions>
simtools-compare-science-results <applications/simtools-compare-science-results>
simtools-convert-geo-coordinates-of-array-elements <applications/simtools-convert-geo-coordinates-of-array-elements>
simtools-create-setting-workflow <applications/simtools-create-setting-workflow>
simtools-prepare-setting-review <applications/simtools-prepare-setting-review>
simtools-dependency-manifest <applications/simtools-dependency-manifest>
simtools-dependency-versions <applications/simtools-dependency-versions>
simtools-derive-bias-curves <applications/simtools-derive-bias-curves>
simtools-derive-camera-window-transmittance <applications/simtools-derive-camera-window-transmittance>
simtools-derive-ctao-array-layouts <applications/simtools-derive-ctao-array-layouts>
simtools-derive-flasher-dc-relative-photons <applications/simtools-derive-flasher-dc-relative-photons>
simtools-derive-incident-angle <applications/simtools-derive-incident-angle>
simtools-derive-mirror-rnda <applications/simtools-derive-mirror-rnda>
simtools-derive-photon-electron-spectrum <applications/simtools-derive-photon-electron-spectrum>
simtools-derive-pulse-shape-parameters <applications/simtools-derive-pulse-shape-parameters>
simtools-derive-psf-parameters <applications/simtools-derive-psf-parameters>
simtools-derive-telescope-sphere-radius <applications/simtools-derive-telescope-sphere-radius>
simtools-derive-trigger-rates <applications/simtools-derive-trigger-rates>
simtools-docs-assemble-pages <applications/simtools-docs-assemble-pages>
simtools-docs-generate-toctree <applications/simtools-docs-generate-toctree>
simtools-docs-produce-production-summary <applications/simtools-docs-produce-production-summary>
simtools-docs-produce-reports <applications/simtools-docs-produce-reports>
simtools-evaluate-camera-window-optics <applications/simtools-evaluate-camera-window-optics>
simtools-export-sim-telarray-metadata-schema <applications/simtools-export-sim-telarray-metadata-schema>
simtools-generate-array-config <applications/simtools-generate-array-config>
simtools-generate-bias-curve-submissions <applications/simtools-generate-bias-curve-submissions>
simtools-generate-corsika-histograms <applications/simtools-generate-corsika-histograms>
simtools-generate-default-metadata <applications/simtools-generate-default-metadata>
simtools-generate-regular-arrays <applications/simtools-generate-regular-arrays>
simtools-generate-simtel-event-data <applications/simtools-generate-simtel-event-data>
simtools-generate-test-resources <applications/simtools-generate-test-resources>
simtools-get-array-layout <applications/simtools-get-array-layout>
simtools-get-model-parameter <applications/simtools-get-model-parameter>
simtools-inspect-file <applications/simtools-inspect-file>
simtools-maintain-simulation-model-add-production <applications/simtools-maintain-simulation-model-add-production>
simtools-maintain-simulation-model-compare-production-tables <applications/simtools-maintain-simulation-model-compare-production-tables>
simtools-maintain-simulation-model-verify-production-tables <applications/simtools-maintain-simulation-model-verify-production-tables>
simtools-maintain-simulation-model-write-array-element-positions <applications/simtools-maintain-simulation-model-write-array-element-positions>
simtools-plot-array-layout <applications/simtools-plot-array-layout>
simtools-plot-camera <applications/simtools-plot-camera>
simtools-plot-corsika-limits <applications/simtools-plot-corsika-limits>
simtools-plot-production-grid <applications/simtools-plot-production-grid>
simtools-plot-tabular-data <applications/simtools-plot-tabular-data>
simtools-plot-telescope-structure <applications/simtools-plot-telescope-structure>
simtools-plot-simtel-events <applications/simtools-plot-simtel-events>
simtools-plot-simulated-event-distributions <applications/simtools-plot-simulated-event-distributions>
simtools-plot-trigger-patches <applications/simtools-plot-trigger-patches>
simtools-production-derive-corsika-limits <applications/simtools-production-derive-corsika-limits>
simtools-production-derive-monte-carlo-statistics <applications/simtools-production-derive-monte-carlo-statistics>
simtools-production-generate-grid <applications/simtools-production-generate-grid>
simtools-production-select-files <applications/simtools-production-select-files>
simtools-report-science-tests <applications/simtools-report-science-tests>
simtools-run-application <applications/simtools-run-application>
simtools-run-science-tests <applications/simtools-run-science-tests>
simtools-simulate-flasher <applications/simtools-simulate-flasher>
simtools-simulate-illuminator <applications/simtools-simulate-illuminator>
simtools-simulate-pedestals <applications/simtools-simulate-pedestals>
simtools-simulate-prod <applications/simtools-simulate-prod>
simtools-submit-array-layouts <applications/simtools-submit-array-layouts>
simtools-submit-data-from-external <applications/simtools-submit-data-from-external>
simtools-submit-model-parameter-from-external <applications/simtools-submit-model-parameter-from-external>
simtools-validate-calibration-devices <applications/simtools-validate-calibration-devices>
simtools-validate-file-using-schema <applications/simtools-validate-file-using-schema>
simtools-validate-mirror-structure <applications/simtools-validate-mirror-structure>
simtools-validate-optics <applications/simtools-validate-optics>
simtools-validate-pulse-response <applications/simtools-validate-pulse-response>
simtools-validate-site-parameters <applications/simtools-validate-site-parameters>
simtools-validate-telescope-throughput <applications/simtools-validate-telescope-throughput>
simtools-validate-transmission <applications/simtools-validate-transmission>
simtools-validate-repository-consistency <applications/simtools-validate-repository-consistency>
simtools-write-image-parameters <applications/simtools-write-image-parameters>
simtools-write-production-metadata <applications/simtools-write-production-metadata>
simtools-write-reduced-event-lists <applications/simtools-write-reduced-event-lists>
simtools-write-trigger-histograms <applications/simtools-write-trigger-histograms>
