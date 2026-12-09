# CHANGELOG

All notable changes to the simtools project will be documented in this file.
Changes for upcoming releases can be found in the [docs/changes](docs/changes) directory.

This changelog is generated using [Towncrier](https://towncrier.readthedocs.io/), see the developer documentation for more information.

<!-- towncrier release notes start -->

## [v0.40.0](https://github.com/gammasim/simtools/releases/tag/v0.40.0) - 2026-12-09

### API Changes

- `--simulation_software` takes a list of chain stages (e.g. `corsika sim_telarray` or `corsika obdeect_atmosphere obdeect_optics sim_telarray:bypass_optics=camera_only`) instead of a single choice. Programs, stages and stage options are declared in `resources/simulation_software.yml` (read with `simtools.runtime.software_catalog`). Ray-tracing backends are selected with `--ray_tracing_backend`. The shower-route modules and options (`--shower_route_mode`, `--shower_route_threads`) are removed; `bypass_optics` takes `none`, `camera_entrance` or `camera_only`. Production definition schema 1.1.0 lists the chain stages. ([#2800](https://github.com/gammasim/simtools/pull/2800))
- `SimulatorLightEmission` no longer inherits from `SimtelRunner` (use `simulate()` or `prepare_run()`); random seeds are passed as a `RunSeeds` object. ([#2842](https://github.com/gammasim/simtools/pull/2842))
- HTCondor jobs and results use versioned JSON instead of pickle; existing pickle jobs are not supported. ([#2826](https://github.com/gammasim/simtools/pull/2826))
- Bias-curve functions moved from `simtools.visualization.plot_tables` to `simtools.simtel.bias_curve_generator`. ([#2779](https://github.com/gammasim/simtools/pull/2779))
- Dependency catalog schema 0.9.0 declares component images instead of source URLs; the `--update-source-revisions` option of `simtools-dependency-versions` is removed. ([#2788](https://github.com/gammasim/simtools/pull/2788))
- Git model-repository access: `Pygit2ObjectStore` renamed to `GitCommandObjectStore` and `GitModelSourceDependencyError` to `GitNotInstalledError`. ([#2795](https://github.com/gammasim/simtools/pull/2795))

### Bugfixes

- Security hardening: CORSIKA output paths, control characters in sim_telarray configuration records, include paths, symlink traversal in model assets, and EventIO object sizes. ([#2822](https://github.com/gammasim/simtools/pull/2822), [#2823](https://github.com/gammasim/simtools/pull/2823), [#2824](https://github.com/gammasim/simtools/pull/2824), [#2825](https://github.com/gammasim/simtools/pull/2825))
- Fix flasher simulations: geometry for dual-mirror telescopes (e.g. SST), light axis direction, and emission altitude (flasher positions giving an invalid altitude are rejected). ([#2802](https://github.com/gammasim/simtools/pull/2802), [#2842](https://github.com/gammasim/simtools/pull/2842))
- Use the correct trigger window for bias-curve rate calculation. ([#2811](https://github.com/gammasim/simtools/pull/2811))
- Write the array trigger `min_separation` in cm in the sim_telarray array trigger file. ([#2848](https://github.com/gammasim/simtools/pull/2848))
- Fix container architecture selection and verify that CORSIKA and sim_telarray executables match the target architecture. ([#2808](https://github.com/gammasim/simtools/pull/2808))
- Fix cyclic imports in simulation stages, git ownership check in `validate_release`, and the `focus_offset` parameter description. ([#2799](https://github.com/gammasim/simtools/pull/2799), [#2793](https://github.com/gammasim/simtools/pull/2793), [#2816](https://github.com/gammasim/simtools/pull/2816))

### New Features

- Change default simulation-models version to v0.20.0.
- **Obdeect simulation chain**: camera-model backends (`simtools.camera.backends`) with obdeect camera export, the `obdeect_camera` chain stage (response, trigger and readout, EventIO output), `min_photons` and `min_photoelectrons` parameters, and validation of simulation chains (no double-applied efficiencies, one array model per run, camera-only support check). ([#2842](https://github.com/gammasim/simtools/pull/2842), [#2800](https://github.com/gammasim/simtools/pull/2800), [#2852](https://github.com/gammasim/simtools/pull/2852))
- **Flasher and flat-fielding studies**: SST flasher support, parallel intensity scans (`--max_workers`, `--max_photoelectrons`), response analysis, and camera signal and timing plots. ([#2805](https://github.com/gammasim/simtools/pull/2805), [#2777](https://github.com/gammasim/simtools/pull/2777), [#2801](https://github.com/gammasim/simtools/pull/2801))
- **Night-sky background**: scaling is calculated in simtools and recorded in the sim_telarray metadata; `--disable_nsb_autoscaling` disables the zenith-dependent correction; `simtools-generate-array-config` accepts `--zenith_angle`. ([#2821](https://github.com/gammasim/simtools/pull/2821))
- **Production and metadata**: CTAO metadata and event counts in production job manifests and reduced-event HDF5 files; SHA-256 checksums and wider metadata coverage across data products. ([#2804](https://github.com/gammasim/simtools/pull/2804), [#2832](https://github.com/gammasim/simtools/pull/2832))
- **Science tests**: bias-curve comparisons, `--run_label` for isolated local runs, parallel resource generation (`--n_workers`), and model-repository selection in integration tests. ([#2797](https://github.com/gammasim/simtools/pull/2797), [#2785](https://github.com/gammasim/simtools/pull/2785), [#2775](https://github.com/gammasim/simtools/pull/2775), [#2806](https://github.com/gammasim/simtools/pull/2806))
- **Configuration**: application defaults in `~/.config/simtools/config`; runtime environments can pin the simulation-models repository; `--overwrite_model_parameters` accepts single-entry JSON files. ([#2814](https://github.com/gammasim/simtools/pull/2814), [#2790](https://github.com/gammasim/simtools/pull/2790), [#2791](https://github.com/gammasim/simtools/pull/2791))
- Add `simtools-prepare-setting-review` to summarize setting-workflow values and plots and generate the production `info.yml` snippet. ([#2853](https://github.com/gammasim/simtools/pull/2853))
- Release and CI: CHANGELOG and simtools-prod package list in release text, custom component images for `build-simtools-prod`, simulation software matrices for CI integration tests, EPOS and URQMD tables in the simtools-dev container. ([#2787](https://github.com/gammasim/simtools/pull/2787), [#2788](https://github.com/gammasim/simtools/pull/2788), [#2839](https://github.com/gammasim/simtools/pull/2839), [#2847](https://github.com/gammasim/simtools/pull/2847))

### Maintenance

- Limit CTAO datamodel compatibility checks to the metadata used by simtools and monitor newer datamodel releases separately. ([#2778](https://github.com/gammasim/simtools/pull/2778))
- Replace `pygit2` with the `git` executable for reading model repositories. ([#2795](https://github.com/gammasim/simtools/pull/2795))
- Container builds for CORSIKA 7 and sim_telarray moved to the `simulation-containers` GitLab repository (linux/amd64 only for now). ([#2788](https://github.com/gammasim/simtools/pull/2788))
- Rename the resource-generation application to `simtools-generate-test-resources`. ([#2789](https://github.com/gammasim/simtools/pull/2789))
- Write sim_telarray hdata files only with `--write_hdata`. ([#2809](https://github.com/gammasim/simtools/pull/2809))
- Integration testing: fail early on missing paths, run model-independent tests once, SST illuminator test, simplified path settings, updated test configurations (model version 8.0.0). ([#2783](https://github.com/gammasim/simtools/pull/2783), [#2830](https://github.com/gammasim/simtools/pull/2830), [#2831](https://github.com/gammasim/simtools/pull/2831), [#2784](https://github.com/gammasim/simtools/pull/2784), [#2845](https://github.com/gammasim/simtools/pull/2845), [#2828](https://github.com/gammasim/simtools/pull/2828))
- CI and dependencies: runners on ubuntu 26.04, obdeect pinned to v0.7.2, simplified Zstandard and pytest plugin dependencies. ([#2807](https://github.com/gammasim/simtools/pull/2807), [#2798](https://github.com/gammasim/simtools/pull/2798), [#2818](https://github.com/gammasim/simtools/pull/2818))

### Simulation model

- Change default simulation-models version to v0.19.0. ([#2774](https://github.com/gammasim/simtools/pull/2774))


## [v0.39.0](https://github.com/gammasim/simtools/releases/tag/v0.39.0) - 2026-11-05

### New features

- Add `simtools-run-science-tests` for release campaigns, with shared catalogues, site-specific tests, production gates, grid review, dry-run and host/container preflight, dependency-aware execution, and archived summaries. Configurations are schema-validated; numerical acceptance checks report deviations and PDF-linked distribution statistics, warn about missing metrics, and reject duplicates. Trigger products are validated before reuse or comparison; compact reports use less memory and statistics-only mode retains scalar results without plots. Camera-efficiency tests compare shower, muon, and night-sky-background results per telescope across simtools versions. Atmosphere tests compare profiles and transmissions per site with plots and JSON summaries; acceptance checks common wavelengths, while interpreting differences requires review. Missing reference ECSV files produce candidate plots and a warning. Published summaries omit execution logs and work-directory details. ([#2606](https://github.com/gammasim/simtools/pull/2606), [#2625](https://github.com/gammasim/simtools/pull/2625), [#2628](https://github.com/gammasim/simtools/pull/2628), [#2630](https://github.com/gammasim/simtools/pull/2630), [#2634](https://github.com/gammasim/simtools/pull/2634), [#2645](https://github.com/gammasim/simtools/pull/2645), [#2661](https://github.com/gammasim/simtools/pull/2661))

- Add obdeect as a ray-tracing backend for the optics applications (`--ray_tracing_backend obdeect`). The ray-tracing applications now use backends behind one interface (`simtools.ray_tracing.backends`); obdeect runs in process and builds its optical models from the telescope model parameters. Trace CORSIKA air-shower photon bunches through the obdeect optics before sim_telarray: `simulate_prod --ray_tracing_backend obdeect --shower_route_mode stream|disk` runs one shower route per telescope type, with sim_telarray optics bypassed. ([#2665](https://github.com/gammasim/simtools/pull/2665), [#2760](https://github.com/gammasim/simtools/pull/2760))

- Enable execution backend support in `simtools-derive-psf-parameters` by forwarding `--backend` and `--backend_config` to the execution layer. ([#2623](https://github.com/gammasim/simtools/pull/2623))

- Speed up `simtools-derive-psf-parameters` by executing Monte Carlo repetitions concurrently through the execution backend. Local execution defaults to half the available CPUs and supports an explicit worker limit. PSF comparison plots now display differences in percent. ([#2636](https://github.com/gammasim/simtools/pull/2636))

- Add `simtools-derive-telescope-sphere-radius` tool to calculate CORSIKA telescope sphere radius. ([#2624](https://github.com/gammasim/simtools/pull/2624))

- Add trigger-patch overlays to `plot_camera`, selectable by patch IDs or pixel ID. Overlapping patches are shown with stripes. ([#2638](https://github.com/gammasim/simtools/pull/2638))

- Add an offline report of trigger-patch coverage and camera distances, flagging unusually wide or disconnected groups. ([#2643](https://github.com/gammasim/simtools/pull/2643))

- Add possibility to use monitoring pedestals for quick trace analysis (e.g., with `--pedestal_source monitoring` for `simtools-plot-simtel-events`). ([#2647](https://github.com/gammasim/simtools/pull/2647))

- Improve `simtools-production-generate-grid` to allow for a smooth total number of events distribution as a function of zenith angle. Update `simtools-plot-production-grid` to plot the number of events requested as a function of zenith angle. ([#2650](https://github.com/gammasim/simtools/pull/2650))

- Add a `simtools-compare-atmospheres` application to compare atmospheric profile and transmission model parameters for one or more sites, given as parameter versions or ECSV files in any mix. It plots profiles and direct transmission with differences relative to the first atmosphere and writes a JSON summary. Move `simtools.atmosphere` to `simtools.atmosphere.atmosphere`, and support repeated multi-value options (e.g., `atmosphere: [[North, 1.0.0, 1.0.0], [South, 1.0.0, 1.0.0]]`) in configuration files. ([#2658](https://github.com/gammasim/simtools/pull/2658))

- Add comparison level "per run" for production computing statistics using `simtools-compare-productions`. ([#2618](https://github.com/gammasim/simtools/pull/2618))

- Declare supported simulation-model release ranges in the dependency catalog and check selected models against the actual target runtime before production submission. Report selected versions, paths, allowed ranges, and actionable compatibility errors without modifying existing images. ([#2627](https://github.com/gammasim/simtools/pull/2627))

- Add a clear separation of `stdout` and `stderr` for `CORSIKA` and `sim_telarray` log output. ([#2633](https://github.com/gammasim/simtools/pull/2633))

- Write CTAO Data Product metadata to sim_telarray run configurations while preserving the existing simtools metadata. `simtools-simulate-prod` accepts an optional `--production_id` value for production metadata. ([#2671](https://github.com/gammasim/simtools/pull/2671))

- Record host, CPU, and container identity in process resource records and report the execution environments behind computing comparisons. Coverage mismatches between baseline and candidate productions now name the uncovered configurations and skipped resource records. ([#2672](https://github.com/gammasim/simtools/pull/2672))

- Allow initialization of a new production version from an existing version, and accept multiple typed values when submitting model parameters or preparing setting workflows. Retrying a prepared setting workflow reuses its activity output directory. ([#2674](https://github.com/gammasim/simtools/pull/2674))

- Add tools to analyze high- and low-gain pulse response and saturation from model pulse tables and simulated flasher waveforms, with ECSV summaries and PDF plots. Support exporting intensity-dependent FADC response templates to sim_telarray. ([#2678](https://github.com/gammasim/simtools/pull/2678))

- Add `simtools.model_repository.storage` with directory, Git and in-memory storage for simulation-model repositories. ([#2699](https://github.com/gammasim/simtools/pull/2699))

- Allow plotting of telescope structure with input from an ECSV file. ([#2700](https://github.com/gammasim/simtools/pull/2700))

- Add functionality to read and use `illuminator_telescope_visibility` from ECSV tables. ([#2763](https://github.com/gammasim/simtools/pull/2763))

- Disable safe-ownership validation when opening Git model repositories with pygit2. ([#2620](https://github.com/gammasim/simtools/pull/2620))

- Add registries for simulation configuration writers and event-file readers, separating shared run settings from native simulation formats. ([#2626](https://github.com/gammasim/simtools/pull/2626))

- Write model parameter reports as one page per array element with one section per parameter. Array element reports of non-design telescopes list only telescope-specific parameters and link to the design model for inherited parameters. ([#2660](https://github.com/gammasim/simtools/pull/2660))

- Add `simtools-docs-assemble-pages` to assemble a multi-version documentation site from released builds listed in a version switcher file (identical files stored once, size budget check), and `simtools-docs-generate-toctree` to write toctree index files for the generated simulation model reports. Add the `--figure_png_palette` option to save PNG figures with an optimized 256-color palette. ([#2662](https://github.com/gammasim/simtools/pull/2662))

- Model-parameter reports now generate version-selected plots for table data, telescope structure, camera and mirror layouts, NSB altitude correction, and supported Gauss-Exponential flasher pulses. Identical figures are reused across report pages, and plot configurations are added for `dsum_shaping` and `optics_properties`. ([#2681](https://github.com/gammasim/simtools/pull/2681))

- Document the ray-tracing backend interface as Protocols with a contract test, and add a developer-guide page on adding a ray-tracing backend. ([#2695](https://github.com/gammasim/simtools/pull/2695))

### Simulation model

- Add the model parameter `telescope_structure` (geometry of masts and dish frame, traced explicitly by the ray tracing). ([#2665](https://github.com/gammasim/simtools/pull/2665))

### API and compatibility changes

- Rename the camera plotting application to `simtools-plot-camera` for a name that reflects its main purpose. Rename the validator to `simtools-validate-telescope-throughput` to reflect its calculation of overall telescope throughput, including optics and shadowing. The previous command remains available as a compatibility alias. ([#2642](https://github.com/gammasim/simtools/pull/2642), [#2652](https://github.com/gammasim/simtools/pull/2652))

- Merge `simtools-docs-produce-array-element-report`, `simtools-docs-produce-calibration-reports`, `simtools-docs-produce-model-parameter-reports` and `simtools-docs-produce-simulation-configuration-report` into `simtools-docs-produce-reports`; the report type is selected with `--report`. Merge `simtools-plot-tabular-data-for-model-parameter` into `simtools-plot-tabular-data`; the model-parameter mode is selected with `--parameter`. Merge `simtools-validate-cumulative-psf` into `simtools-validate-optics`; the cumulative PSF validation is selected with `--type cumulative_psf`. ([#2731](https://github.com/gammasim/simtools/pull/2731))

- Rename the seed arguments to `instrument_seed`, `random_instrument_instances` and `simulation_seed` (the `sim_telarray_*` names remain as aliases); they now also apply to the ray-tracing applications, whose sim_telarray runs are reproducible with fixed seeds. ([#2665](https://github.com/gammasim/simtools/pull/2665))

- Add `simtools.context.RunContext` (model reader, output paths, simulation software, activity, arguments) and `simtools.io.output_paths.OutputPaths`. The model classes accept an explicit `context=` keyword; without it they use the context of the running application, as before. Layout, camera, ray-tracing, model-data-writer and model-reading plot functions accept an explicit `context=` keyword; without it they use the context of the running application, as before. Remove global state: `simtools.settings`, the `IOHandler` singleton and `require_model_reader` are gone; library code receives a `RunContext`, and applications declare `needs=(...)` instead of start-up flags. Place the remaining top-level modules in the import layers: `context` and `dependencies` move to `simtools.runtime`, `simulator` to `simtools.runners`, `telescope_trigger_rates` to `simtools.simtel` and `dependency_versions` to `simtools.model_repository`. `RunContext.from_environment()` no longer creates a model reader; use `simtools.model_repository.reader.resolve_model_reader` instead. ([#2716](https://github.com/gammasim/simtools/pull/2716), [#2720](https://github.com/gammasim/simtools/pull/2720), [#2727](https://github.com/gammasim/simtools/pull/2727), [#2751](https://github.com/gammasim/simtools/pull/2751))

- Application settings from defaults, environment variables, configuration files and the command line are merged directly; flags and lists can now be set through `SIMTOOLS_*` environment variables. Product metadata records the source of each setting (metadata metaschema 2.1.0). `Configurator(config=...)` is removed. ([#2717](https://github.com/gammasim/simtools/pull/2717))

- Event-data histograms (`EventDataHistograms.histograms[name]["histogram"]`) are now `simtools.histogram.histogram.Histogram` objects with `values` and per-axis `edges`; the definition key `bin_edges` is replaced by `edges`. Trigger histograms, CORSIKA limits, trigger rates and histogram plots are unchanged. Event-data histograms (`EventDataHistograms.histograms`) are `Histogram` objects with axis names and units. Trigger-histogram files store the axis names and units and use `format_version` 2; files with format version 1 are no longer read and must be regenerated. ([#2710](https://github.com/gammasim/simtools/pull/2710), [#2718](https://github.com/gammasim/simtools/pull/2718))

- Simulations are built from stages (CORSIKA, sim_telarray) connected by data products (`simtools.runners.stages`, `ChainRunner`), so that simulation programs can be replaced or split. `CorsikaRunner`, `CorsikaSimtelRunner` and `SimulatorArray.prepare_run` are removed. ([#2719](https://github.com/gammasim/simtools/pull/2719))

- Commands are run with `simtools.job_execution.execution.run_command`; `job_execution.job_manager` is removed and `JobExecutionError` moved to `simtools.job_execution.execution`. `parameter_scan_generator` and `bias_curve_submissions` merged into `production_configuration.parameter_scans`. ([#2721](https://github.com/gammasim/simtools/pull/2721))

- Consolidate production configuration: `grid`, `jobs_io`, `production_metadata`, `parameter_scans` and one `comparison` module replace eleven modules; rename `simtools-maintain-simulation-model-compare-productions` to `simtools-maintain-simulation-model-compare-production-tables`. Generated job grids are unchanged. ([#2726](https://github.com/gammasim/simtools/pull/2726))

- Rename the file-product lookup helpers in `simtools.io.file_type` to the public names `product_filename`, `product_value` and `product_suffixes` (previously `_get_product_filename`, `_get_product_value` and `_get_product_suffixes`). ([#2682](https://github.com/gammasim/simtools/pull/2682))

- Remove the `simtools.testing.validate_output` module; import `validate_application_output` from `simtools.testing.output_validation.runner`. ([#2683](https://github.com/gammasim/simtools/pull/2683))

- Move `simtools.testing.log_inspector` to `simtools.job_execution.log_inspector`. ([#2684](https://github.com/gammasim/simtools/pull/2684))

- Move `simtools.model.model_repository` (model-repository maintenance: new production versions, parameter changes, production-table verification) to `simtools.model_repository.maintenance`. ([#2685](https://github.com/gammasim/simtools/pull/2685))

- Make helpers that other modules use public (leading underscore removed; `model_repository.compatibility._validate` is now `validate_release`), and merge `simtools.atmosphere.atmosphere_characterization_helpers` into `simtools.atmosphere.atmosphere_characterization`. ([#2687](https://github.com/gammasim/simtools/pull/2687))

- Remove unused functions and classes: `available_model_writers`, `build_production_subdirectories`, `get_core_scatter_max_for_zenith_angle`, `get_energy_range_for_zenith_angle`, `get_viewcone_max_for_zenith_angle`, `GeneratedRowSummary`, `ShowerRoundingSummary`, `SimulationJobContext`, `interpolate_grid_limits`, `log_streamed_row_summary`, `process_files`, `read_job_grid_row`, `register_backend`, `register_light_source_writer`, `register_model_writer`, `register_reader`, `register_shower_writer`, `retry_command`, `rebin_2d_histogram` and `trigger_fraction`. ([#2688](https://github.com/gammasim/simtools/pull/2688))

- Remove unused functions, methods and attributes: `CorsikaConfig.corsika_exec`, `find_signal_peaks`, `schema_loader.clear_cache`, `set_effective_area`, `write_tested_parameters_to_file`, `RayTracing.get_mean`, `RayTracing.get_std_dev`, `MultiIlluminatorSimulator.get_summary`, `get_failed_pairs`, `get_failed_results`, `parse_segmentation_file`, `assert_expected_sim_telarray_output`, `save_seeds`, `get_available_wavelengths`, `MeanRadiusOuterEdgeObject`, `MeanRadiusOuterEdgeHandler`, `plot_grid_coverage`, `create_parameter_progression_plots`, `create_summary_psf_comparison_plot`, `get_colors`, `get_markers` and `get_lines`. ([#2689](https://github.com/gammasim/simtools/pull/2689))

- Remove unused functions, methods and classes: `DEFAULT_SIMULATION_MODELS`, `is_utf8_file`, `get_test_data_file`, `InvalidCoordinateDataTypeError`, `ArrayLayout.add_telescope`, `ArrayLayout.get_number_of_telescopes`, `TelescopePosition.get_altitude`, `get_lightguide_efficiency_angle_file_name`, `get_lightguide_efficiency_wavelength_file_name`, `get_illuminators`, `is_valid_pair`, `get_telescopes_for_illuminator`, `get_illuminators_for_telescope`, `n_illuminators`, `get_parameter_file_flag`, `overwrite_model_file`, `is_file_2d`, `read_two_dim_wavelength_angle`, `read_incidence_angle_distribution`, `calc_average_curve`, `export_table_to_model_directory`, `query_model_parameters`, `export_parameter_data`, `user_confirm`, `get_list_of_files_from_command_line`, `telescope_parameters`, `sanitize_name` and `format_quantity`. ([#2690](https://github.com/gammasim/simtools/pull/2690))

- Save figures with `visualize.save_figure` and multi-page PDF reports with the new context manager `visualize.pdf_report`; `visualize.save_figures_to_single_document` is removed. ([#2691](https://github.com/gammasim/simtools/pull/2691))

- Move the schema-based model-parameter catalog functions (model_parameters, site_parameters, scopes and simulation-software lookups) from `simtools.utils.names` to `simtools.data_model.parameter_catalog`. ([#2693](https://github.com/gammasim/simtools/pull/2693))

- Replace `simtools.sim_events.formats.registry` by `simtools.sim_events.formats.readers`, which also defines the `EventReader` Protocol. ([#2698](https://github.com/gammasim/simtools/pull/2698))

- Shrink `utils/general.py` (conversion helpers now in `utils.value_conversion`) and the plotting modules; plot functions receive data instead of reading models (`plot_pixels.plot`, `plot_trigger_histograms`; several helpers removed without alias). ([#2725](https://github.com/gammasim/simtools/pull/2725))

- CORSIKA input cards are generated from a `format` entry in the model-parameter schemas by one generic writer (cards are unchanged). ([#2728](https://github.com/gammasim/simtools/pull/2728))

- The validation, metadata and run-output checks of simulations now each have a single implementation; results agree with the previous code on all current model parameters (some error messages changed). ([#2730](https://github.com/gammasim/simtools/pull/2730))

- Remove all exceptions from the import-layer rules: modules moved to the layer they belong to (`SimulationParameters`, `RunnerServices`, `SimtelRunner`, `simtel_io_metadata`, `log_inspector`, `setting_workflow`, output validators split by engine), model classes no longer call their writers, and plots receive prepared event data. ([#2748](https://github.com/gammasim/simtools/pull/2748))

- Add the `--shower_route_threads` option of `simulate_prod` (threads per shower route) and the `simtools.simtel.shower_route`, `simtools.simtel.shower_transmission` and `simtools.simtel.photon_bunch_file` modules. Array layouts: `ArrayModel` accepts a list of layout or telescope names. ([#2760](https://github.com/gammasim/simtools/pull/2760))

### Bug fixes

- Calculate NSB rate uncertainty from valid, exposure-weighted run statistics. Preserve fractional trigger thresholds when configuring simulations and correctly name parameter exports for discriminator thresholds. Bias-curve intersections are now determined using log-linear fits instead of interpolation. Production comparisons that merge event histograms with different binning now distribute counts by bin overlap. Before, whole bins were assigned by their centre, which could move counts into the wrong bin. ([#2573](https://github.com/gammasim/simtools/pull/2573), [#2622](https://github.com/gammasim/simtools/pull/2622), [#2704](https://github.com/gammasim/simtools/pull/2704))

- Mirror layout plots now render single-position mirror data with valid axis limits, avoiding Matplotlib warnings. Fix pixel rotation for camera plots. ([#2641](https://github.com/gammasim/simtools/pull/2641), [#2746](https://github.com/gammasim/simtools/pull/2746))

- Reduce memory use of `simtools-derive-psf-parameters` and `simtools-derive-mirror-rnda`: PSF images are no longer kept where only the results table is used. Fix parallel RNDA optimisation (`simtools-derive-mirror-rnda --max_workers`): each mirror has its own model directory, so workers no longer overwrite the sim_telarray configuration (with their trial RNDA values) and model files of other workers. ([#2664](https://github.com/gammasim/simtools/pull/2664), [#2666](https://github.com/gammasim/simtools/pull/2666))

- The `store_photoelectrons` model parameter schema (version 0.2.0) accepts its default -1 (no photo-electron storage); the allowed range was [0, 10000]. Model parameter validation checks length units and array trigger names in structured parameters (both checks were registered under wrong names and never ran), and keeps one-item lists of structured parameters as lists. Fix case-insensitive handling of flasher pulse shapes and default trigger types in simulation model workflows. Validate string-valued model parameter choices case-insensitively by default, with an option for case-sensitive comparisons. ([#2705](https://github.com/gammasim/simtools/pull/2705), [#2708](https://github.com/gammasim/simtools/pull/2708), [#2749](https://github.com/gammasim/simtools/pull/2749), [#2755](https://github.com/gammasim/simtools/pull/2755))

- Allow simulation model documentation generation when not all telescopes have calibration devices defined in every production model. Allow simulation model documentation generation to skip telescope designs that do not apply to the selected site. Fix documentation report generation for parameter tables containing non-numeric columns. ([#2756](https://github.com/gammasim/simtools/pull/2756), [#2757](https://github.com/gammasim/simtools/pull/2757), [#2759](https://github.com/gammasim/simtools/pull/2759))

- Fix reading of simtools-tests-related path variables in integration test configurations and allow direct execution of test configurations with applications. ([#2619](https://github.com/gammasim/simtools/pull/2619))

- Fix running of `simtools-validate-camera-efficiency` with integration test configuration files. ([#2653](https://github.com/gammasim/simtools/pull/2653))

- Fix a large number of issues and inconsistencies in reading and exposing command-line parameters of simtools applications. ([#2659](https://github.com/gammasim/simtools/pull/2659))

- Pass sim_telarray's own names for parameter changes to sim_telarray (`parameter_changes.sim_telarray_options`): the simulation-models names were passed unchanged, so for example `secondary_mirror_baffle` reached sim_telarray instead of its `secondary_baffle`. Parameters that sim_telarray does not read are no longer passed. ([#2665](https://github.com/gammasim/simtools/pull/2665))

- Simulate the requested number of illuminator events with the sim_telarray backend (`xyzls -N`); one event was simulated regardless of `--number_of_events`. Place the flasher of `simtools-simulate-flasher` (`ff-1m`) at its distance from the camera, which sits at the focal length plus the focus offset; the flasher was 2.55 cm (MST) to 6.55 cm (LST) too close, giving 0.3-0.5% too much light. ([#2667](https://github.com/gammasim/simtools/pull/2667))

- Fix the missing copying of data tables by `simtools-maintain-simulation-model-add-production` in case simulation model parameters have co-located ecsv files. ([#2675](https://github.com/gammasim/simtools/pull/2675))

- Fix the shower route process, which failed at start-up, and let a failing route stop the job and print its log instead of leaving CORSIKA waiting. `simulate_prod --array_layout_name` accepts several layout names. ([#2760](https://github.com/gammasim/simtools/pull/2760))

- Use the CORSIKA observation level for the sim_telarray calibration altitude. ([#2762](https://github.com/gammasim/simtools/pull/2762))

- Fix CORSIKA7 and sim_telarray builds failing checksum verification when using cached source snapshots. ([#2651](https://github.com/gammasim/simtools/pull/2651))

- Fix simtools documentation deployment: ensure Latest release pages update correctly. ([#2617](https://github.com/gammasim/simtools/pull/2617))

### Documentation

- Change sorting of documentation versions starting now from the newest. Improve simulation model documentation generation with authored landing pages and production overviews sorted by version, with links to individual production reports. Improve documentation on simulation model path description. ([#2614](https://github.com/gammasim/simtools/pull/2614), [#2677](https://github.com/gammasim/simtools/pull/2677), [#2734](https://github.com/gammasim/simtools/pull/2734))

- Improve documentation on usage of full flasher simulation brightness. Document the shower route: physics approach, telescope height convention, failure behaviour, and the API of the route modules. ([#2648](https://github.com/gammasim/simtools/pull/2648), [#2760](https://github.com/gammasim/simtools/pull/2760))

- Update the developer-guide page *Architecture Rules* for the ray-tracing, event-reader and model-storage Protocols and the unit-test table builders. The developer guide explains how to add a simple line or histogram plot with `plot_tables.plot` and a plot configuration. Version 1.0 prepares the stable interface: `docs/source/user-guide/public_api.md` lists what is stable (applications, schemas, file formats, extension points) and what is internal. ([#2702](https://github.com/gammasim/simtools/pull/2702), [#2714](https://github.com/gammasim/simtools/pull/2714), [#2731](https://github.com/gammasim/simtools/pull/2731))

### Maintenance

- Update skills and agents instructions to reflect recent changes in simtools and avoid duplicated instructions. Update AGENTS.md to take into account the most recent changes in simtools. ([#2615](https://github.com/gammasim/simtools/pull/2615), [#2680](https://github.com/gammasim/simtools/pull/2680))

- Use a shared dependency installer to bootstrap a verified pip version before installing Python dependencies in CI workflows and development and production container builds. Improve consistency in pip installation for CI workflows. Reduce GitHub Actions cache storage by avoiding pip and pull request scoped caches. ([#2668](https://github.com/gammasim/simtools/pull/2668), [#2764](https://github.com/gammasim/simtools/pull/2764), [#2761](https://github.com/gammasim/simtools/pull/2761))

- Include application modules in unit-test coverage and run pylint checks on application code. Add schema-driven builders for reduced-event and trigger-histogram tables used by unit tests. Add test helpers that build small simulation-model repositories (in memory or on disk) from the packaged parameter schemas, with per-parameter overrides. Add test helpers that write schema-valid model-parameter files (ECSV tables and a minimal camera configuration) for unit tests. Add tests for reading application settings from defaults, environment variables, configuration files and the command line, including their precedence. Include declared base and current production documents in patch-version report test fixtures. ([#2669](https://github.com/gammasim/simtools/pull/2669), [#2692](https://github.com/gammasim/simtools/pull/2692), [#2711](https://github.com/gammasim/simtools/pull/2711), [#2712](https://github.com/gammasim/simtools/pull/2712), [#2715](https://github.com/gammasim/simtools/pull/2715), [#2753](https://github.com/gammasim/simtools/pull/2753))

- Add the developer-guide page *Architecture Rules* (package layers, extension points, public API, unit-test mocking boundaries). Stop enforcing SonarQube rule `python:S1192` (duplicated string literals). Add CI checks for package layering (import-linter), unused code (vulture), private imports between modules (Ruff PLC2701) and a ratchet on patches of simtools internals in unit tests. Fix the CI guards after the architecture changes and count internal test patches made through string-constant or f-string targets, `patch.dict` and `patch.multiple`. ([#2686](https://github.com/gammasim/simtools/pull/2686), [#2696](https://github.com/gammasim/simtools/pull/2696), [#2701](https://github.com/gammasim/simtools/pull/2701))

- Reduce CI turnaround time by parallelizing independent checks, caching dependencies, distributing integration cases across workers, and omitting automatically generated command-line checks. Add a CI job that compares application outputs (job grids, CORSIKA limits, statistics, trigger histograms) between the merge base and a pull request; label intended changes `expected-output-change`. ([#2707](https://github.com/gammasim/simtools/pull/2707), [#2724](https://github.com/gammasim/simtools/pull/2724))

- Move optics package `obdeect` from an optional to a general dependency to simplify e.g., testing (it is a tiny package with few dependencies). Cleanup of testing dependencies, remove duplicated entries. Replace hardly used boost-histogram dependency with simpler numpy histogram function. Remove ctao-datamodel as a runtime dependency: CTAO FITS metadata is written by simtools and checked against the ctao-datamodel package in a CI compatibility test. Install only required extras in CI workflows. ([#2732](https://github.com/gammasim/simtools/pull/2732), [#2743](https://github.com/gammasim/simtools/pull/2743), [#2744](https://github.com/gammasim/simtools/pull/2744), [#2767](https://github.com/gammasim/simtools/pull/2767))

- Implement single-photoelectron spectrum normalization and afterpulse folding in the existing simtools spectrum module, removing the runtime dependency on the `sim_telarray` `norm_spe` executable. ([#2561](https://github.com/gammasim/simtools/pull/2561))

- Improve naming of columns in output generated by `simtools-validate-camera-efficiency`. ([#2611](https://github.com/gammasim/simtools/pull/2611))

- Avoid plotting warning in `simtools-validate-optics`. ([#2616](https://github.com/gammasim/simtools/pull/2616))

- Centralize simulation file formats, product suffixes, generated defaults, and shared filenames in a packaged registry. Reuse it across runner outputs, production selection, metadata recognition, reduced-event discovery, and shared workflow reports while keeping placement, native naming, and cleanup with their existing owners. Record intermediate and temporary roles descriptively without changing cleanup behavior. ([#2637](https://github.com/gammasim/simtools/pull/2637))

- Remove pull-request triggers from the production and development image builds. Keep path-filtered main-branch, manual, release, and RC-tag builds. Weekly scheduled runs build without publishing images. ([#2644](https://github.com/gammasim/simtools/pull/2644))

- Fail fast when site and telescope configurations are not compatible (e.g., a `LSTN` on the `South` site). ([#2649](https://github.com/gammasim/simtools/pull/2649))

- Simplify the science-test runner: drop the telescope-throughput manifest, move application- and test-specific settings into workflow placeholders and configuration_overrides, and split loading, acceptance, and production checks into separate modules. ([#2657](https://github.com/gammasim/simtools/pull/2657))

- Move sim_telarray-specific file inspection from `simtools.io.file_inspector` to `simtools.simtel.file_inspector`. ([#2694](https://github.com/gammasim/simtools/pull/2694))

- Move sim_telarray and CORSIKA input-metadata reading from `MetadataCollector` to `simtools.simtel.metadata_reader` and `simtools.sim_events.metadata_reader`. ([#2697](https://github.com/gammasim/simtools/pull/2697))

- Simulation models are read by one implementation for model-repository checkouts, Git commits and in-memory test data. The filesystem source now reads a whole model version on first use, like the Git source. ([#2703](https://github.com/gammasim/simtools/pull/2703))

- Production comparison statistics are computed in `simtools.sim_events.production_comparison_statistics`, separate from plotting; results and output files are unchanged. ([#2706](https://github.com/gammasim/simtools/pull/2706))

- Update `simulation_software` keys for simulation model parameter relevant for ray tracing. ([#2709](https://github.com/gammasim/simtools/pull/2709))

- Trigger-histogram files are written and read through `simtools.histogram.hdf5`, which returns `Histogram` objects; the file layout is unchanged. ([#2713](https://github.com/gammasim/simtools/pull/2713))

- Large modules (documentation reports, PSF optimisation, ray tracing, array layouts, simulation model maintenance, sim_telarray configuration writer) were shrunk and split; their outputs are unchanged. ([#2729](https://github.com/gammasim/simtools/pull/2729))

- Deploy documentation and the test resource dashboard as a GitHub Pages artifact instead of pushing to the gh-pages branch; store benchmark history as release assets. The version switcher lists only `latest`, so versioned documentation URLs are no longer published. ([#2747](https://github.com/gammasim/simtools/pull/2747))

- Write out column-oriented parameters as tables in observatory reports. ([#2752](https://github.com/gammasim/simtools/pull/2752))

- Read trigger thresholds from simulation metadata instead of file name. ([#2758](https://github.com/gammasim/simtools/pull/2758))

## [v0.38.3](https://github.com/gammasim/simtools/releases/tag/v0.38.3) - 2026-10-06

### Bugfixes

- Prefer the dependency catalogue bundled with simtools over a host working-directory catalogue, keeping container defaults consistent with the installed software. Explicit catalogue overrides remain supported. ([#2610](https://github.com/gammasim/simtools/pull/2610))
- Fix inconsistency in setting output paths between integration test output and validation steps. ([#2612](https://github.com/gammasim/simtools/pull/2612))


## [v0.38.2](https://github.com/gammasim/simtools/releases/tag/v0.38.2) - 2026-10-06

### Bugfixes

- Support both filesystem and Git simulation-model readers in integration tests, including Git revisions for production-summary and model-parameter-table validation.
  Use `output_path` for generated array-element position files, reserving `simulation_models_path` for input model repositories. ([#2607](https://github.com/gammasim/simtools/pull/2607))
- Resolve integration-test validation schemas through the shared schema loader using
  package-relative names, allowing validation with installed simtools packages from
  any working directory. ([#2608](https://github.com/gammasim/simtools/pull/2608))

### New Features

- Add simtools-create-setting-workflow for simpler setting of model parameters. ([#2598](https://github.com/gammasim/simtools/pull/2598))
- Allow to use apptainers in simtools applications (docker and podman are already implemented). ([#2604](https://github.com/gammasim/simtools/pull/2604))

### Maintenance

- Reduce external CI build dependencies by caching pinned CORSIKA7 and sim_telarray inputs in private GHCR snapshots. ([#2596](https://github.com/gammasim/simtools/pull/2596))
- Simplify pytest configuration by mirroring simulation-model and simtools-test
  environment variables with matching command-line options. Remove the redundant
  direct test-resource path setting. ([#2605](https://github.com/gammasim/simtools/pull/2605))


## [v0.38.1](https://github.com/gammasim/simtools/releases/tag/v0.38.1) - 2026-10-02

### Bugfixes

- Fix absolute path references for simulation model path in two integration tests. ([#2595](https://github.com/gammasim/simtools/pull/2595))

### Maintenance

- Improve robustness of CORSIKA7 build against CTAO GitLab failures. ([#2590](https://github.com/gammasim/simtools/pull/2590))
- Remove remaining database terminology from documentation and unit-test fixtures after the model-source migration. ([#2591](https://github.com/gammasim/simtools/pull/2591))


## [v0.38.0](https://github.com/gammasim/simtools/releases/tag/v0.38.0) - 2026-10-01

### Bugfixes

- Do not initialize simulation model reader when generating test resources. ([#2525](https://github.com/gammasim/simtools/pull/2525))
- Ensure that child processes of `simtools-run-application` use the given env file. ([#2530](https://github.com/gammasim/simtools/pull/2530))
- Bugfix in UTM to ground coordinates transformation for non-telescope array elements: ignore missing telescope axis height for altitude calculation. ([#2533](https://github.com/gammasim/simtools/pull/2533))
- HTCondor container workers now use safe Python path handling and do not inject the submitting
  checkout into ``PYTHONPATH``. ([#2544](https://github.com/gammasim/simtools/pull/2544))
- Fix illuminator simulation error handling. ([#2555](https://github.com/gammasim/simtools/pull/2555))
- Honor the registered array-element list when generating array configurations. ([#2563](https://github.com/gammasim/simtools/pull/2563))
- Return a failing exit status when model-production directories differ. ([#2564](https://github.com/gammasim/simtools/pull/2564))
- Stream standalone reduced-event exports and fail when the input pattern matches no files. ([#2565](https://github.com/gammasim/simtools/pull/2565))
- Report duplicate threshold/run inputs instead of silently dropping one product. ([#2566](https://github.com/gammasim/simtools/pull/2566))
- Reject event histogram inputs with mixed exposure metadata or binning. ([#2567](https://github.com/gammasim/simtools/pull/2567))
- Require measured PSF data before running cumulative-PSF ray tracing. ([#2568](https://github.com/gammasim/simtools/pull/2568))
- Fail illuminator simulation when the requested selection schedules no pairs. ([#2570](https://github.com/gammasim/simtools/pull/2570))
- Support CORSIKA output validation without an expected shower count. ([#2571](https://github.com/gammasim/simtools/pull/2571))
- Convert FADC readout samples to nanoseconds when deriving pulse-shape parameters. ([#2572](https://github.com/gammasim/simtools/pull/2572))
- Validate zenith angles before applying the camera-efficiency secant airmass model. ([#2574](https://github.com/gammasim/simtools/pull/2574))
- Reject unknown primary particles during automatic trigger-rate spectrum selection. ([#2575](https://github.com/gammasim/simtools/pull/2575))
- Verify interaction-table SHA-256 digests when supplied by the manifest. ([#2576](https://github.com/gammasim/simtools/pull/2576))
- Allow camera-efficiency reference comparisons to tolerate architecture-dependent floating-point differences. ([#2580](https://github.com/gammasim/simtools/pull/2580))
- Fixes minor issues leading to failures of the simulation models documentation generation in the CI in [simulation-models](https://gitlab.cta-observatory.org/cta-science/simulations/simulation-model/simulation-models). ([#2582](https://github.com/gammasim/simtools/pull/2582))

### Documentation

- Improve integration test skill. ([#2521](https://github.com/gammasim/simtools/pull/2521))

### New Features

- Add signal-level production comparison to simtools-compare-productions. ([#2469](https://github.com/gammasim/simtools/pull/2469))
- Improve simulation production metadata and accessing of production files in file-based systems.
  Production runs now retain per-process resource records for CORSIKA, multipipe, and sim_telarray. ([#2496](https://github.com/gammasim/simtools/pull/2496))
- Adds process-level accounting to simulation production execution. ([#2512](https://github.com/gammasim/simtools/pull/2512))
- Improve metadata collection and validation to include `sim_telarray` and CORSIKA output. ([#2513](https://github.com/gammasim/simtools/pull/2513))
- Replace the `sim_telarray` `testeff` tool by a simtools implementation. ([#2516](https://github.com/gammasim/simtools/pull/2516))
- Add functionality to `simtools-compare-productions` to compare and plot required computing resources. ([#2535](https://github.com/gammasim/simtools/pull/2535))
- Update and cleanup derive_incident_angle to export incident angle model parameters. ([#2543](https://github.com/gammasim/simtools/pull/2543))
- Warn on DIRAC filename-length overflow in generated runner outputs. ([#2547](https://github.com/gammasim/simtools/pull/2547))
- Add a service application `simtools-validate-repository-consistency` to be used e.g., in the setting repository to validate complete configuration and metadata files. ([#2559](https://github.com/gammasim/simtools/pull/2559))
- Add ECSV support for model-parameter setting-workflow outputs and validation. ([#2562](https://github.com/gammasim/simtools/pull/2562))
- Add CORSIKA7 QGSJet-II / URQMD executables for flat and curved atmosphere (selected by `corsika_he_interaction=qgs2`). ([#2583](https://github.com/gammasim/simtools/pull/2583))

### Maintenance

- Exporting trigger threshold as parameter and updating plotting. ([#2457](https://github.com/gammasim/simtools/pull/2457))
- Simplification in simulation models structure for `CORSIKA` and `sim_telarray` parameters. ([#2493](https://github.com/gammasim/simtools/pull/2493))
- Remove overwrite.yaml files and move overwrite dictionaries into job grid file metadata. ([#2494](https://github.com/gammasim/simtools/pull/2494))
- Reduce number of trigger to build-CI for `CORSIKA` and `sim_telarray`. ([#2504](https://github.com/gammasim/simtools/pull/2504))
- Isolate MongoDB routines and support reading simulation models from a fixed Git revision (note! MongodDB now removed). ([#2506](https://github.com/gammasim/simtools/pull/2506))
- Correct model-table serialization contracts, database asset identity handling, historical camera
  plotting, and generated model-parameter links. ([#2508](https://github.com/gammasim/simtools/pull/2508))
- Change azimuth of the simulation-prod integration test to a value that is neither North nor South. ([#2510](https://github.com/gammasim/simtools/pull/2510))
- Improve efficiency of CI testing changelogs. ([#2524](https://github.com/gammasim/simtools/pull/2524))
- Adding integration tests for simtools-derive-bias-curves and removing duplication from documentation. ([#2526](https://github.com/gammasim/simtools/pull/2526))
- Improve efficiency of several simtools applications by avoiding unjustified simulation model initialization. ([#2528](https://github.com/gammasim/simtools/pull/2528))
- Remove code and schema related to deprecated `pedestal_events` model parameter. ([#2531](https://github.com/gammasim/simtools/pull/2531))
- Rename `simtools-db-get-parameter-from-db` to `simtools-get-model-parameter` and
  `simtools-db-get-array-layouts-from-db` to `simtools-get-array-layout`. ([#2532](https://github.com/gammasim/simtools/pull/2532))
- Remove conversion application from `sim_telarray` configuration to simtools. ([#2534](https://github.com/gammasim/simtools/pull/2534))
- Speed up coordinate conversion workflows by loading only the required site parameters and caching dependency metadata.
  Restrict `SIMTOOLS_TESTS_PATH` handling to integration-test configuration. ([#2536](https://github.com/gammasim/simtools/pull/2536))
- Improve application startup by minimizing matplotlib imports. ([#2537](https://github.com/gammasim/simtools/pull/2537))
- Improve efficiency of schema validation CI (x10 speedup). ([#2540](https://github.com/gammasim/simtools/pull/2540))
- Address warnings issued during container builds. ([#2545](https://github.com/gammasim/simtools/pull/2545))
- Remove MongoDB-related code. Simulation models are now retrieved from filesystem or Git sources. ([#2548](https://github.com/gammasim/simtools/pull/2548))
- Improve file naming for trigger histogram writing; resolve model version issue with lists vs string handling. ([#2550](https://github.com/gammasim/simtools/pull/2550))
- Add GitHub mirror fallback for integration test dependencies. ([#2556](https://github.com/gammasim/simtools/pull/2556))
- Remove build-kit cache entries from container building workflows. ([#2577](https://github.com/gammasim/simtools/pull/2577))
- Address linter issues for python 3.14.7. ([#2581](https://github.com/gammasim/simtools/pull/2581))
- Add a preparation step to the integration tests workflows to provide required simulation model parameter files. ([#2584](https://github.com/gammasim/simtools/pull/2584))
- Improve dependency catalogue with better readability and complete list of systems.
  Allow test CI to select simulation-models and simtools-tests branches, defaulting to main independently of release dependency refs.
  Use readable Git refs in the dependency catalog and record observed commits in build provenance.
  Validate Git refs and artifact identifiers, honor optional interaction-table revisions, and bound production image tag lengths. ([#2586](https://github.com/gammasim/simtools/pull/2586))
- Skip no-commit-to-main check when running the software update workflow. ([#2587](https://github.com/gammasim/simtools/pull/2587))
- Minimize tests and documentation on dependency versions. ([#2588](https://github.com/gammasim/simtools/pull/2588))

### Simulation model

- Update default simulation models tag to `v0.18.0`.
- Add new model parameter `illuminator_tower_height`. ([#2514](https://github.com/gammasim/simtools/pull/2514))


## [v0.37.0](https://github.com/gammasim/simtools/releases/tag/v0.37.0) - 2026-09-01

### API Changes

- Introduce consistent naming scheme for software and model version and tags. ([#2466](https://github.com/gammasim/simtools/pull/2466))
- Separate the view cone metadata entry into two separate entries for the minimum and maximum view cone angles. This entry is used by the DIRAC file catalog. This change improves clarity and allows for more precise specification of the view cone range when searching for output files. ([#2486](https://github.com/gammasim/simtools/pull/2486))

### Bugfixes

- Fix local-filesystem compatibility for calibration and simtel-array reports by normalizing missing-table errors and propagating telescope context to plotting lookups. ([#2467](https://github.com/gammasim/simtools/pull/2467))
- Fix float precision for zenith/azimuth angles in CORSIKA config: angles are now stored with two decimal places instead of as integers, while output file names continue to use rounded integer values. ([#2487](https://github.com/gammasim/simtools/pull/2487))
- Fix sign error in `_rotate_azimuth_by_180deg` that caused zero camera hits for azimuths other than 0 deg and 180 deg. CORSIKA uses a left-handed coordinate system, so the geographic azimuth must be negated before applying the +180° travel-direction reversal. The corrected formula `(-az + 180 + D) % 360` is self-inverse, so the `invert_operation` parameter has been removed. ([#2488](https://github.com/gammasim/simtools/pull/2488))

### Documentation

- Update and improve release documentation. ([#2460](https://github.com/gammasim/simtools/pull/2460))
- Improve documentation for `production_derive_corsika_limits`. ([#2468](https://github.com/gammasim/simtools/pull/2468))
- Improve CLI and documentation for model-repository publication. ([#2465](https://github.com/gammasim/simtools/pull/2465))


### New Features

- Add machine-readable comparison statistics and configurable plot formats to `simtools-compare-productions`.
  Compare selected array layouts independently and write each result to its own output directory. ([#2449](https://github.com/gammasim/simtools/pull/2449))
- Add functionality to plot PSF images in degrees instead of cm, using the effective focal length.
  This is controlled by the new `plot_images_in_degrees` argument in the optics validation application.
  The plots include as well the name of the telescope in the annotation box. ([#2461](https://github.com/gammasim/simtools/pull/2461))
- Support directory-based trigger-histogram production, glob-based input list selection for
  `write_reduced_event_lists`, and consistent source-checkout imports for HTCondor workers. ([#2464](https://github.com/gammasim/simtools/pull/2464))
- Improve application `simtools-resources-test-generate` to prepare test resources from template. ([#2477](https://github.com/gammasim/simtools/pull/2477))
- Require simtools-tests version v0.37.0. ([#2478](https://github.com/gammasim/simtools/pull/2478))
- Improve error messaging for integration tests when comparisons with reference files fail. ([#2485](https://github.com/gammasim/simtools/pull/2485))
- Add a `--figure_dpi <dpi>` command line parameter to change resolution of generated PNG figures (default is 300). ([#2490](https://github.com/gammasim/simtools/pull/2490))

### Maintenance

- Ensure consistent version tagging for simtools-prod and simtools-dev images. ([#2459](https://github.com/gammasim/simtools/pull/2459))
- View cone values printed in the job metadata are now rounded to two decimal places. This change ensures that the view cone values are consistently formatted and avoids potential issues with floating-point precision in the metadata. ([#2462](https://github.com/gammasim/simtools/pull/2462))
- Move simtools `meta_parameter` handling into simulation-software schemas. ([#2472](https://github.com/gammasim/simtools/pull/2472))
- Add vim and diff to developer container. ([#2474](https://github.com/gammasim/simtools/pull/2474))
- Resolve simtools-tests directory when using integration tests config files in applications. ([#2475](https://github.com/gammasim/simtools/pull/2475))
- Fix hardwired version numbers in unit tests. Improve test output for failing tests. ([#2478](https://github.com/gammasim/simtools/pull/2478))
- Improve robustness of `CORSIKA` and `sim_telarray` builds by minimizing repository cloning. ([#2480](https://github.com/gammasim/simtools/pull/2480))
- Apptainer bind de-duplication now compares container destinations, preserving remapped binds safely. ([#2484](https://github.com/gammasim/simtools/pull/2484))

### Simulation model

- Update default simulation models tag to `v0.17.1`. ([#2483](https://github.com/gammasim/simtools/pull/2483))


## [v0.36.0](https://github.com/gammasim/simtools/releases/tag/v0.36.0) - 2026-08-20

### Simulation model

- Switch to simulation models version v0.17.0

### Bugfixes

- Fix recursively merging of simulation models with `maintain_simulation_model_add_production.py`. ([#2450](https://github.com/gammasim/simtools/pull/2450))
- Correct treatment of `ct` vs `count` for simulation models. ([#2451](https://github.com/gammasim/simtools/pull/2451))
- Fix import of psutil for production images. ([#2455](https://github.com/gammasim/simtools/pull/2455))

### Documentation

- Improve application documentation of `simtools-production-generate-grid`. ([#2399](https://github.com/gammasim/simtools/pull/2399))

### New Features

- Introduce a backend-neutral job execution API with local multiprocessing and optional HTCondor support. ([#2406](https://github.com/gammasim/simtools/pull/2406))
- Add possibility to plot a single layout in `simtools-plot-array-layout` using `--array_layout_name_from_parameter_file`. ([#2434](https://github.com/gammasim/simtools/pull/2434))
- Add integration and unit test benchmarking with dedicated GH page. ([#2435](https://github.com/gammasim/simtools/pull/2435))
- Add flexible array layout definition for `array_layouts` model parameter. ([#2436](https://github.com/gammasim/simtools/pull/2436))
- Add statistical reports with provenance metadata to `simtools-compare-productions`. ([#2449](https://github.com/gammasim/simtools/pull/2449))
- Keep consistent UUIDs when writing reduced event lists between temporary files and log files. ([#2452](https://github.com/gammasim/simtools/pull/2452))

### Maintenance

- Calculating effective focal length as an average over all simulated stars at different offsets
  and then exporting it as a model parameter. Added errors to image centroids and focal length. ([#2425](https://github.com/gammasim/simtools/pull/2425))
- Round pointing angles to two decimal places in the metadata file written for the DIRAC interface. ([#2427](https://github.com/gammasim/simtools/pull/2427))
- Refactor integration test output validation modules. ([#2433](https://github.com/gammasim/simtools/pull/2433))
- Extend support for handling list-type parameters in the `submit_model_parameter_from_external` application. This allows for more complex parameter structures to be passed and processed correctly. ([#2437](https://github.com/gammasim/simtools/pull/2437))
- Remove unit tests' dependency on repository-local test resources by relocating required fixtures to `tests/unit_tests/resources`; support versioned external integration-test resources via environment configuration and CI artifacts;
  remove obsolete resource-sync tooling and update affected tests and documentation. ([#2440](https://github.com/gammasim/simtools/pull/2440))
- Add the meta_parameter input argument to submit_model_parameter_from_external.py to allow setting the meta parameter flag when submitting a model parameter from an external source. ([#2442](https://github.com/gammasim/simtools/pull/2442))
- Fix instrument name stripping of OBS- prefix when writing the model parameter JSON. ([#2444](https://github.com/gammasim/simtools/pull/2444))
- Remove Apptainer build steps from container building due to instabilities in the build process. ([#2446](https://github.com/gammasim/simtools/pull/2446))
- Add flags to pytest to print out reasons for skipped and xfailed tests. ([#2448](https://github.com/gammasim/simtools/pull/2448))
- Don't deploy to PyPI for release candidates. ([#2453](https://github.com/gammasim/simtools/pull/2453))
- Centralize dependency and runtime version management in `dependency_versions.yml`, including simulation-model and simtools-tests versions.
  Add environment export support for CI while preserving .env overrides ([#2454](https://github.com/gammasim/simtools/pull/2454))


## [v0.35.0](https://github.com/gammasim/simtools/releases/tag/v0.35.0) - 2026-08-07

### API Changes

- Set writing of reduced event lists to true by default.
  Change command line parameter from `--save_reduced_event_lists` to `--reduced_event_lists`. Change `--event_data_file` command line parameter to `--event_data_files`. ([#2398](https://github.com/gammasim/simtools/pull/2398))
- Add `--show_options` to list available values for selected command-line options (including those depending on the workspace environment or simulation models). ([#2384](https://github.com/gammasim/simtools/pull/2384))
- Rename ambiguous simtools application CLI and YAML configuration keys, reuse
  shared argument definitions, and align affected integration-test configurations. ([#2403](https://github.com/gammasim/simtools/pull/2403))
- Remove 'telescope' command line parameter and replace it by `array_layout_name` for
  the following applications:

  - generate_bias_curve_submissions.py
  - production_generate_grid.py
  - simulate_pedestals.py
  - simulate_prod.py

  This resolves the ambiguous usage of single-telescope layout names.

  ([#2420](https://github.com/gammasim/simtools/pull/2420))

### Bugfixes

- Fix `production_generate_grid_horizontal_explicit` grid generation so fixed-energy simulations produce non-empty production tables. ([#2357](https://github.com/gammasim/simtools/pull/2357))
- Fixed simtools-prod container provenance generation to preserve the canonical dependency manifest while ensuring dependency-manifest.json.sha256 is present for verification in branch/release builds. ([#2382](https://github.com/gammasim/simtools/pull/2382))
- Fix Python package and add resources and schema files.
  Fix simtools version settings for non-release builds. ([#2413](https://github.com/gammasim/simtools/pull/2413))
- Fix writing of HA/Dec to metadata. ([#2415](https://github.com/gammasim/simtools/pull/2415))

### Documentation

- Improve developer documentation for simtools releases. ([#2353](https://github.com/gammasim/simtools/pull/2353))
- Generalize application documentation and introduce input/output descriptions. ([#2359](https://github.com/gammasim/simtools/pull/2359))
- Improve documentation for metadata and calibration. ([#2390](https://github.com/gammasim/simtools/pull/2390))

### New Features

- Added a sim_telarray logfile crawler and functionality to calculate and plot bias curves. ([#2202](https://github.com/gammasim/simtools/pull/2202))
- Add metric 'total number of expected triggered events' to `simtools-production-derive-monte-carlo-statistics`. Add viewcone restriction as additional CL. ([#2346](https://github.com/gammasim/simtools/pull/2346))
- Expand integration testing of generated ECSV tables with schema, content, and metadata validation. ([#2356](https://github.com/gammasim/simtools/pull/2356))
- Add a filesystem simulation model source for all model-source applications. ([#2367](https://github.com/gammasim/simtools/pull/2367))
- Run `simulate_prod` with `CORSIKA` / `sim_telarray` and keep `CORSIKA` output. ([#2370](https://github.com/gammasim/simtools/pull/2370))
- Centralize dependency versions in `pyproject.toml` and record dependency provenance in built images. ([#2376](https://github.com/gammasim/simtools/pull/2376))
- Write a per-job metadata YAML after simulation completes (e.g., for the DIRAC file catalog). ([#2377](https://github.com/gammasim/simtools/pull/2377))
- Add rich metadata and simulation model to reduced event list output.
  Improve `simtools-inspect-file` application and allow printout of table and data content. ([#2396](https://github.com/gammasim/simtools/pull/2396))
- Retrieve and store transition energy between high- and low-energy interaction model directly from CORSIKA7 code and store it in `build_opts.yml`.
  Takes into account differences between interaction models. ([#2399](https://github.com/gammasim/simtools/pull/2399))
- Improve integration tests for HDF5 output.
  Improve documentation of write-reduced-event-lists. ([#2402](https://github.com/gammasim/simtools/pull/2402))
- Add application configuration to simtools metadata. ([#2404](https://github.com/gammasim/simtools/pull/2404))
- Add checks that simtools fails fast when the required software is not available (mostly for `simulate*` applications). ([#2408](https://github.com/gammasim/simtools/pull/2408))
- Build CORSIKA7 and sim_telarray natively on ARM (no QEMU). ([#2414](https://github.com/gammasim/simtools/pull/2414))
- Allow selecting a CPU variant when manually triggering production image builds. ([#2417](https://github.com/gammasim/simtools/pull/2417))

### Maintenance

- Finalize isolation of plotting (matplotlib) routines into the visualization module. ([#2344](https://github.com/gammasim/simtools/pull/2344))
- Use the non-root `simtools` user in runtime containers while retaining root in the development
  container for bind-mounted editable installs. Update the base image to AlmaLinux 9.8 and Python to
  version 3.14. ([#2351](https://github.com/gammasim/simtools/pull/2351))
- Replace bash runtime determination of simulation jobs with Python's time module. ([#2354](https://github.com/gammasim/simtools/pull/2354))
- Change the minimum supported Python version to 3.14. ([#2361](https://github.com/gammasim/simtools/pull/2361))
- Improve efficiency for reading model schema files (avoid multiple reading of the same files). ([#2362](https://github.com/gammasim/simtools/pull/2362))
- Correct camera coordinate documentation and plotting tests while preventing camera plots from mutating pixel coordinates. ([#2369](https://github.com/gammasim/simtools/pull/2369))
- Major refactoring of command-line interface (simplification, generalization). No changes expected on user-faced API. ([#2371](https://github.com/gammasim/simtools/pull/2371))
- Improve SonarQube response and indicate soft fails for network errors. ([#2372](https://github.com/gammasim/simtools/pull/2372))
- Add build validation for CORSIKA7 build scripts. Improve robustness of docker build scripts. ([#2373](https://github.com/gammasim/simtools/pull/2373))
- Improve version and hadronic interaction model handling for CORSIKA.
  The `build_opts.yml` file (typically in `/workdir/simulation_software/corsika7/build_opts.yml`) is the main source now.
  Introduce command line parameter to change transition energy from low-to-high energy interaction model.
  Add a new option to print available models:
  ```
  simtools-simulate-prod --list_available_corsika_models
  HE model  LE model  geometry  executable
  epos      urqmd     curved    corsika_epos_urqmd_curved
  epos      urqmd     flat      corsika_epos_urqmd_flat
  qgs3      urqmd     curved    corsika_qgs3_urqmd_curved
  qgs3      urqmd     flat      corsika_qgs3_urqmd_flat
  ```
  ([#2374](https://github.com/gammasim/simtools/pull/2374))
- Disable Git LFS checkout in CI to avoid consuming the GitHub LFS bandwidth quota. ([#2378](https://github.com/gammasim/simtools/pull/2378))
- Use reduced event-data HDF5 files instead of log files when calculating the NSB trigger rate. ([#2386](https://github.com/gammasim/simtools/pull/2386))
- Cleanup of path-related command line parameters and improved and consistent usage of paths. ([#2387](https://github.com/gammasim/simtools/pull/2387))
- Remove obsolete `simtools-merge-tables` application and associated `merge_tables`, `_merge`, `write_table_in_hdf5`, and `copy_metadata_to_hdf5` functions from `simtools.io.table_handler`. ([#2388](https://github.com/gammasim/simtools/pull/2388))
- Remove the obsolete model-source inspection application and its corresponding tests and documentation. ([#2389](https://github.com/gammasim/simtools/pull/2389))
- Large refactoring of unit tests with improve assert statements. ([#2410](https://github.com/gammasim/simtools/pull/2410))
- Move dependency into `dependency_versions.yml` from `pyproject.toml`. ([#2412](https://github.com/gammasim/simtools/pull/2412))
- Upload SonarQube report when triggering unit tests manually. ([#2418](https://github.com/gammasim/simtools/pull/2418))
- Address several SonarQube issues reported on the main branch. ([#2419](https://github.com/gammasim/simtools/pull/2419))


## [v0.34.0](https://github.com/gammasim/simtools/releases/tag/v0.34.0) - 2026-07-15

### API Changes

- Changed `simtools-simulate-prod` grid-registration output handling.

  The command-line option was renamed from `--pack_for_grid_register` to
  `--grid_output_path`.

  When `--grid_output_path` is configured, simulation products are now written as
  plain files into that directory instead of creating a registration tarball.
  This includes copied sim_telarray logs, CORSIKA logs, histogram (`.hdata`)
  files, existing model archives, moved event output files, and a gzipped
  `simtools.log.gz`. ([#2320](https://github.com/gammasim/simtools/pull/2320))

### Bugfixes

- Allow integration tests to run from working directories containing a pytest configuration
  (see simpipe issue [#34](https://gitlab.cta-observatory.org/cta-computing/dpps/simpipe/simpipe/-/work_items/34)). ([#2312](https://github.com/gammasim/simtools/pull/2312))
- Fixes `simtools-simulate-prod` job-grid precedence by rejecting ambiguous mixes of `--job_grid_file/--job_grid_row` with explicit production parameters.
  - Job-grid row resolution now happens inside `simulate_prod` before settings are loaded; the generic post-load override path was removed.
  - Added parser/source tracking so CLI/YAML conflicts fail clearly while argparse defaults remain valid.
  - Updated tests, docs, and the integration config to cover direct single-row job-grid execution.

  ([#2328](https://github.com/gammasim/simtools/pull/2328))
- Resolve reading of ecsv-style tables for `simtools-validate-cumulative-psf`. ([#2342](https://github.com/gammasim/simtools/pull/2342))
- Fixed schema validation so dimensionless integer columns in generated job grids stay integer-typed instead of being written to ECSV as floats. ([#2343](https://github.com/gammasim/simtools/pull/2343))

### Documentation

- Improve documentation on Apptainer ORAS image tags (suffix `-apptainer`). ([#2317](https://github.com/gammasim/simtools/pull/2317))
- Add dedicated documentation pages on unit, integration and science tests plus a description on how to generate test resources. ([#2338](https://github.com/gammasim/simtools/pull/2338))

### New Features

- Add application to generate and validate integration test resources: `simtools-resources-test-generate`.
  Used for [simtools-tests](https://github.com/gammasim/simtools-tests) test generation. ([#2279](https://github.com/gammasim/simtools/pull/2279))
- Allow to run integration and unit tests with resources from a configurable path (`--test_resources_path`).
  Example:

  ```console
   pytest -n auto --no-cov --model_version=7.0.0 \\
       --test_resources_path=../simtools-tests/simtools-tests/v0.33.0/integration_tests \\
       tests/integration_tests
   ``` ([#2283](https://github.com/gammasim/simtools/pull/2283))
- Add generic runtime environment file option to `simtools-run-application` and `simtools-resources-test-generate`.

  Use `--runtime_environment_file` pointing to e.g.

  ```yaml
  runtime_environment:
    container_engine: podman
    image: ghcr.io/gammasim/simtools-prod:20260622-v78010-v2025-11-30-rc-generic
    environment_file: .env
    options:
      - "--arch amd64"
      - "-v /<whatever path>/simpipe:/workdir/external/simpipe:ro"
  ```

  ([#2284](https://github.com/gammasim/simtools/pull/2284))
- Add support for running `simtools-simulate-prod` with parameters sourced directly from a production job grid ECSV file.
  Allows to use `--job_grid_file` / `--job_grid_row` to select a specific row from a job grid file to run a simulation with the parameters defined in that row. ([#2291](https://github.com/gammasim/simtools/pull/2291))
- Added backend-neutral parameter-scan grids for NSB and proton bias-curve simulations, with optional scan fields supported by the HTCondor submission generator. ([#2298](https://github.com/gammasim/simtools/pull/2298))
- Change simulation production grid from RA/Dec based to HA/Dec based.
  Simplify production grid table with less columns and more descriptive column names.
  Update sim_telarray metadata to include array Az/Ze and HA/Dec information. ([#2313](https://github.com/gammasim/simtools/pull/2313))
- Improve `simtools-plot-corsika-limits`:
  - correctly handle viewcone limits for cases of point-like simulations
  - improve plotting by adding projections of distance and energy axes to 2D distribution panels
  - set consistent limits to the axes when plotting: always use the broad-range simulation limits

  ([#2319](https://github.com/gammasim/simtools/pull/2319))
- Add functionality to `simtools-resources-test-generate` to run a single test generation config file using the `--config_file` option.

  Example:

  ```
   simtools-resources-test-generate --test_directory . --simtools_version v0.34.0 --overwrite_collection_files \
           --config_file simtools-tests/v0.34.0/integration_tests/config_files/generate_array_config_alpha_north_5.0.0.config.yml
   ``` ([#2321](https://github.com/gammasim/simtools/pull/2321))
- Enable `--runtime_environment_file` setting of run time environment (e.g., a container environment) with correct path settings for test resource generation and generic application running. ([#2323](https://github.com/gammasim/simtools/pull/2323))
- Introduce schema-validation for `sim_telarray` metaparameters.
  To export the full metadata description including all model parameters, use application `simtools-export-sim-telarray-metadata-schema`. ([#2324](https://github.com/gammasim/simtools/pull/2324))
- Add schema URL to metadata of job grid table. Add functionality to `simtools-validate-file-using-schema` to read this schema from the header file. ([#2327](https://github.com/gammasim/simtools/pull/2327))
- Generalize the creation and use of trigger-event histograms with several major improvements:

  Add a generic application, `simtools-write-trigger-histograms`, to build and write trigger-event
  histograms from reduced event-data files. The following applications were updated to use these
  generic histograms:

  - `simtools-compare-productions`
  - `simtools-production-derive-corsika-limits`
  - `simtools-plot-simulated-event-distributions`
  - `simtools-production-derive-monte-carlo-statistics`

  Improve the estimation of required Monte Carlo statistics in
  `simtools-production-derive-monte-carlo-statistics` by using the generic histograms and by
  providing a more robust estimate of the relative statistical uncertainty.

  Improve file-type related utilities:

  - add a utility application, `simtools-inspect-file`, to print the main structure and metadata of a
    simtools-generated file.
  - add the new modules `simtools.io.file_type` and `simtools.io.file_inspector` with helper
    functions to identify and inspect files.

  ([#2329](https://github.com/gammasim/simtools/pull/2329))
- Calculate mean, max, and stdev of shower-reuse as function of energy, core, and angular distance:

  - filled and saved with `simtools-write-trigger-histograms`
  - plotted with `simtools-plot-simtel-events`

  ([#2331](https://github.com/gammasim/simtools/pull/2331))

### Maintenance

- Improve robustness when writing reduced event-data HDF5 files with `simtools-write-reduced-event-lists`. ([#2296](https://github.com/gammasim/simtools/pull/2296))
- Increase performance and efficiency of `simtools-write-reduced-event-lists`. ([#2310](https://github.com/gammasim/simtools/pull/2310))
- Add flake8-cognitive-complexity to pre-commit stage. ([#2311](https://github.com/gammasim/simtools/pull/2311))
- Improve efficiency and memory footprint for reading of reduced event data and histogram filling
  for `simtools-production-derive-corsika-limits`. ([#2316](https://github.com/gammasim/simtools/pull/2316))
- Simplify naming of sim_telarray configuration files written to disk for simulation production:
  - telescope configuration files are now of type `CTAO-LSTS-01.cfg`, `CTAO-SSTS-25.cfg`
  - array configuration files are of type `CTAO-South-beta.cfg`
  - raises an exception if existing configuration files are overwritten by an application.
  - add a run-number level to the model sub directory to avoid overwriting for applications using several models.

  ([#2318](https://github.com/gammasim/simtools/pull/2318))
- Review and improve pylint options with less disabled messages. ([#2330](https://github.com/gammasim/simtools/pull/2330))
- Major refactor of application documentation generation:

  - read command line parameters from their definition in the configuration module (instead of repeating the help messages in the docstring)
  - allow to read the integration test configuration file and use them as use-case examples in the application documentation

  ([#2333](https://github.com/gammasim/simtools/pull/2333))
- Improve guidance for coding agents and generalize (so they can now be used with Copilot, Claude, and Codex):
  - add a generic `AGENTS.md` (replaces `.github/copilot-instructions.md`)
  - move skills to `.agents/skills` and add a documentation skill.

  ([#2337](https://github.com/gammasim/simtools/pull/2337))
- Change trigger for simtools-prod and simtools-dev container generation. Don't push when running on main. Push for tags of type `vXX.YY.ZZ-rc` (release candidates). ([#2339](https://github.com/gammasim/simtools/pull/2339))
- Update of tests/resources with re-generated files. General update to model version v7.0.0. ([#2340](https://github.com/gammasim/simtools/pull/2340))


## [v0.33.0](https://github.com/gammasim/simtools/releases/tag/v0.33.0) - 2026-06-30

### API Changes

- Remove obsolete `read_value_from_file` function from `data_reader` and corresponding unit tests. ([#2272](https://github.com/gammasim/simtools/pull/2272))

### Bugfixes

- Fix writing of CORSIKA input file: add setting of runnumber (`RUNNR`), `HOST`, `USER`. ([#2259](https://github.com/gammasim/simtools/pull/2259))
- Small bug fix in retrieving run times < 1 s: zero should be treated as a valid value. ([#2274](https://github.com/gammasim/simtools/pull/2274))
- Fix sim_telarray output validation and include paths, stabilize PSF calculations, correct waveform plot time axes, and validate expected event counts of zero. ([#2294](https://github.com/gammasim/simtools/pull/2294))

### Documentation

- Improve and expand documentation on how to configure and run simulation productions. ([#2253](https://github.com/gammasim/simtools/pull/2253))

### New Features

- Improved generation of CORSIKA production grid, including Emax scaling, better interpolation, more plotting. ([#2246](https://github.com/gammasim/simtools/pull/2246))
- Replace NSB axis in simtools-production-generate-grid by using integrated nsb rate derived from site model. ([#2257](https://github.com/gammasim/simtools/pull/2257))
- Allow simtools-production-generate-grid to generate large grids with millions of grid points. ([#2262](https://github.com/gammasim/simtools/pull/2262))
- Add export functionality for mirror list model parameter file to `ecsv` format. ([#2273](https://github.com/gammasim/simtools/pull/2273))
- Add schema for production grid table file. ([#2277](https://github.com/gammasim/simtools/pull/2277))
- Enforce file length limits for sim_telarray configuration files. ([#2287](https://github.com/gammasim/simtools/pull/2287))
- Allow `simtools-production-derive-corsika-limits` to skip invalid reduced event-data HDF5 files. ([#2289](https://github.com/gammasim/simtools/pull/2289))
- Add `--ignore_existing_parameter_version` to skip model-parameter version checks in applications and workflows. ([#2292](https://github.com/gammasim/simtools/pull/2292))

### Maintenance

- Add GitHub pull request template for release candidates. ([#2252](https://github.com/gammasim/simtools/pull/2252))
- Update `plt.get_cmap` command to run with matplotlib v3.11. ([#2261](https://github.com/gammasim/simtools/pull/2261))
- Remove obsolete application `simtools-production-merge-corsika-limits`. ([#2263](https://github.com/gammasim/simtools/pull/2263))
- Add git-lfs to the simtools development Docker image. ([#2266](https://github.com/gammasim/simtools/pull/2266))
- Remove FITS support for reduced event data writer and reader. ([#2276](https://github.com/gammasim/simtools/pull/2276))
- Add McCabe complexity check to ruff settings. ([#2302](https://github.com/gammasim/simtools/pull/2302))
- Add ruff rule on floating point comparison (currently in ruff preview). ([#2304](https://github.com/gammasim/simtools/pull/2304))


## [v0.32.0](https://github.com/gammasim/simtools/releases/tag/v0.32.0) - 2026-06-08

### API Changes

- Change application name `simtools-production-plot-corsika-limits` to `simtools-plot-corsika-limits` to align naming with other plotting scripts. ([#2243](https://github.com/gammasim/simtools/pull/2243))

### Bugfixes

- Fix deployment of documentation (`CI-docs`). ([#2238](https://github.com/gammasim/simtools/pull/2238))
- Fix binning effect in the derivation of the lower CORSIKA energy limit. ([#2245](https://github.com/gammasim/simtools/pull/2245))
- Fix tag-collision for docker and ORAS (Apptainer) images. ([#2250](https://github.com/gammasim/simtools/pull/2250))

### New Features

- Add functionality to define simulation production grids using a grid density parameter. Improve plotting. ([#2213](https://github.com/gammasim/simtools/pull/2213))
- Add support for providing the wavelength in the CLI for illuminator simulations. ([#2240](https://github.com/gammasim/simtools/pull/2240))

### Maintenance

- Increase robustness of CI unit and integration tests. Add caching steps for CORSIKA interaction tables, simulation models, and sonar binary as a fallback. ([#2239](https://github.com/gammasim/simtools/pull/2239))
- Disable remote model-source runs for nightly integration tests (fail too often with network issues). ([#2241](https://github.com/gammasim/simtools/pull/2241))
- Add GitHub Copilot skill for integration testing. ([#2247](https://github.com/gammasim/simtools/pull/2247))
- Fix issue with running SonarQube re-analysis for repeated commits to a PR. ([#2249](https://github.com/gammasim/simtools/pull/2249))

### Simulation model

- Update default simulation model version to [v0.16.0](https://gitlab.cta-observatory.org/cta-science/simulations/simulation-model/simulation-models/-/releases/v0.16.0). ([#2244](https://github.com/gammasim/simtools/pull/2244))


## [v0.31.0](https://github.com/gammasim/simtools/releases/tag/v0.31.0) - 2026-06-03

### API Changes

- Rename `general.ensure_iterable` to `general.ensure_list` to clarify function intent (API change). ([#2191](https://github.com/gammasim/simtools/pull/2191))

### Bugfixes

- Fixed bug in ground-to-shower coordinate transformation of passing angles in degrees where radians are expected. Fixed coordinate system orientation for transformation. ([#2194](https://github.com/gammasim/simtools/pull/2194))
- Add 'moon' NSB level to legacy simtel writer. Fix TypeError when writing HDF5 tables with object-dtype string columns (e.g. `file_name` in `FILE_INFO`). ([#2210](https://github.com/gammasim/simtools/pull/2210))
- Fix model parameter validation for dimensionless floats. ([#2222](https://github.com/gammasim/simtools/pull/2222))
- Fix bug in overwrite-model parameter mechanism for configuration_sim_telarray parameters: parameters were set for all telescopes, rather than only for the specified ones. ([#2228](https://github.com/gammasim/simtools/pull/2228))
- Fix `instrument` field in model parameter schema and restrict it to allowed names defined in `common_definitions.schema.yml`. ([#2232](https://github.com/gammasim/simtools/pull/2232))

### New Features

- Add functionality for generating job configurations for a parameter grid to `simulate_prod_htcondor_generator`. ([#2174](https://github.com/gammasim/simtools/pull/2174))
- Add Apptainer generation step to `simtools-prod` container production step. ([#2175](https://github.com/gammasim/simtools/pull/2175))
- Add functionality to `production_derive_corsika_limits` and `plot_simulated_event_distributions` to read in several event data files using glob patterns. ([#2176](https://github.com/gammasim/simtools/pull/2176))
- Add feature to allow for user-defined cosmic-ray spectra on the trigger rate application. ([#2177](https://github.com/gammasim/simtools/pull/2177))
- Add an event-level production comparison application with multi-production trigger-distribution plots. ([#2181](https://github.com/gammasim/simtools/pull/2181))
- Add the possibility to run the derivation of CORSIKA limits in parallel - e.g. for several zenith angles. ([#2182](https://github.com/gammasim/simtools/pull/2182))
- Improve derivation of CORSIKA limits and allow to define a loss fraction per energy bin ('differential loss'). ([#2185](https://github.com/gammasim/simtools/pull/2185))
- Major improvements to simulation production configuration preparation with clear separation introduced between observation grid generation and backend submission code.
  Allow NSHOW to follow a pre-defined power law for simulation production grid definition. ([#2190](https://github.com/gammasim/simtools/pull/2190))
- Add application to plot CORSIKA limits. Rearrange limits plotting for `production_merge_corsika_limits.py`. ([#2196](https://github.com/gammasim/simtools/pull/2196))
- Add schema for CORSIKA limits tables. ([#2203](https://github.com/gammasim/simtools/pull/2203))
- Add zenith-angle scaling mode for `showers_per_run` in production grid generation ([#2207](https://github.com/gammasim/simtools/pull/2207))
- Add a file collection step to simtools-run-application. ([#2215](https://github.com/gammasim/simtools/pull/2215))
- Allow integration tests to be run from any directory, not only the simtools base directory. ([#2216](https://github.com/gammasim/simtools/pull/2216))
- Add glob-pattern collection, multi-output-path support, and zenith/azimuth/NSB-encoded plot filenames to `simtools-production-derive-corsika-limits`. ([#2219](https://github.com/gammasim/simtools/pull/2219))
- Add illuminator_telescope_visibility model parameter schema ([#2220](https://github.com/gammasim/simtools/pull/2220))
- Allow a single telescope name (e.g., `MSTN-05`) as `array_layout_name`, automatically creating a single-telescope layout without requiring a model entry. ([#2221](https://github.com/gammasim/simtools/pull/2221))
- Add illuminator-telescope visibility model parameter and parallel multi-pair simulation support. A new `illuminator_telescope_visibility` schema defines which telescopes each illuminator can reach. The `simulate_illuminator` application gains `--simulate_all` and `--max_workers` options to run all valid pairs in parallel via the new `MultiIlluminatorSimulator` class. ([#2224](https://github.com/gammasim/simtools/pull/2224))

### Maintenance

- Move code from application scripts into modules to improve unit test coverage and maintainability. ([#2162](https://github.com/gammasim/simtools/pull/2162))
- Improve event data list reading performance. ([#2180](https://github.com/gammasim/simtools/pull/2180))
- Add unit-test skill to support Copilot. ([#2187](https://github.com/gammasim/simtools/pull/2187))
- Add CI tests to ensure that every simtools Python module has a corresponding unit test module. ([#2193](https://github.com/gammasim/simtools/pull/2193))
- Minor fixes to API calls, docstrings, and parameter usage. ([#2197](https://github.com/gammasim/simtools/pull/2197))
- Allow integration tests configured with `xfail_network_error: true` to xfail on network errors. ([#2199](https://github.com/gammasim/simtools/pull/2199))
- Address security issues reported by GitHub scanner (https://github.com/gammasim/simtools/security/code-scanning). ([#2209](https://github.com/gammasim/simtools/pull/2209))
- Update simtools-run-application and avoid generation of spurious directory named `output`. ([#2217](https://github.com/gammasim/simtools/pull/2217))
- Efficiency improvements for unit tests (mostly in unit tests of the plotting routines). ([#2223](https://github.com/gammasim/simtools/pull/2223))
- Minor refactoring of unit tests to clearly follow general rules (e.g., outlined in documentation or skills). ([#2226](https://github.com/gammasim/simtools/pull/2226))
- Improve efficiency of integration tests. ([#2227](https://github.com/gammasim/simtools/pull/2227))


## [v0.30.0](https://github.com/gammasim/simtools/releases/tag/v0.30.0) - 2026-05-07

### Bugfixes

- Disable Astropy IERS auto-download in offline/test mode to prevent network timeouts and spurious warnings causing test failures. ([#2129](https://github.com/gammasim/simtools/pull/2129))
- Fix sim_telarray seed handling when passing a single value to sim_telarray_seed together with sim_telarray_instrument_seed, and add integration coverage for this configuration. ([#2131](https://github.com/gammasim/simtools/pull/2131))
- Fix contradictory CLI argument behavior by making defaulted simulation options optional so help defaults are actually applied in simulate-prod. ([#2135](https://github.com/gammasim/simtools/pull/2135))
- Fill `iact_atmo_version` field correctly in the CORSIKA7 building option file (`build_opts.yml`). ([#2169](https://github.com/gammasim/simtools/pull/2169))

### Documentation

- Update contributing and authorship procedures. ([#2160](https://github.com/gammasim/simtools/pull/2160))

### New Features

- Add option to generate the production grid along declination lines and include a module to plot the production grid in horizontal and equatorial coordinate systems. ([#2075](https://github.com/gammasim/simtools/pull/2075))
- Added a unified parameter export flow for both file-backed and dict-backed table parameters, with stricter validation and normalization of table content including required `column_units` for `fadc_pulse_shape`.
  Plot table generation now selects the schema document by `model_parameter_schema_version` (with fallback), and sim_telarray/model-source handling was aligned with expanded unit test coverage. ([#2088](https://github.com/gammasim/simtools/pull/2088))
- Add additional printouts and checks for using container images (e.g., if container exists or needs to be pulled). Improve startup procedures for `simtools-run-application`. ([#2111](https://github.com/gammasim/simtools/pull/2111))
- Add UUID7-based activity IDs for each application execution, propagate into metadata, and track associated activities in workflow metadata file. ([#2113](https://github.com/gammasim/simtools/pull/2113))
- Add functionality to update simulation model directly from settings workflows using the model parameter version and derivation activity ID. ([#2115](https://github.com/gammasim/simtools/pull/2115))
- Add `model_status` keywords to `SimulationModelsInfo` schema. ([#2116](https://github.com/gammasim/simtools/pull/2116))
- Add possibility to overwrite model parameters for CORSIKA and sim_telarray configuration from command line. ([#2124](https://github.com/gammasim/simtools/pull/2124), [#2127](https://github.com/gammasim/simtools/pull/2127))
- Add the possibility to plot a single layout from an array layout parameter JSON file. ([#2126](https://github.com/gammasim/simtools/pull/2126))
- Allow custom list of telescopes for corsika limits derivation. ([#2128](https://github.com/gammasim/simtools/pull/2128))
- Allow to update `configuration_sim_telarray` fields in model files using the production info files. ([#2130](https://github.com/gammasim/simtools/pull/2130))
- Command-line arguments now take higher precedence than configuration file options. ([#2132](https://github.com/gammasim/simtools/pull/2132))
- Add command line option to select figure format(s) (e.g., png, pdf): `--figure_format`. ([#2133](https://github.com/gammasim/simtools/pull/2133))
- Remove duplication of filling metadata when writing model parameter metadata information.
  Improve filling of metadata for the case of reading CTAO layouts from the common identifier gitlab repository. ([#2134](https://github.com/gammasim/simtools/pull/2134))
- Add CORSIKA CLI options for interaction models and runtime paths. ([#2137](https://github.com/gammasim/simtools/pull/2137))
- Add `simtools-docs-produce-production-summary` application to generate a markdown table of production version descriptions from simulation-models info files. ([#2139](https://github.com/gammasim/simtools/pull/2139))
- Allow file-based model parameter tables to be written with different file names than the one stored in the model source.
  Improve writing of metadata when converting sim_telarray style tables. ([#2140](https://github.com/gammasim/simtools/pull/2140))
- Add a new application `simtools-write-reduced-event-lists` to read event data from sim_telarray and write reduced event lists. ([#2141](https://github.com/gammasim/simtools/pull/2141))
- Allow to specify model version dependent configuration parameters in configuration files. ([#2146](https://github.com/gammasim/simtools/pull/2146))
- Add functionality to the former array-layout retrieval application to retrieve besides telescopes also calibration array elements. ([#2163](https://github.com/gammasim/simtools/pull/2163))
- Add CORSIKA v7.850 to simtools-prod image generation pipeline. ([#2169](https://github.com/gammasim/simtools/pull/2169))
- Add functionality to assign valid telescope numbers to additional MSTs in legacy prod6 simulations. ([#2171](https://github.com/gammasim/simtools/pull/2171))

### Maintenance

- Consolidate usage of command line configuration; removed duplicated items and solved name conflicts (e.g. zenith vs zenith_angle). ([#2096](https://github.com/gammasim/simtools/pull/2096))
- Do not use compact numeric list in json for non-dict-type numerical values. ([#2114](https://github.com/gammasim/simtools/pull/2114))
- Generalize reading from git repositories. Add CTAO git repos as default values. ([#2115](https://github.com/gammasim/simtools/pull/2115))
- Change legend font size in tabular plotting. ([#2119](https://github.com/gammasim/simtools/pull/2119))
- Add command line flag to set the setting-workflows git tag for `maintain_simulation_model_add_production`. ([#2120](https://github.com/gammasim/simtools/pull/2120))
- Fix writing of dict-table style model parameter files. Improve and simplify API of ModelDataWriter. ([#2121](https://github.com/gammasim/simtools/pull/2121))
- Improve accuracy and completeness of Copilot instructions. ([#2136](https://github.com/gammasim/simtools/pull/2136))
- Add retry-attempts for downloading CORSIKA interaction tables in CI to increase robustness against network issues. ([#2142](https://github.com/gammasim/simtools/pull/2142))
- Add retry-attempts for cloning of model parameter repository to increase robustness against network issues. ([#2143](https://github.com/gammasim/simtools/pull/2143))
- Use a GitHub Action for dotenv linting instead of direct installation and execution. ([#2144](https://github.com/gammasim/simtools/pull/2144))
- Remove fail fast for unit test for CI unit tests. ([#2145](https://github.com/gammasim/simtools/pull/2145))
- Run sonar in pip 3.13. matrix step (was: conda 3.13 step). ([#2147](https://github.com/gammasim/simtools/pull/2147))
- Update base images to alma linux 9.7. Install GSL from source for sim_telarray. ([#2153](https://github.com/gammasim/simtools/pull/2153))
- Remove conda option for installation of simtools. ([#2154](https://github.com/gammasim/simtools/pull/2154))
- Remove `run_mode` setup in simulate_illuminator to avoid user confusion. ([#2158](https://github.com/gammasim/simtools/pull/2158))
- Remove obsolete model-source scripts to dump / upload model data. ([#2159](https://github.com/gammasim/simtools/pull/2159))
- Applied notable run-time optimization for `simtools-derive-mirror-rnda`. ([#2161](https://github.com/gammasim/simtools/pull/2161))
- Introducing --all_sites and --all_model_versions tags to auto-generate plotting combinations ([#2166](https://github.com/gammasim/simtools/pull/2166))
- Improve efficiency and robustness of CI integration tests: simulation models used for local model-source validation are cloned once only (and not once per model version matrix item). ([#2167](https://github.com/gammasim/simtools/pull/2167))
- Ensure that Apptainer image exists for HTCondor submission scripts. ([#2170](https://github.com/gammasim/simtools/pull/2170))

### Simulation model

- Update layout names for South beta layouts in production model 7.0.0. ([#2164](https://github.com/gammasim/simtools/pull/2164))
- Change default simulation models version to v0.15.0. ([#2165](https://github.com/gammasim/simtools/pull/2165))


## [v0.29.0](https://github.com/gammasim/simtools/releases/tag/v0.29.0) - 2026-04-07

### Bugfixes

- Set correct env variable `SIMTOOLS_SIM_TELARRAY_PATH` in production image. ([#2109](https://github.com/gammasim/simtools/pull/2109))

### New Features

- Add support for Gauss-Exponential pulse shape in illuminator simulations (previously only available for flashers).
  Add Lambertian angular distribution support for illuminators and allow to set the maximum angle when using Lambertian distribution. ([#2092](https://github.com/gammasim/simtools/pull/2092))

### Maintenance

- Standardized dimensionless-unit handling via `value_conversion.is_dimensionless_unit()` / `normalize_dimensionless_unit()` and updated unit-conversion behavior/tests accordingly ([#2092](https://github.com/gammasim/simtools/pull/2092))
- Moved/centralized overwrite-time model-parameter validation to `DataValidator.validate_model_parameter()` and added schema helpers to fetch per-parameter type/unit by schema version.
  ([#2092](https://github.com/gammasim/simtools/pull/2092))
- Disable markdownlint in pre-commit because it is incompatible with the Node.js version used. Update pyproject.toml to reflect changes made by pyproject-fmt. ([#2100](https://github.com/gammasim/simtools/pull/2100))

### Simulation model

- Update default simulation models version used in CI to v0.14.0. ([#2108](https://github.com/gammasim/simtools/pull/2108))


## [v0.28.0](https://github.com/gammasim/simtools/releases/tag/v0.28.0) - 2026-03-30

### API Changes

- Update command to run development container: **use bash -lc** (related to updates to git safedir). ([#2091](https://github.com/gammasim/simtools/pull/2091))

### Bugfixes

- Fix direct-injection type flasher runs, which did not produce any calibration events.
  Fix bug in pedestal calculation setting: sim_telarray requires `none` (and not `None`) for the stars option. ([#2029](https://github.com/gammasim/simtools/pull/2029))
- Increase number of flasher photons for test cases from 1e5 to 1e6 to ensure light in MSTs. ([#2045](https://github.com/gammasim/simtools/pull/2045))
- Increase number of flasher photons for tests and use a new flag to overwrite the model parameter.
  Skip telescope position file when illuminator has default downward pointing (0, 0, -1). ([#2052](https://github.com/gammasim/simtools/pull/2052))
- Fix reference frame of photons obtained from sim_telarray ray tracing from pixel (rotated) to non-rotated camera frame. ([#2054](https://github.com/gammasim/simtools/pull/2054))
- Fixed camera-efficiency unit tests to write temporary outputs instead of modifying committed files in tests/resources. ([#2067](https://github.com/gammasim/simtools/pull/2067))
- Fixes a bug in CORSIKA starting grammage code accessing telescope_model instead of telescope_models. ([#2076](https://github.com/gammasim/simtools/pull/2076))
- Add matplotlib figure cleanup in camera plotting unit tests. ([#2082](https://github.com/gammasim/simtools/pull/2082))
- Fixed CI-only model-source unit-test flakiness by hardening conftest.py model-source test detection. ([#2089](https://github.com/gammasim/simtools/pull/2089))

### Documentation

- Add step-by-step guide to run productions in an HT Condor environment. ([#2024](https://github.com/gammasim/simtools/pull/2024))
- Add documentation on coordinate systems used in simtools. ([#2051](https://github.com/gammasim/simtools/pull/2051))
- Improve documentation on setting up a local simulation-model source. ([#2080](https://github.com/gammasim/simtools/pull/2080))

### New Features

- Add checks for simulation software executable paths and existence of corsika interaction paths.
  Remove unused `general.is_executable` (which can be replaced by `shutil.which`). ([#2030](https://github.com/gammasim/simtools/pull/2030))
- Improve testing of simulation output files (CORSIKA, sim_telarray, light source simulations).
  Test now after the simulation the data, log, and metadata output for expected content.
  Allows to simplify integration tests, as most tests are already done when running the application.
  Add new keyword `skip_integration_test` to allow to skip temporarily certain tests. ([#2035](https://github.com/gammasim/simtools/pull/2035))
- Write log output to a log file to improve reproducibility (keeping the stream to stderr).
  The file can either be provided through the command line (via `--log_file`) or is
  generated automatically in `output_path` with the pattern `application_label_%Y%m%dT%H%M%SZ.log`. ([#2039](https://github.com/gammasim/simtools/pull/2039))
- Add simtools log file to grid output file tar package. ([#2040](https://github.com/gammasim/simtools/pull/2040))
- Improve `simtools-plot-simtel-events` and add functionality to plot a number
  of events for a given telescope (independent of event index). Plots are sorted
  by plot type for easier comparison.
  Minor optimization to plotting: i) solve issue with matplotlib warnings
  ii) read calibration telescope data which is not from first telescope iii) reduce aspect ([#2041](https://github.com/gammasim/simtools/pull/2041))
- Add functionality to plot tables in legacy sim_telarray format using the simtel table reader. ([#2048](https://github.com/gammasim/simtools/pull/2048))
- Add simulation of point sources at different cardinal directions and the possibility of reading them from a file.
  Improve PSF plotting. ([#2054](https://github.com/gammasim/simtools/pull/2054))
- Add functionality to simulate flasher events (full ray tracing) for several telescopes.
  For full simulations, there are now several options to select the telescopes to simulate:
  - simulate a single telescope: `--telescopes MSTN-04`
  - simulate several telescopes `--telescopes MSTN-04 MSTN-05`
  - simulate all telescopes in an array `--layout_name alpha`
  Recommended to use `light_source_type: flat_fielding`, which reads for a given telescopes the
  defined flasher name from the simulation-model source.

  Similar functionality for direction injection flasher simulations: the main difference is that
  in direct mode a single sim_telarray is written, while for full simulation there is one
  sim_telarray per telescope.

  ([#2056](https://github.com/gammasim/simtools/pull/2056))
- Add support for flasher intensity sequences as in a filter wheel in `simtools-simulate-flasher`. ([#2062](https://github.com/gammasim/simtools/pull/2062))
- Use telescope axes offsets in case of MSTs together with the illuminator. ([#2077](https://github.com/gammasim/simtools/pull/2077))

### Maintenance

- Switch to 'trigger manually only' for legacy build workflows for CORSIKA, sim_telarray and simtools.  ([#1993](https://github.com/gammasim/simtools/pull/1993))
- Update author list. ([#2019](https://github.com/gammasim/simtools/pull/2019))
- Refactor visualization of flasher events to a more generic module (preparation for a long integration test). ([#2023](https://github.com/gammasim/simtools/pull/2023))
- Reduce verbose debug messages:
  - remove success message from `schema::validate_deprecation_and_version`
  - remove `No fix applied to corsika_starting_grammage`. See issue #2025
  - remove `calibration_model::__init__::Init CalibrationModel` (very little information)
  - remove `corsika_runner(l37)::__init__::Init CorsikaRunner` (very little information)
  - remove `simtel_config_writer(l815)::write_dummy_telescope_configuration_file::Writing InvalidTelescope telescope config file` (duplicated)
  Add a filter to avoid passwords leaking into log output.

  ([#2026](https://github.com/gammasim/simtools/pull/2026))
- Ensure that all integration test configuration files are consistently lower case. ([#2027](https://github.com/gammasim/simtools/pull/2027))
- Update and replace flasher simulations test file. ([#2033](https://github.com/gammasim/simtools/pull/2033))
- Do not include mirror_reflection_random_angle in derivation of mirror alignment parameters. ([#2034](https://github.com/gammasim/simtools/pull/2034))
- Improve testing of simulation output files (CORSIKA, sim_telarray, light source simulations).
  Test now after the simulation the data, log, and metadata output for expected content.
  Allows to simplify integration tests, as most tests are already done when running the application. ([#2035](https://github.com/gammasim/simtools/pull/2035))
- Modify pre-commit codespell to pass on test files in resources directory. ([#2037](https://github.com/gammasim/simtools/pull/2037))
- Remove duplication between plot_pixel and camera modules. ([#2046](https://github.com/gammasim/simtools/pull/2046))
- Improve copilot instructions. ([#2048](https://github.com/gammasim/simtools/pull/2048))
- Update model parameter repository functionality to allow to update `configuration_corsika` parameters. ([#2060](https://github.com/gammasim/simtools/pull/2060))
- Remove dependency of unit tests on model source.
  Separate pytest fixture definitions for unit- and integration tests to increase robustness
  and avoid fixture leakage. ([#2061](https://github.com/gammasim/simtools/pull/2061))
- Parameter values that are a list of dictionaries are now shown in a separate table in the reports. ([#2073](https://github.com/gammasim/simtools/pull/2073))
- Change the reports for patch versions to only show differences between patch and minor versions. ([#2074](https://github.com/gammasim/simtools/pull/2074))
- Add illuminator name to output filenames. ([#2078](https://github.com/gammasim/simtools/pull/2078))
- Fix CI failure by setting safe Git directory to accommodate stricter ownership checks in newer Git versions. ([#2085](https://github.com/gammasim/simtools/pull/2085))

### Simulation model

- Add new model parameters to describe:
  - number of photons emitted by flasher devices (`flasher_photons` and `flasher_var_photons`); used by light emission package
  - number of flasher photons at each pixel (`flasher_photons_at_pixel` and `flasher_var_photons_at_pixel`); used by flasher simulations of sim_telarray ("direct_injection")

  ([#2043](https://github.com/gammasim/simtools/pull/2043))
- Change default version for simulation model repository to v0.13.0. ([#2083](https://github.com/gammasim/simtools/pull/2083))


## [v0.27.1](https://github.com/gammasim/simtools/releases/tag/v0.27.1) - 2026-02-04

### Maintenance

- Change yaml indent to 2 to synchronize pre-commit settings and output settings throughout all simulation models repositories. ([#2021](https://github.com/gammasim/simtools/pull/2021))


## [0.27.0](https://github.com/gammasim/simtools/releases/tag/0.27.0) - 2026-02-03

### API Changes

- Changes to the setting of seeds for sim_telarray:

  - use `sim_telarray_random_instrument_instances` and `sim_telarray_instrument_seed` to generate a random seed file for the given number of configurations.
  - use `sim_telarray_seed` together with `sim_telarray_instrument_seed` to set both instrument (configuration) and simulation seeds. These parameters completely fix the seeds and should only be used for testing purposes.

  ([#1982](https://github.com/gammasim/simtools/pull/1982))
- Update naming of simtools-prod images to `<simtools version>-corsika<corsika version>-<avx option>-simtel<sim_telarray version>`. ([#1984](https://github.com/gammasim/simtools/pull/1984))
- CORSIKA interactions tables are not part of the CORSIKA7 container anymore and also not added to the simtools-dev container.
  CORSIKA tables are available from the new [CTAO gitlab repository corsika7-interaction-tables](https://gitlab.cta-observatory.org/cta-computing/dpps/simpipe/simulation_software/corsika7-interaction-tables). This includes QGSJet-II, QGSJet-III, EPOS, EGS4, etc tables.

  To install and use the interaction tables for both production and development:

  - clone that repository into a separate directory from simtools (recommend the example such that it is reachable from inside the simtools-dev container by `/workdir/external/simpipe/simulation_software/corsika7-interaction-tables/interaction-tables/`
  - ensure [Git LFS](https://git-lfs.com/) is installed and, after cloning, run `git lfs install` (once per system) and `git lfs pull` in the cloned repository so that the actual interaction table files (and not only pointer files) are downloaded
  - Add a new env variable called `SIMTOOLS_CORSIKA_INTERACTION_TABLE_PATH` pointing to that path (see example in `.env_table`)

  Integration tests are cloning this repository and making the interaction tables available during testing.

  ([#1987](https://github.com/gammasim/simtools/pull/1987))

### Bugfixes

- Correct calculation of lateral photon densities for histograms generated from CORSIKA. ([#1994](https://github.com/gammasim/simtools/pull/1994))

### Documentation

- Improve documentation on available container images. Add new page to users guide with most important available images. ([#1953](https://github.com/gammasim/simtools/pull/1953))
- Improve documentation for CORSIKA and related container images. ([#1991](https://github.com/gammasim/simtools/pull/1991))
- Add disclosure on using AI tools. ([#1992](https://github.com/gammasim/simtools/pull/1992))
- Improve documentation for integration tests with additional details on the different types of tests. ([#2017](https://github.com/gammasim/simtools/pull/2017))

### New Features

- Implement gradient descent for the derivation of mirror_reflection_random_angle. Implement general tools for multiprocessing. ([#1911](https://github.com/gammasim/simtools/pull/1911))
- Rename simtools-calculate-incident-angles to simtools-derive-incident-angle, add histogram calculation and writing functionality and output metadata. ([#1938](https://github.com/gammasim/simtools/pull/1938))
- Add functionality to overwrite simulation model parameters from the command line using `--overwrite_model_parameters`. ([#1960](https://github.com/gammasim/simtools/pull/1960))
- Use `DATDIR` CORSIKA input file flag to point to directory with interaction table files. ([#1970](https://github.com/gammasim/simtools/pull/1970))
- Add EPOS as interaction model and include input flags to CORSIKA input file writer. ([#1972](https://github.com/gammasim/simtools/pull/1972))
- Simplified and consistent simtools, CORSIKA, and sim_telarray package tagging:
  i.e.,`simtools-prod-<version>`, `simtools-dev-<version>`, `corsika7-<version>-<avx optimization>`, `sim_telarray-<version>`. ([#1975](https://github.com/gammasim/simtools/pull/1975))
- Add random seed module to generate seeds based on numpy.SeedSequence.
  Add SimtelSeeds data class to hold and generate seeds for sim_telarray simulations. ([#1982](https://github.com/gammasim/simtools/pull/1982))
- Add CORSIKA v78050, see [release notes (KIT gitlab; requires access)](https://gitlab.iap.kit.edu/AirShowerPhysics/corsika-legacy/corsika7/-/releases/v7.8050). ([#1983](https://github.com/gammasim/simtools/pull/1983))
- Add sim_telarray, hessio, stdtools tagging using the CTAO gitlab release tags. ([#1985](https://github.com/gammasim/simtools/pull/1985))
- Change of the default interaction model from qgs3 to epos (this allows to avoid to download the Gigabyte large QGSJet tables). ([#1987](https://github.com/gammasim/simtools/pull/1987))
- Adds support for simulating arbitrary telescope layouts with CORSIKA (including “probe” telescopes for lateral density comparisons), and refactors overwrite-parameter handling to be read/validated once and reused across models. Expand functionality to generated regular arrays of telescopes with different shapes. ([#1995](https://github.com/gammasim/simtools/pull/1995))
- Add functionality to `simtools-validate-camera-efficiency` to print fraction of light below 290 nm (as required for B-TEL-0095).
  Introduce simple module describing the atmosphere. ([#1998](https://github.com/gammasim/simtools/pull/1998))
- Add `git-lfs` to simtools-prod containers. ([#2001](https://github.com/gammasim/simtools/pull/2001))

### Maintenance

- Add search patterns in integration tests and fix bug when using an isotropic angular distribution in the illuminator simulations. ([#1940](https://github.com/gammasim/simtools/pull/1940))
- Unify execution of run scripts by consistently always use `job_manage.submit()`.
  Improved `_make_run_command` for better readability. ([#1977](https://github.com/gammasim/simtools/pull/1977))
- Improve file management for light emission simulations (flasher/illuminators). Change of output file naming and directory tree. ([#1981](https://github.com/gammasim/simtools/pull/1981))
- Simplified setting of `corsika_seeds` and `sim_telarray_seeds`. ([#1982](https://github.com/gammasim/simtools/pull/1982))
- Solve sphinx errors after update to sphinx 9.10. ([#1988](https://github.com/gammasim/simtools/pull/1988))
- Add the ability to pass a label to RayTracing instead of using a cached label from the telescope model. ([#1999](https://github.com/gammasim/simtools/pull/1999))
- Ensure that model data writer is not changing the general output path for all other modules.
  Change and simplify model data writer API. ([#2000](https://github.com/gammasim/simtools/pull/2000))
- Reduce the number of unnecessary debug statements. ([#2002](https://github.com/gammasim/simtools/pull/2002))
- Improve model parameter overwrite function with an explicit `flat_dict` statement to avoid being flooded by warnings like `WARNING::model_parameter(l519)::overwrite_parameters::Parameter MSTS-05 not found in model MSTS-12, cannot overwrite it.` (note the error in the warning). ([#2003](https://github.com/gammasim/simtools/pull/2003))
- Add values for camera efficiency application to test against reference values. Add YAML-type output for validate_camera_efficiency. ([#2017](https://github.com/gammasim/simtools/pull/2017))


## [v0.26.0](https://github.com/gammasim/simtools/releases/tag/v0.26.0) - 2026-01-08

### API Changes

- Changes in the environment variables set in the `.env` file.

  Added explicit setting of the simulation software branches:

  - CORSIKA: e.g., `SIMTOOLS_CORSIKA_PATH=/workdir/simulation_software/corsika7`
  - sim_telarray: e.g., `SIMTOOLS_SIMTEL_PATH=/workdir/simulation_software/sim_telarray`

  Added explicit setting of the interaction models:

  - high-energy interaction model: e.g., `SIMTOOLS_CORSIKA_HE_INTERACTION=qgs3`
  - low-energy interaction model: e.g., `SIMTOOLS_CORSIKA_LE_INTERACTION=urqmd`

  For images generated before this change, it is enough to set one single variable:

  `SIMTOOLS_SIMTEL_PATH=/workdir/sim_telarray/sim_telarray`

  ([#1917](https://github.com/gammasim/simtools/pull/1917))
- Change in naming of simtools docker images:

  - [CORSIKA image](https://github.com/gammasim/simtools/pkgs/container/corsika7) is called e.g. `ghcr.io/gammasim/corsika7:0.26.0-78010-avx512f`
  - [sim_telarray image](https://github.com/gammasim/simtools/pkgs/container/sim_telarray) is called e.g. `ghcr.io/gammasim/sim_telarray:0.26.0-<sim_telarray version>`
  - [simtools-dev image](https://github.com/gammasim/simtools/pkgs/container/simtools-dev) is called e.g. `ghcr.io/gammasim/simtools-dev:latest` (safe to use the latest tag here)
  - [simtools-prod image](https://github.com/gammasim/simtools/pkgs/container/simtools-prod) is called e.g. `ghcr.io/gammasim/simtools-prod:0.26.0-corsika<corsika version>-<avx flag>-simtel<sim_telarray version>`

  ([#1954](https://github.com/gammasim/simtools/pull/1954))
- Changed path to `sim_telarray` to `SIMTOOLS_SIM_TELARRAY_PATH` (from `SIMTOOLS_SIMTEL_PATH`). Requires changes by the users to their `.env` files. ([#1957](https://github.com/gammasim/simtools/pull/1957))

### New Features

- Add integration tests for newly added flasher types  MSFx-NectarCam,  MSFx-FlashCam, LSFN-design, LSFS-design. ([#1817](https://github.com/gammasim/simtools/pull/1817))
- Improve handling of model parameters with output schema definition: introduce a legacy model parameter handler. ([#1910](https://github.com/gammasim/simtools/pull/1910))
- Allow output of flasher angular distribution tables for Lambertian distribution. ([#1916](https://github.com/gammasim/simtools/pull/1916))
- Refactoring the image building process (CORSIKA/sim_telarray/simtools):

  - separate images for CORSIKA and sim_telarray
  - simtools image combined both plus adds for the development image the QGSJet tables
  - main directory changed to `/workdir/simulation_software/` with e.g.
     - `/workdir/simulation_software/corsika`
     - `/workdir/simulation_software/sim_telarray`
  - simulation software packages pulled from git repositories
     - CORSIKA7 from KIT gitlab and CORSIKA build configuration from CTAO gitlab
     - sim_telarray, hessio, and stdtools from CTAO gitlab
  - new build process for CORSIKA7 using coconut and configuration files

  ([#1917](https://github.com/gammasim/simtools/pull/1917))
- - Introduce central settings module for configuration args, model_source_config, and path definitions.
  - Use new `settings.config``for simtel_path`usage through all modules.
  - Introduce `corsika_path` and `corsika_he_interaction` , `corsika_le_interaction` settings to indicate CORSIKA installation path and interaction models.
  - Ensure backwards compatibility to legacy simtools images for paths and build opts configuration files.

  ([#1921](https://github.com/gammasim/simtools/pull/1921))
- Allow to fill and plot simulated event distributions from both CORSIKA and sim_telarray output files.
  Add simple plotting application `simtools-plot-simulated-event-distributions`. ([#1934](https://github.com/gammasim/simtools/pull/1934))
- Use adjustText for the labels in the array layout plot to avoid overlapping labels. ([#1937](https://github.com/gammasim/simtools/pull/1937))
- Improved functionality to plot Cherenkov photon distributions read from CORSIKA IACT files:

  - allow to compare distributions from different files
  - additional 1D and 2D distributions with improved plotting
  - several bug fixes in relation of weighting and density calculation

  This includes a complete refactoring of the class with focus on plotting.

  ([#1939](https://github.com/gammasim/simtools/pull/1939))
- Add building workflow for simtools-prod image.
  Update docker files and building workflows for CORSIKA, sim_telarray, and simtools.
  Simplify package naming. ([#1954](https://github.com/gammasim/simtools/pull/1954))
- Add integration test run to updated production image building. Reuse existing integration tests and simplify building steps. ([#1955](https://github.com/gammasim/simtools/pull/1955))
- Improved version and build info handling:

  - simtools application prints at startup now the simtools, model-source, CORSIKA, and sim_telarray versions
  - simtools applications output full build information for log level `DEBUG`
  - added two new command line options:
    - `--build_info` to print detailed build information of the application
    - `--export_build_info EXPORT_BUILD_INFO` export build information to file (json or yaml format)
  - removed applications `simtools-print-version` (above functionality replaces it)
  - Changed path to `sim_telarray` to `SIMTOOLS_SIM_TELARRAY_PATH` (from `SIMTOOLS_SIMTEL_PATH`). This is consistent with the naming of the simulation software packages and the schema values.

  ([#1957](https://github.com/gammasim/simtools/pull/1957))

### Maintenance

- Integrate the new unified flasher pulse shape parameter `flasher_pulse_shape` (now a 3-element list `[shape, width_ns, exp_decay_ns]`). ([#1900](https://github.com/gammasim/simtools/pull/1900))
- Allow test_generate_production_grid.py::test_convert_altaz_to_radec_and_coordinates to xfail due to intermittent network issues. ([#1914](https://github.com/gammasim/simtools/pull/1914))
- Add logfile pattern checks for full flasher simulations, update integration test files and add a pulse shape mapping. ([#1924](https://github.com/gammasim/simtools/pull/1924))
- Replace `model_source_config` by `settings.config.model_source_config` throughout all modules. ([#1927](https://github.com/gammasim/simtools/pull/1927))
- Moved `simtel_io_event_*` modules to `sim_events` submodule and renamed `eventio_handler` to `file_info`.
  Updated imports and class names across dependent modules to reflect generalized event file handling. ([#1936](https://github.com/gammasim/simtools/pull/1936))
- Add ERA (Found commented-out code) to ruff configuration (used with precommit). ([#1942](https://github.com/gammasim/simtools/pull/1942))
- Add PERF settings to ruff (used by pre-commit) for improved maintainability. ([#1943](https://github.com/gammasim/simtools/pull/1943))
- Update pylint configuration to be more aligned with SonarQ requirements. ([#1944](https://github.com/gammasim/simtools/pull/1944))
- Move and rename application `simtools-write-array-element-positions-to-repository` to `simtools-maintain-simulation-model-write-array-element-positions`.
  Add integration and unit tests. ([#1958](https://github.com/gammasim/simtools/pull/1958))
- Minor code quality improvements reported by GitHub Code QL. ([#1959](https://github.com/gammasim/simtools/pull/1959))
- Fixed failing unit tests for `test_visualize` by adding missing `plt.close()`. ([#1967](https://github.com/gammasim/simtools/pull/1967))

### Simulation model

- Change default simulation models version to 0.12.0. ([#1918](https://github.com/gammasim/simtools/pull/1918))


## [v0.25.0](https://github.com/gammasim/simtools/releases/tag/v0.25.0) - 2025-11-19

### Bugfixes

- Bugfix in comparison of sim-telarray configuration files: ignore system dependent metadata values. ([#1873](https://github.com/gammasim/simtools/pull/1873))
- Fix thread-safe model-source initialization and idle-resource cleanup. ([#1899](https://github.com/gammasim/simtools/pull/1899))
- Fix simulation model production table upload: full updates tables need not to search through the model history. This led to the addition of deprecated parameters back into the production. ([#1913](https://github.com/gammasim/simtools/pull/1913))

### New Features

- Add pulse shape table writer for light emission flasher simulations. ([#1851](https://github.com/gammasim/simtools/pull/1851))
- Add CORSIKA executable compiled with CURVED option to docker images (`corsika-curved`). ([#1859](https://github.com/gammasim/simtools/pull/1859))
- Improve array plotting with more custom configuration options. ([#1860](https://github.com/gammasim/simtools/pull/1860), [#1862](https://github.com/gammasim/simtools/pull/1862))
- Add tests for certain strings in the CORSIKA and sim_telarray log files. ([#1882](https://github.com/gammasim/simtools/pull/1882))
- Verify that the request and actually simulated number of events is identical for CORSIKA and sim_telarray simulations. ([#1883](https://github.com/gammasim/simtools/pull/1883))
- Add tests that certain strings do not appear in the CORSIKA and sim_telarray log file (see also PR #1882) ([#1885](https://github.com/gammasim/simtools/pull/1885))
- Added functionality to plot mirrors and implemented auto plotting of mirrors for the reports. ([#1886](https://github.com/gammasim/simtools/pull/1886))
- Add test to verify that number of CORSIKA events is consistent with requested number of events. ([#1890](https://github.com/gammasim/simtools/pull/1890))
- Add application for pulse shape parameter derivation and move existing functionality there. ([#1894](https://github.com/gammasim/simtools/pull/1894))
- Add possibility to run sim_telarray only using an existing CORSIKA file with `simtools-simulate-prod`. ([#1896](https://github.com/gammasim/simtools/pull/1896))

### Maintenance

- Refactor `simtools-validate-file-using-schema` and improve unit testing of code. ([#1857](https://github.com/gammasim/simtools/pull/1857))
- Introducing a new psf optimizer class and improving exception handling. ([#1864](https://github.com/gammasim/simtools/pull/1864))
- Update model version to ensure reproducibility if given as MAJOR.MINOR. Revert testing to exact semver version. ([#1870](https://github.com/gammasim/simtools/pull/1870))
- Improve description of `submit_array_layouts`. Fix model parameter writing of instrument for site parameters. ([#1872](https://github.com/gammasim/simtools/pull/1872))
- Introducing a data class and capping maximum learning rate in PSF optimization modules. ([#1875](https://github.com/gammasim/simtools/pull/1875))
- Remove unused command line parameter `data_directory` from simtools-simulate-prod. ([#1891](https://github.com/gammasim/simtools/pull/1891))
- Remove unused command line parameter `number_of_runs` from simtools-simulate-prod. Simulate always a single run number. ([#1893](https://github.com/gammasim/simtools/pull/1893))
- Introduce consistent naming for pedestal runs and output files: always start with `pedestal...` (e.g., `pedestals_dark`). ([#1904](https://github.com/gammasim/simtools/pull/1904))
- Suppress remote model-source connection close debug message in unit test. ([#1906](https://github.com/gammasim/simtools/pull/1906))
- Documentation is now generated for each push. Deployment changed to either the release of a version, merge to main, or manual trigger. ([#1907](https://github.com/gammasim/simtools/pull/1907))
- Update ignore pattern for log file inspector to ignore warnings on `getpwuid` obtained in AIV environment. ([#1912](https://github.com/gammasim/simtools/pull/1912))

### Simulation model

- Merge all flasher pulse shape parameters (shape, width, exp decay) into a single parameter `flasher_pulse_shape`. ([#1895](https://github.com/gammasim/simtools/pull/1895))


## [v0.24.0](https://github.com/gammasim/simtools/releases/tag/v0.24.0) - 2025-10-28

### Bugfixes

- Bugfix in validation of generated sim_telarray configuration: missing assert on the outcome of the tests (tests always passed, even with differences). ([#1856](https://github.com/gammasim/simtools/pull/1856))
- Fixed array trigger file generation to properly combine non-hardstereo telescopes. Previously, each telescope type generated separate trigger lines, preventing software stereo triggers between different telescope types (e.g., SST+MST). Now hardstereo lines remain separate while non-hardstereo telescopes are combined into a single line, enabling cross-telescope-type triggering. ([#1863](https://github.com/gammasim/simtools/pull/1863))

### New Features

- Add new simulation model parameter `transit_time_random`. ([#1808](https://github.com/gammasim/simtools/pull/1808))
- Implement version check for model parameters for any software type. ([#1842](https://github.com/gammasim/simtools/pull/1842))
- Add possibility to define new base models taking into account the correct history of models for `simtools-maintain-simulation-model-add-production`. ([#1844](https://github.com/gammasim/simtools/pull/1844))
- Add possibility to change model parameters from command line using the `--overwrite_model_parameters` command line parameter. ([#1850](https://github.com/gammasim/simtools/pull/1850))

### Maintenance

- Change source of simulation-model repository in CI to 'main' branch of simulation model repository.
  Tests against the latest release versions for simtools release candidates (`1.2.3-rc`).
  Allow to configure simulation model repository branches for manually triggered workflows. ([#1846](https://github.com/gammasim/simtools/pull/1846))
- Review and update all XPASS unit tests. ([#1855](https://github.com/gammasim/simtools/pull/1855))

### Simulation model

- Change default simulation-model repository version to 0.11.0. ([#1852](https://github.com/gammasim/simtools/pull/1852))


## [v0.23.0](https://github.com/gammasim/simtools/releases/tag/v0.23.0) - 2025-10-13

### Bugfixes

- Bugfix in comparing model versions in integration tests to decide which tests should run.
  Bugfix in getting model parameter values with units for the case of value-unit pairs consisting of lists with None entries. ([#1805](https://github.com/gammasim/simtools/pull/1805))
- Fix a bug where hard stereo trigger was set every time the hard_stereo key existed in dictionary, rather than checking its value. Now it only sets hardstereo if the value is True. ([#1813](https://github.com/gammasim/simtools/pull/1813))
- Bugfix packing model files: model version was not taken into account correctly. ([#1818](https://github.com/gammasim/simtools/pull/1818))
- Bugfix in preparing sim_telarray command for shower simulations: power-law configuration (used to fill histograms) set at the wrong place. ([#1825](https://github.com/gammasim/simtools/pull/1825))
- Bugfix in writing sim_telarray configuration option: "-C show=all" should be last in command. ([#1828](https://github.com/gammasim/simtools/pull/1828))

### New Features

- Add new CORSKIA / sim_telarray image build for:

  - CORSIKA 7.8010
  - Bernloehr package 1.70
  - sim_telarray 250903

  Improved downloading script and handling of QGSJet tables.

  ([#1824](https://github.com/gammasim/simtools/pull/1824))
- Fill telescope design types into sim_telarray metadata field for `camera_config_variant` and `optics_config_variant`. ([#1826](https://github.com/gammasim/simtools/pull/1826))
- Allow to highlight or grey out telescopes in layout plotting application. ([#1829](https://github.com/gammasim/simtools/pull/1829))
- Allow to provide integers in scientific notation in yaml configuration files. Currently only implemented for the --number_of_photons argument of calculate_incident_angles.py. ([#1837](https://github.com/gammasim/simtools/pull/1837))

### Maintenance

- Add application control functionality for all simtools applications. ([#1809](https://github.com/gammasim/simtools/pull/1809))
- Adding --all_model_versions flag for calibration and software report generation. ([#1815](https://github.com/gammasim/simtools/pull/1815))
- Replace superlinter in linter CI. Add toml linter and shellcheck to precommit. ([#1838](https://github.com/gammasim/simtools/pull/1838))
- Update one function used in the tests to comply with version 2.x of pyeventio. ([#1840](https://github.com/gammasim/simtools/pull/1840))


## [v0.22.0](https://github.com/gammasim/simtools/releases/tag/v0.22.0) - 2025-09-30

### Bugfixes

- Fix integration tests after introducing the usage of `major.minor` model versions for tests. ([#1777](https://github.com/gammasim/simtools/pull/1777))
- Use correct sign for flasher distance calculation with flasher z coordinate pointing towards camera. ([#1784](https://github.com/gammasim/simtools/pull/1784))

### Documentation

- Improve documentation on model-data publication. ([#1775](https://github.com/gammasim/simtools/pull/1775))

### New Features

- Add software version range validation. Introduce software version for updated or new flasher simulation model parameters. ([#1763](https://github.com/gammasim/simtools/pull/1763))
- Implement simulation models production table and model parameter update using the `simtools-maintain-simulation-model-add-production` application. ([#1765](https://github.com/gammasim/simtools/pull/1765))
- Schema for info.yml files used in simulation models. ([#1790](https://github.com/gammasim/simtools/pull/1790))
- Add flat-fielding devices for all telescope types. ([#1798](https://github.com/gammasim/simtools/pull/1798))
- Add the model-repository upload application for simplified publication of repository data. ([#1801](https://github.com/gammasim/simtools/pull/1801))
- Add flasher exponential decay pulse shape parameter. ([#1802](https://github.com/gammasim/simtools/pull/1802))

### Maintenance

- Linked parameter plots to parameter comparison reports. ([#1661](https://github.com/gammasim/simtools/pull/1661))
- Added CLI argument to flexibly change PSF containment percentage as needed. ([#1766](https://github.com/gammasim/simtools/pull/1766))
- Remove 'LATEST' options when setting the `MODEL_SOURCE_SIMULATION_MODEL_VERSION` configuration option (require explicit setting of the model version). ([#1785](https://github.com/gammasim/simtools/pull/1785))
- Introduce simpler naming for the model repository. ([#1787](https://github.com/gammasim/simtools/pull/1787))
- Remove `use_plain_output` option and generalize output direction generation. ([#1792](https://github.com/gammasim/simtools/pull/1792))
- Simplify generation of production image and remove outdated `build-corsika-simtelarray` target. ([#1794](https://github.com/gammasim/simtools/pull/1794))
- Increase robustness for unit and integration tests when cloning remote Git repositories. Add a 3x retry. ([#1796](https://github.com/gammasim/simtools/pull/1796))
- Split CORSIKA/sim_telarray and simtools images into two. ([#1797](https://github.com/gammasim/simtools/pull/1797))
- Change minimum python version requirement to 3.12 (following CTAO recommendation). ([#1799](https://github.com/gammasim/simtools/pull/1799))
- Remove 'instrument:type' and 'instrument:site' in model parameter schema files. ([#1803](https://github.com/gammasim/simtools/pull/1803))


## [v0.21.0](https://github.com/gammasim/simtools/releases/tag/v0.21.0) - 2025-09-23

### Bugfixes

- Fix output file error when running application `simtools-print-version`. ([#1774](https://github.com/gammasim/simtools/pull/1774))
- Bugfix in configuring hard-stereo array triggers (`hard_stereo` should be `hardstereo` in `array_trigger.dat`). ([#1780](https://github.com/gammasim/simtools/pull/1780))

### New Features

- Implemented gradient descent minimisation for psf parameter optimisation, KS statistic as a sanity check, and monte carlo error on the simulated psf. ([#1717](https://github.com/gammasim/simtools/pull/1717))
- Add functionality to work with delta-type production tables of the simulation model for patch updates. ([#1758](https://github.com/gammasim/simtools/pull/1758))
- Automatic retrieval of the latest patch version for the simulation model.
  Allow `--model_version=6.0` being resolved to the newest version. ([#1768](https://github.com/gammasim/simtools/pull/1768))


## [v0.20.0](https://github.com/gammasim/simtools/releases/tag/v0.20.0) - 2025-09-12

### Bugfixes

- Fix warning messages in simtel metadata reader to avoid the log-file testing routines to fail. ([#1712](https://github.com/gammasim/simtools/pull/1712))
- Developer image is using an old base image with CORSIKA and sim_telarray. Fix naming of containers used in developer image to ensure the most recent are used. ([#1716](https://github.com/gammasim/simtools/pull/1716))
- Introduce `MODEL_SOURCE_SIMULATION_MODEL_VERSION` to fix instability of environment when introducing new model parameters. ([#1729](https://github.com/gammasim/simtools/pull/1729))
- Fix reduce complexity issue raised in sonar in plot simtel events. ([#1735](https://github.com/gammasim/simtools/pull/1735))
- Fix bug in schema file for model parameters regarding schema version. Improved printing on error. ([#1742](https://github.com/gammasim/simtools/pull/1742))

### New Features

- Add new application to calculate telescope and array trigger rates from reduced event lists. ([#1685](https://github.com/gammasim/simtools/pull/1685))
- Add application to calculate photon incident angles at the camera plane. ([#1687](https://github.com/gammasim/simtools/pull/1687))
- Add sim_telarry executable compiled with debug options to containers. Allows to generate additional output columns for e.g. sim_telarray ray tracing. ([#1715](https://github.com/gammasim/simtools/pull/1715))
- Add / update `nsb_spectrum` model parameter and calculate integrated NSB rate. ([#1718](https://github.com/gammasim/simtools/pull/1718))
- Add avx512f and sse4 vector optimization images for production images. ([#1741](https://github.com/gammasim/simtools/pull/1741))

### Maintenance

- Remove calculate trigger rate application and associated code. Replaced by simtools-derive-trigger-rate (see PR #1685). ([#1693](https://github.com/gammasim/simtools/pull/1693))
- Improve robustness of image building and downloading autoconf. ([#1722](https://github.com/gammasim/simtools/pull/1722))
- Improvement of CI-workflow efficiency and documentation. ([#1723](https://github.com/gammasim/simtools/pull/1723))
- Improve handling of secrets in CI workflows. ([#1728](https://github.com/gammasim/simtools/pull/1728))
- Add new field `production_table_name` to production table schema. ([#1756](https://github.com/gammasim/simtools/pull/1756))
- Remove Codecov from CI (covered by SonarQube). ([#1759](https://github.com/gammasim/simtools/pull/1759))


## [v0.19.0](https://github.com/gammasim/simtools/releases/tag/v0.19.0) - 2025-08-27

### Bugfixes

- Fix bug in reading list of array elements from file. Only layout names were used and the list was read not from file but from the model source. ([#1658](https://github.com/gammasim/simtools/pull/1658))
- Ensure that run numbers start at 1 for cases no offset if given (HT Condor job submission). ([#1686](https://github.com/gammasim/simtools/pull/1686))
- Fix array trigger writing for single telescope simulations. ([#1690](https://github.com/gammasim/simtools/pull/1690))
- Bugfix in shower core calculation in shower coordinates for reduced event data. ([#1703](https://github.com/gammasim/simtools/pull/1703))

### New Features

- Add additional plots for the derivation of CORSIKA limits. ([#1632](https://github.com/gammasim/simtools/pull/1632))
- Add a warning to derived corsika limit if they are close to the limits of the simulations. ([#1643](https://github.com/gammasim/simtools/pull/1643))
- Add an application that merges derived corsika simulation limits for each available grid point. ([#1649](https://github.com/gammasim/simtools/pull/1649))
- Add curvature radius to testeff command. User for calculation of NSB rates per pixel. ([#1651](https://github.com/gammasim/simtools/pull/1651))
- Allow to run applications in container environments using simtools-run-application. Introduce separate module (simtools-runner) and improve support for workflow running. ([#1657](https://github.com/gammasim/simtools/pull/1657))
- Add application to update, modify, and compare production tables.
  Improve documentation for simulation repository maintenance. ([#1660](https://github.com/gammasim/simtools/pull/1660))
- Add application to simulate calibration events (pedestals, dark pedestals, flasher). ([#1663](https://github.com/gammasim/simtools/pull/1663))
- Add functionality to simtools-validate-camera-efficiency to write out model parameter JSON with nsb_pixel_rate. ([#1665](https://github.com/gammasim/simtools/pull/1665))
- Add functionality to compare derived model parameters with model-source values to integration tests (examples for simtools-validate-camera-efficiency). ([#1666](https://github.com/gammasim/simtools/pull/1666))
- Add log file inspector for integration tests to fail tests when errors or runtime warnings are reported. ([#1674](https://github.com/gammasim/simtools/pull/1674))
- Add application to simulate flasher with the light emission package. ([#1676](https://github.com/gammasim/simtools/pull/1676))
- Add sim_telarray model files to output of each production run. This asserts reproducibility and simplifies debugging. ([#1689](https://github.com/gammasim/simtools/pull/1689))
- Add model-source indexes to improve lookup efficiency. ([#1691](https://github.com/gammasim/simtools/pull/1691))
- Add possibility to set random seed for random focal length settings in simtools-derive-mirror-rnda. ([#1702](https://github.com/gammasim/simtools/pull/1702))

### Maintenance

- Apply more consistent key-name convention with lower-case snake_make to application workflow configurations. ([#1636](https://github.com/gammasim/simtools/pull/1636))
- Clarify input data to derivation of CORSIKA limits with `simtools-production-derive-corsika-limit`. ([#1641](https://github.com/gammasim/simtools/pull/1641))
- Change metadata to lower-case snake make. More consistent usage of schema versions. ([#1645](https://github.com/gammasim/simtools/pull/1645))
- Add missing plotting configurations for tabular data. ([#1647](https://github.com/gammasim/simtools/pull/1647))
- Plots are now auto-generated alongside reports. ([#1653](https://github.com/gammasim/simtools/pull/1653))
- Refactoring of ASCII input io operations. ([#1667](https://github.com/gammasim/simtools/pull/1667))
- Add a generic writer for structured data for JSON and YAML format. ([#1668](https://github.com/gammasim/simtools/pull/1668))
- Simplification of legend_handlers class. ([#1670](https://github.com/gammasim/simtools/pull/1670))
- Change units of shower- and pointing directions in reduced event data from radians to degrees. ([#1672](https://github.com/gammasim/simtools/pull/1672))
- Generalization of reduced event-data histogram filling (moved from CORSIKA limits derivation modules to generic module). ([#1675](https://github.com/gammasim/simtools/pull/1675))
- Fix hadolint issue and using parameter expansion for replacement in Dockerfile. ([#1680](https://github.com/gammasim/simtools/pull/1680))
- Refactor PSF parameter optimization workflow and improve output. Added a flag to export best parameters as JSON files. ([#1681](https://github.com/gammasim/simtools/pull/1681))
- Revision of main repository readme file and removed duplications. ([#1684](https://github.com/gammasim/simtools/pull/1684))
- Remove model-source access from the unit test for the `docs_read_parameters` module. ([#1688](https://github.com/gammasim/simtools/pull/1688))
- Maintenance pass through integration test to remove duplicated tests and improve test efficiency. ([#1694](https://github.com/gammasim/simtools/pull/1694))
- Add new sonar configuration ([URL](https://sonar-ctao.zeuthen.desy.de/tutorials?id=gammasim_simtools_0d23837b-8b2d-4e54-9a98-2f1bde681f14)) ([#1695](https://github.com/gammasim/simtools/pull/1695))
- Improve code quality by addressing SonarQube reliability issues. ([#1697](https://github.com/gammasim/simtools/pull/1697))
- Unit tests will now fail in the CI for warnings. ([#1699](https://github.com/gammasim/simtools/pull/1699))
- Fix some security hotspots reported by SonarQube. ([#1700](https://github.com/gammasim/simtools/pull/1700))
- Improve robustness of Linter CI by caching pre-commit installation. ([#1704](https://github.com/gammasim/simtools/pull/1704))

### Simulation model

- Addition of FADC long-sum model parameters. ([#1659](https://github.com/gammasim/simtools/pull/1659))


## [v0.18.0](https://github.com/gammasim/simtools/tree/v0.18.0) - 2025-07-08

### Bugfixes

- Run documentation generation CI on release to obtain current version of docs. ([#1607](https://github.com/gammasim/simtools/pull/1607))
- Fix authentication errors in the local model-source setup script. ([#1610](https://github.com/gammasim/simtools/pull/1610))

### Documentation

- Reorganisation and improvement of the documentation in the GitHub pages. ([#1611](https://github.com/gammasim/simtools/pull/1611))

### New Features

- Use CTAO telescope names when writing out telescope list in reduced event data tables. ([#1616](https://github.com/gammasim/simtools/pull/1616))
- Allow CORSIKA limits to use layouts defined in simulation-model repository. ([#1619](https://github.com/gammasim/simtools/pull/1619))
- Add application / API to plot tabulated model parameters using default plotting configurations defined in model parameters schemas. ([#1628](https://github.com/gammasim/simtools/pull/1628))
- Allow to use current prod6 simulations for reduced event data generation. ([#1631](https://github.com/gammasim/simtools/pull/1631))
- Add common array elements ID. Add list with triggered common telescope IDs to reduced event data tables. ([#1637](https://github.com/gammasim/simtools/pull/1637))

### Maintenance

- Removed unused ‘critical’ log level. ([#1604](https://github.com/gammasim/simtools/pull/1604))
- Add JSON checker to pre-commit linter. ([#1615](https://github.com/gammasim/simtools/pull/1615))
- Update test files with proton simulations (simtel output) and add provenance information. ([#1617](https://github.com/gammasim/simtools/pull/1617))
- Improve linter CI to print file containing non-ascii characters. ([#1620](https://github.com/gammasim/simtools/pull/1620))
- Replace file lists `tests/resources/simtel_output_files.txt` used for testing by explicitly listing of files. ([#1629](https://github.com/gammasim/simtools/pull/1629))
- Add default plotting configuration for tabular data. Introduce consistent lower-cases for keys in plotting configuration schema. ([#1635](https://github.com/gammasim/simtools/pull/1635))


## [v0.17.0](https://github.com/gammasim/simtools/releases/tag/v0.17.0) - 2025-06-10

### Bugfixes

- Fix data type of 'dsum_threshold' parameter. ([#1557](https://github.com/gammasim/simtools/pull/1557))
- Add missing neutrons to eventio particle IDs. ([#1584](https://github.com/gammasim/simtools/pull/1584))
- Fix suffix for sim_telarray output files: no correctly `simtel.zst` (was `.zst` only) ([#1588](https://github.com/gammasim/simtools/pull/1588))

### Documentation

- Change documentation theme to pydata and add version switcher. ([#1560](https://github.com/gammasim/simtools/pull/1560))
- Update documentation on how to run jobs using HT Condor. ([#1563](https://github.com/gammasim/simtools/pull/1563))

### New Features

- Add pixel layout plotting. ([#1541](https://github.com/gammasim/simtools/pull/1541))
- Enable docker-image generation for vector-optimized CORSIKA 7.8. ([#1550](https://github.com/gammasim/simtools/pull/1550))
- Add the sequential option to simulations using multipipe. With this option the CORSIKA and sim_telarray instances run in sequential order as far as possible. This mode is useful particularly on the grid, where typically we request a single core per job. ([#1561](https://github.com/gammasim/simtools/pull/1561))
- Add reading and conversion of primary_id from sim_telarray output. ([#1570](https://github.com/gammasim/simtools/pull/1570))
- Update `simtools-generate-simtel-event-data` to use astropy tables. ([#1573](https://github.com/gammasim/simtools/pull/1573))
- Generalize table reading and writing. Add application to merge tables. ([#1580](https://github.com/gammasim/simtools/pull/1580))
- Write reduced event data file as part of the cleanup stage of the simtools-simulate-prod application. ([#1588](https://github.com/gammasim/simtools/pull/1588))
- Use patches for optimized CORSIKA from GitLab repository instead of cloud download. ([#1589](https://github.com/gammasim/simtools/pull/1589))
- New utility simtools-verify-simulation-model-production-tables to verify completeness of model parameter repository. ([#1592](https://github.com/gammasim/simtools/pull/1592))
- Add custom copilot instructions to support AI used by developers. ([#1594](https://github.com/gammasim/simtools/pull/1594))
- Add new application `simtools-submit-array-layouts` to submit new array-layouts definition and validate the telescopes listed. ([#1596](https://github.com/gammasim/simtools/pull/1596))
- Improve layout plotting; adding plotting of background layout. Add plotting of all layouts. ([#1597](https://github.com/gammasim/simtools/pull/1597))
- Improve printout for assertion error for testing. ([#1598](https://github.com/gammasim/simtools/pull/1598))
- Add production version and build options to sim_telarrary metadata. ([#1601](https://github.com/gammasim/simtools/pull/1601))

### Maintenance

- Add unit tests to increase coverage in interpolation handler. ([#1504](https://github.com/gammasim/simtools/pull/1504))
- Docker file improvements: linter application; bugfix in extra flags for optimized CORSIKA compilation. ([#1544](https://github.com/gammasim/simtools/pull/1544))
- Include stdout and stderr in error message of integration test. ([#1555](https://github.com/gammasim/simtools/pull/1555))
- Add pytest-retry package for 'flaky test'. ([#1558](https://github.com/gammasim/simtools/pull/1558))
- Reduce number of INFO log messages for published model parameters. ([#1559](https://github.com/gammasim/simtools/pull/1559))
- Replace the "run_number_start" argument with "run_number_offset" (clearer) and re-introduce the "run_number" argument to allow specifying a run number (to which the offset is added). ([#1562](https://github.com/gammasim/simtools/pull/1562))
- Use telescope position files for setup in illuminator application and set correct obs level. ([#1566](https://github.com/gammasim/simtools/pull/1566))
- Improve the names of the various simulation output files. They now follow the current convention in current productions, they contain a bit more information (e.g., the model version where it wasn't there before), and they are more consistent with each other. ([#1568](https://github.com/gammasim/simtools/pull/1568))
- Improved interface and interpolation routines to derive production configuration. This creates a pipeline for lookup table generation, production grid generation, creating a grid with limits, which is then further complemented by the production statistics per grid point. ([#1569](https://github.com/gammasim/simtools/pull/1569))
- Fix unit test to run with astropy 7.1 (and earlier versions) (see #1574). ([#1575](https://github.com/gammasim/simtools/pull/1575))
- Simplified Sonar setup by moving properties into GitHub workflow. ([#1578](https://github.com/gammasim/simtools/pull/1578))
- Introduce simplified Codecov configuration. ([#1579](https://github.com/gammasim/simtools/pull/1579))
- Copy the CORSIKA log in binary mode instead of text mode. ([#1582](https://github.com/gammasim/simtools/pull/1582))
- Protect against non-unicode characters in CORSIKA log file. ([#1583](https://github.com/gammasim/simtools/pull/1583))
- Remove obsolete code on submission systems in JobManager. ([#1586](https://github.com/gammasim/simtools/pull/1586))
- Change dummy trigger thresholds to easier-to-spot values. ([#1591](https://github.com/gammasim/simtools/pull/1591))
- Fix duplication of some sim_telarray test files in './tests/resources' and corresponding test fixtures. ([#1593](https://github.com/gammasim/simtools/pull/1593))


## [v0.16.0](https://github.com/gammasim/simtools/releases/tag/v0.16.0) - 2025-05-05

### Documentation

- Add a section on mocking to the developer documentation. ([#1516](https://github.com/gammasim/simtools/pull/1516))
- Improve model parameter description (schemas, versions) in documentation. ([#1524](https://github.com/gammasim/simtools/pull/1524))

### New Features

- Add grid generation production application to generate the grid points for Corsika simulations, with energy thresholds, viewcone and radius interpolation. ([#1482](https://github.com/gammasim/simtools/pull/1482))
- Add support for multiple versions and the multipipe functionality of sim_telarray ([#1496](https://github.com/gammasim/simtools/pull/1496))
- Add validation metadata written by sim_telarray with array model parameters. ([#1505](https://github.com/gammasim/simtools/pull/1505))
- Improve robustness of sim_telarray configuration by adding an invalid (dummy) telescope configuration. ([#1509](https://github.com/gammasim/simtools/pull/1509))
- Adding functionality for producing simulation configuration reports. ([#1510](https://github.com/gammasim/simtools/pull/1510))
- Add random seeds from file for instrument configuration. ([#1511](https://github.com/gammasim/simtools/pull/1511))
- Adapt Docker files and building workflows to CORSIKA 7.8000. ([#1512](https://github.com/gammasim/simtools/pull/1512))
- Add sim_telarray random seed for instrument configuration to metadata (and metadata tests). ([#1515](https://github.com/gammasim/simtools/pull/1515))
- Integration test with multipipe and support for packing all output files in grid productions. ([#1520](https://github.com/gammasim/simtools/pull/1520))
- Add versioning to model parameter schema files. Implement example for `corsika_starting_grammage`. ([#1523](https://github.com/gammasim/simtools/pull/1523))
- Added an application to produce calibration device reports. ([#1530](https://github.com/gammasim/simtools/pull/1530))
- Allow `corsika_starting_grammage` to be telescope-type dependent. ([#1539](https://github.com/gammasim/simtools/pull/1539))

### Maintenance

- Separate TelescopeModel and SiteModel for improved readability in `sim_telarray` configuration writer. ([#1489](https://github.com/gammasim/simtools/pull/1489))
- Fix licence definition in pyproject.toml to follow PEP 639. ([#1493](https://github.com/gammasim/simtools/pull/1493))
- Improve consistency of spelling of `sim_telarray`. ([#1494](https://github.com/gammasim/simtools/pull/1494))
- Remove test condition in simulator light emission and mock configuration file access. ([#1495](https://github.com/gammasim/simtools/pull/1495))
- Refactoring of event scaling application and moving most of the functionality into a new module. ([#1498](https://github.com/gammasim/simtools/pull/1498))
- Renaming of event scaling methods to production statistics derivation methods. ([#1502](https://github.com/gammasim/simtools/pull/1502))
- Improved naming and docstrings in simulation runners. ([#1519](https://github.com/gammasim/simtools/pull/1519))
- Remove duplication of reading yaml/JSON files in simtools.utils.general. ([#1522](https://github.com/gammasim/simtools/pull/1522))
- Remove duplication in `make_run_command` in `corsika_simtel_runner` and `simulator_array`. ([#1525](https://github.com/gammasim/simtools/pull/1525))
- Collect pyeventio related functions in new module `simtel_io_file_info`. ([#1531](https://github.com/gammasim/simtools/pull/1531))
- Add new field model_parameter_schema_version to model parameter test files. ([#1535](https://github.com/gammasim/simtools/pull/1535))

### Simulation model

- Change list of applicable array elements and class for `pedestal_events` model parameter. ([#1490](https://github.com/gammasim/simtools/pull/1490))


## [v0.15.0](https://github.com/gammasim/simtools/releases/tag/v0.15.0) - 2025-04-04

### Maintenance

- Skip testing of model-data publication for simpipe integration tests. ([#1488](https://github.com/gammasim/simtools/pull/1488))


## [v0.14.0](https://github.com/gammasim/simtools/releases/tag/v0.14.0) - 2025-04-03

### Bugfixes

- Fix integration tests publishing values / files to a sandbox model source. ([#1453](https://github.com/gammasim/simtools/pull/1453))
- Fix building of production images from branches other than `main`. ([#1467](https://github.com/gammasim/simtools/pull/1467))
- Add missing `parameter` definition in model parameter schema. ([#1470](https://github.com/gammasim/simtools/pull/1470))
- Primary degraded map is a parameter applied for all telescope types. ([#1475](https://github.com/gammasim/simtools/pull/1475))
- Fixes a bug in the selection of the triggered events by telescope IDs for the limits calculation. ([#1483](https://github.com/gammasim/simtools/pull/1483))
- Fix how integration tests are marked for use cases (used in SimPipe AIV). ([#1484](https://github.com/gammasim/simtools/pull/1484))

### New Features

- Added functionality to automate report generation for array elements and parameters. ([#1436](https://github.com/gammasim/simtools/pull/1436))
- Add full set of array pointings to reduced mc event data file if available in the mc header. ([#1439](https://github.com/gammasim/simtools/pull/1439))
- Add fitting of afterpulse spectrum to derive single pe application. ([#1446](https://github.com/gammasim/simtools/pull/1446))
- Run scheduled nightly integration and unit tests on the production model source. ([#1454](https://github.com/gammasim/simtools/pull/1454))
- Generalize extraction of MC event tree from sim_telarrary files; generic writer and reader. ([#1458](https://github.com/gammasim/simtools/pull/1458))
- Add functionality to generate reports for site-specific parameters. ([#1459](https://github.com/gammasim/simtools/pull/1459))
- Allow to skip integration tests for the production model source. ([#1460](https://github.com/gammasim/simtools/pull/1460))
- Add an application to print the versions of simtools, the model source, sim_telarray, and CORSIKA (`simtools-print-version`). ([#1461](https://github.com/gammasim/simtools/pull/1461))
- Use files to pass filepaths for simtel event data files and telescope IDs in corsika limits derivation tool. ([#1464](https://github.com/gammasim/simtools/pull/1464))
- Retrieve CTAO layout definitions. Merge with model parameter value and write to disk. ([#1465](https://github.com/gammasim/simtools/pull/1465))
- Add tests to ensure that published model table files follow Unicode. ([#1473](https://github.com/gammasim/simtools/pull/1473))
- Add writing of metadata into sim_telarray configuration files. ([#1474](https://github.com/gammasim/simtools/pull/1474))
- Update model parameter definitions to reflect those from most recent sim_telarray release. ([#1476](https://github.com/gammasim/simtools/pull/1476))

### Maintenance

- Remove Docker prod image generation; documentation update and improved workflow naming. ([#1447](https://github.com/gammasim/simtools/pull/1447))
- Change requirement of arguments in event scaling application and improve documentation. ([#1449](https://github.com/gammasim/simtools/pull/1449))
- Refactor light emission application and move logic to helper functions. ([#1450](https://github.com/gammasim/simtools/pull/1450))
- Use consistently numpy dtypes for model parameters. ([#1451](https://github.com/gammasim/simtools/pull/1451))
- Remove h5py dependency. ([#1456](https://github.com/gammasim/simtools/pull/1456))
- Store arrays in model parameters as arrays and not as strings. ([#1466](https://github.com/gammasim/simtools/pull/1466))


## [v0.13.0](https://github.com/gammasim/simtools/releases/tag/v0.13.0) - 2025-03-19

### Bugfixes

- Fix `null` values in YAML-style model parameter schema files. ([#1437](https://github.com/gammasim/simtools/pull/1437))

### New Features

- Improvements for single pe setting workflow including plotting and metadata handling. ([#1398](https://github.com/gammasim/simtools/pull/1398))
- Add an application that allows to extract array and shower data and to save them in hdf5 format for the later calculation of production configuration limits. ([#1402](https://github.com/gammasim/simtools/pull/1402))
- Add integration tests to production image generation. ([#1420](https://github.com/gammasim/simtools/pull/1420))
- Improve reading of single parameters and files from the model source. Add plotting of tabular data using `parameter_version`. ([#1426](https://github.com/gammasim/simtools/pull/1426))
- Improved plotting of tabular data; adding error bars and schema validation for plotting configuration. ([#1429](https://github.com/gammasim/simtools/pull/1429))
- Add function to get all model parameter data for all model versions. ([#1432](https://github.com/gammasim/simtools/pull/1432))

### Maintenance

- Run unit and integration tests on model-source setup in the local test environment. ([#1424](https://github.com/gammasim/simtools/pull/1424))
- Remove tests from pypi package. Remove obsolete `__init__.py` files. ([#1430](https://github.com/gammasim/simtools/pull/1430))
- Change base python version from 3.11 to 3.12. ([#1433](https://github.com/gammasim/simtools/pull/1433))
- Update exporting of sim_telarray model to simtools taking into account the updated file naming (included parameter versions). ([#1438](https://github.com/gammasim/simtools/pull/1438))
- Robust getting of username in metadata collector in case no user is defined on system level. ([#1442](https://github.com/gammasim/simtools/pull/1442))


## [v0.12.0](https://github.com/gammasim/simtools/releases/tag/v0.12.0) - 2025-03-11

### Bugfixes

- Bugfix in model-data publication string-to-list conversion. ([#1423](https://github.com/gammasim/simtools/pull/1423))
- Fix setting of model-source authentication through an environment variable. ([#1425](https://github.com/gammasim/simtools/pull/1425))


## [v0.11.0](https://github.com/gammasim/simtools/releases/tag/v0.11.0) - 2025-03-05

### Bugfixes

- Fix yamllint options in pre-commit (was essentially switched off). Fix syntax in many YAML files. ([#1404](https://github.com/gammasim/simtools/pull/1404))
- Fix date writing to ensure  RFC 3339-conform date format. ([#1411](https://github.com/gammasim/simtools/pull/1411))
- Fix reading of combined units from model parameter unit string. ([#1415](https://github.com/gammasim/simtools/pull/1415))

### New Features

- Adding two new applications for generating model parameter documentation reports for a given array element either for a given production, or across multiple productions. ([#1185](https://github.com/gammasim/simtools/pull/1185))
- Add building of optimized corsika binaries (e.g., avx2, avx512) and building of images for different corsika versions. ([#1355](https://github.com/gammasim/simtools/pull/1355))
- Add a simtool to derive limits for energy, viewcone and radius for a simulation. ([#1356](https://github.com/gammasim/simtools/pull/1356))
- Add generic `simtools-run-application` to run one or several simtools using a single configuration file. ([#1379](https://github.com/gammasim/simtools/pull/1379))
- Add reading of model collections from model parameter schemas. ([#1380](https://github.com/gammasim/simtools/pull/1380))
- Add module for simtools dependency management. Allows to retrieve e.g. sim_telarray and CORSIKA versions. ([#1383](https://github.com/gammasim/simtools/pull/1383))
- Expanded functionality of application configuration workflows based on the integration test configurations. ([#1389](https://github.com/gammasim/simtools/pull/1389))
- Set user in Docker images and add possibility to add user information from env/command line. ([#1400](https://github.com/gammasim/simtools/pull/1400))
- Allow to mark integration tests in their use case config with a corresponding CTAO use case or requirement ID. ([#1405](https://github.com/gammasim/simtools/pull/1405))
- Run check for changelog entry only on PRs ready for review. ([#1416](https://github.com/gammasim/simtools/pull/1416))

### Maintenance

- Maintenance in production configuration removing not needed flags and only use metric files. ([#1376](https://github.com/gammasim/simtools/pull/1376))
- Rename derive-limits application to production-derive-limits. ([#1378](https://github.com/gammasim/simtools/pull/1378))
- Add YAML file with build opts into CORSIKA/sim_telarray images. ([#1382](https://github.com/gammasim/simtools/pull/1382))
- Add unit tests for version.py. ([#1384](https://github.com/gammasim/simtools/pull/1384))
- Improve function naming and unit test coverage in `simtools.utils.names`. ([#1390](https://github.com/gammasim/simtools/pull/1390))
- Change checks for software updates from weekly to monthly. ([#1394](https://github.com/gammasim/simtools/pull/1394))
- Remove duplication in converting sim_telarray string-lists (values, units) to python lists. ([#1395](https://github.com/gammasim/simtools/pull/1395))
- Improve reading of design models; refactoring and improved docstrings for `simtools.utils.names`. ([#1396](https://github.com/gammasim/simtools/pull/1396))

### Simulation model

- Introduce MSTx-NectarCam and MSTx-FlashCam design models for MSTs (allow both sites). ([#1362](https://github.com/gammasim/simtools/pull/1362))


## [v0.10.0](https://github.com/gammasim/simtools/releases/tag/v0.10.0) - 2025-02-17

### Bugfixes

- Schema validation bugfixes. ([#1330](https://github.com/gammasim/simtools/pull/1330))

### New Features

- Add a simtool to derive (normalize) the single p.e. amplitude spectrum using the `sim_telarray` tool `norm_spe`. ([#1299](https://github.com/gammasim/simtools/pull/1299))
- Add validation of simtools-generated configuration files for sim_telarray with reference files. ([#1322](https://github.com/gammasim/simtools/pull/1322))
- Add schema for fake mirror list. ([#1338](https://github.com/gammasim/simtools/pull/1338))
- Add additional queries to db handler to retrieve model versions etc. ([#1349](https://github.com/gammasim/simtools/pull/1349))
- Add fixed model version for testing (instead of `LATEST`). ([#1365](https://github.com/gammasim/simtools/pull/1365))

### Maintenance

- Major restructering of model-source routines plus introduction of new simulation model. ([#1316](https://github.com/gammasim/simtools/pull/1316))
- Improve testing of results and allow comparison of lists of floats in json/YAML files. ([#1319](https://github.com/gammasim/simtools/pull/1319))
- Remove obsolete model-source sandboxes. ([#1336](https://github.com/gammasim/simtools/pull/1336))


## [v0.9.0](https://github.com/gammasim/simtools/tree/v0.9.0) - 2025-01-22

### Bugfixes

- Add correct handling of return codes from simulation software to prevent reports of success even though a job failed (`simulate_prod`) ([#1289](https://github.com/gammasim/simtools/pull/1289))
- Fix setting of activity:end time in the metadata collector. ([#1291](https://github.com/gammasim/simtools/pull/1291))

### New Features

- Add an application to plot tables from a file (from the file system or a model parameter file read from the model source). ([#1267](https://github.com/gammasim/simtools/pull/1267))
- Enhancements to file testing within integration tests. ([#1279](https://github.com/gammasim/simtools/pull/1279))
- Add a tool to prepare job submission with `simulate_prod` for a HTCondor system. ([#1290](https://github.com/gammasim/simtools/pull/1290))
- Remove functionality in `model_source_handler` to read from simulation model repository. ([#1306](https://github.com/gammasim/simtools/pull/1306))

### Maintenance

- Change dependency from ctapipe to ctapipe-base for ctapipe v0.23 ([#1247](https://github.com/gammasim/simtools/pull/1247))
- Remove pytest dependent from user installation. ([#1286](https://github.com/gammasim/simtools/pull/1286))


## [v0.8.2](https://github.com/gammasim/simtools/tree/v0.8.2) - 2024-12-03

### Maintenance

- Move simtools package layout to src-layout. ([#1264](https://github.com/gammasim/simtools/pull/1264))


## [v0.8.1](https://github.com/gammasim/simtools/tree/v0.8.1) - 2024-11-26

### Bugfixes

- Fix authentication and writing permits for deployment of simtools to pypi. ([#1256](https://github.com/gammasim/simtools/pull/1256))


## [v0.8.0](https://github.com/gammasim/simtools/tree/v0.8.0) - 2024-11-26

### API Changes

- Improve primary particle API and validate consistency of user input. ([#1127](https://github.com/gammasim/simtools/pull/1127))
- Refactor old style configuration of ray-tracing tools. ([#1142](https://github.com/gammasim/simtools/pull/1142))

### Bugfixes

- Fix triggering of telescopes in light emission package. ([#1128](https://github.com/gammasim/simtools/pull/1128))

### Documentation

- Add missing API documentation for several applications. ([#1194](https://github.com/gammasim/simtools/pull/1194))
- Add Towncrier for CHANGELOG generation for each release. ([#1236](https://github.com/gammasim/simtools/pull/1236))

### New Features

- Added application `submit_model_parameter_from_external.py to submit and validate a new model parameter to SimPipe. ([#1224](https://github.com/gammasim/simtools/issues/1224))
- Add simulation production configuration tool. ([#1244](https://github.com/gammasim/simtools/pull/1244))

### Maintenance

- Update build command for CORSIKA/sim\_telarray to prod6-sc. ([#1235](https://github.com/gammasim/simtools/pull/1235))
- Refactoring of integration test routines into `simtools.testing` modules. ([#1238](https://github.com/gammasim/simtools/pull/1238))

### Simulation model

- Move to strictly using semantic versions for models (remove e.g., 'prod5', 'prod6', 'Latest', 'Released'). ([#1123](https://github.com/gammasim/simtools/pull/1123))
- Add schema for correction of NSB spectrum to the telescope altitude. ([#1171](https://github.com/gammasim/simtools/pull/1171))
- Allow for class Telescope in model parameters. ([#1173](https://github.com/gammasim/simtools/pull/1173))


## [v0.7.0](https://github.com/gammasim/simtools/tree/v0.7.0) - 2024-11-12

### New Features

- Added application `calculate_trigger_rate` to derive the trigger rate for a given telescope type. ([#801](https://github.com/gammasim/simtools/pull/801))
- Added application `simulate_light_emission` to simulate the light emission from an artificial light source. ([#802](https://github.com/gammasim/simtools/pull/802))
