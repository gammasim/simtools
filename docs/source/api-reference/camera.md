(camera)=

# Camera

### camera_efficiency

The `camera_efficiency` module calculates telescope throughput and NSB rates from validated model
tables. A {ref}`TelescopeModel <telescope-model>` and a few physical parameters (zenith angle,
etc.) are required inputs.

```{eval-rst}
.. automodule:: camera.camera_efficiency
   :members:
```

### camera_efficiency_calculator

```{eval-rst}
.. automodule:: simtools.camera.camera_efficiency_calculator
   :members:
```

### camera_efficiency_workflow

```{eval-rst}
.. automodule:: simtools.camera.camera_efficiency_workflow
   :members:
```

## Single photon-electron spectral analysis

### single_photon_electron_spectrum

```{eval-rst}
.. automodule:: camera.single_photon_electron_spectrum
   :members:
```

## Trace analysis

### trace_analysis

```{eval-rst}
.. automodule:: camera.trace_analysis
   :members:
```

## waveform_metrics

```{eval-rst}
.. automodule:: simtools.camera.waveform_metrics
   :members:
```

## event_images

```{eval-rst}
.. automodule:: simtools.camera.event_images
   :members:
```

## Obdeect camera configuration export

`simtools.camera.backends.obdeect.model` exports the resolved camera model parameters of one telescope to the obdeect camera configuration (schema `obdeect.camera.model`, version 0.1.0, documented in `obdeect/docs/camera/model.md`). The mapping below records the sim_telarray references and the assumptions that are not yet confirmed.

The output follows `obdeect/docs/camera/model.md` (schema `obdeect.camera.model`,
version 0.1.0). Input is the `parameters` mapping of one telescope (name, value, unit,
instrument, parameter_version). Tables are read through a `read_table(parameter_data)`
callable. Every mapped parameter is required unless a sim_telarray default is listed in
`_SIM_TELARRAY_DEFAULTS`; an absent setting that the schema does not default is an error.

Settings that the schema cannot represent are checked and raise when active. A setting absent
from the model takes its sim_telarray default for this check and, when it is used, is recorded
in `provenance["parameters"]` with `source` "sim_telarray default". `ignore_unsupported`
drops named active settings on explicit request; they are listed in `provenance["ignored"]`.

Mapping assumptions that could not be confirmed against sim_telarray are marked NOT
confirmed. They are decisions to review, not verified physics statements.


### Pixels

- Positions from `camera_pixel_layout` `x_cm`/`y_cm` (cm to m). `z_offset_cm` maps
  to `z`. sim_telarray implies pixel z from the camera curvature and provides only the
  projected x, y (`sim_telarray/doc_src/sim_hessarray.tex`), so z = 0 is written for
  pixels on the focal surface. The layouts of all five telescopes, including SSTS-design,
  have `z_offset_cm` = 0 for every pixel. On a curved focal surface (more than one
  `focal_surface_parameters` entry) with `pixels_parallel` 2, each module is tilted as a
  unit (`module_tilt` of `backends.obdeect.model_geometry`, as sim_imaging.c
  camera_setup_inclined_pixels): the normal slope of a module is -h'(r) x / r, -h'(r) y / r
  at the module centre, and the pixel height is the module mean of h(r) minus h(0).
- `normal_x`/`normal_y` give the unit normal `nz = sqrt(1 - nx^2 - ny^2)`. The layouts
  have normal (0, 0) for every pixel, so the normal is the z axis unless the module tilt
  applies. With the module tilt the camera filter angle is `pixel_normal`.
- Positions and normals are rotated by `camera_rotate` (counter-clockwise, file frame to
  camera frame) with `simtools.utils.geometry.rotate`. A pixel at file position F is
  centred at R(+camera_rotate) F. sim_telarray applies the same rotation to pixel positions
  (`common/sim_config.c:3032-3033`, `xcpix = x cos - y sin`, `ycpix = x sin + y cos`
  with the `Rotate` value read at `common/sim_imaging.c:6556`). A photon at camera-frame
  point P is read by the pixel whose file position is R(-camera_rotate) P (checked with
  single-point sim_telarray runs). No observer offset is applied.
- `pixel_rotation` = shape base angle + camera_rotate (counter-clockwise, as all pixel
  shapes are rotated). Shape codes (`funnel_shape`, `common/sim_imaging.c:6333`,
  `6530`): 1 hexagon with flat sides towards +-x (vertices on the y axis) = 30 deg base,
  2 square 0 deg, 3 hexagon with flat sides towards +-y (vertices on the x axis) = 0 deg
  base (`common/sim_imaging.c:7657-7676`). Code 0 (circle) is rejected.
- `pixel_size` = `funnel_diameter_cm` of the pixel type (flat-to-flat hexagon width). NOT
  confirmed against the sim_telarray meaning of funnel_diameter.
- All pixel types referenced by the layout must share one shape and size.
- `time_offset` = 0 (nominal). sim_telarray's per-pixel transit delay excludes the nominal
  transit time: `delay = (T - T1)(1/sqrt(v) - 1)` (`sim_signal.c:906-933`), so only the
  voltage-induced deviation is added. The deviation comes from `voltage` in `variations`
  (`pm_transit_time` is used there only). Native absolute times then match sim_telarray pulse
  placement (`atimes - t0 + transit_delay`, `sim_signal.c:1850`) up to sim_telarray's event
  time origin `t0` (`sim_telarray.c:3588`), a frame convention rather than a model value.
- `qe_scale`/`gain_scale` = layout
  `relative_qe`/`relative_gain`.
- `nsb_rate` (GHz) = sim_telarray's nightsky rate before `qe_rel`, collection efficiency and
  the zenith auto-scale (sim_config.c:6004-6008, 6016): `nsb_pixel_rate` x
  `mirror_degraded_reflection` x `secondary_mirror_degraded_reflection` x
  `camera_degraded_efficiency` x `nsb_scaling_factor` x off-axis factor x enable flag (0 for
  off pixels, sim_config.c:5994). Off-axis: function 0 is 1; function 1 is
  1 / (1 + p1 (r/p2)^p3), raised to p4 if p4 != 0, r and p2 in cm (sim_config.c:5969-5984).
- Zenith auto-scale: applied by obdeect at run time, not in `nsb_rate`. See
  `electronics.nsb_autoscale_airmass` below.
- `module`/`id` = layout `module`/`pixel_id`. `enabled` = layout `enabled`.


### Detection

- `quantum_efficiency` = `efficiency` over `wavelength` (nm).
- `filter` = `camera_filter`: angle-independent, or the 2-D q(wavelength, angle) with
  `filter_angle` "camera_axis". `quantum_efficiency` is raw (sim: QE x cover, q / cover per
  photon, so the net weight is QE x q).
- `light_guide` = the table named by the pixel type `lightguide_angle_parameter`.
- `collection_efficiency` = `pm_collection_efficiency`. NOT confirmed.


### Optics

- `optics` = `focal_length` (cm to m) and `effective_focal_length` (first entry, cm to m).
  The effective focal length is written as 0 (unknown) when it lies outside 0.9 to 1.25 times the
  focal length, as sim_telarray resets it (sim_config.c:4926-4927). See backends.obdeect.model_optics.


### SPE

- `amplitude_pdf` = `pm_photoelectron_spectrum` `response` over `amplitude`,
  assumed normalised in the native sense. NOT confirmed. Raw columns, no trimming.
- `amplitude_pdf_nsb` = `response_with_ap` over `amplitude` (prompt plus afterpulses, the
  reference for NSB photoelectrons); same conventions as `amplitude_pdf`. Omitted when the
  table has no `response_with_ap` column.
- `time_jitter` = `transit_time_jitter` (ns).


### Electronics

- `sampling_rate` = `fadc_mhz` / 1000 (GHz). `n_samples` = `fadc_sum_bins`.
  `readout_offset` = -`fadc_sum_offset` / `sampling_rate` (ns).
- `fadc_ac_coupled` = `fadc_ac_coupled`; `disc_ac_coupled` = `disc_ac_coupled`.
  Both are required: the sim_telarray default is coupled (`hess/cta_defaults.h`), and the
  schema default is decoupled, so an absent key is not mapped.
- `photon_delay` = `photon_delay` (ns, design model; sim_telarray PHOTON_DELAY, default 0
  at `cta_defaults.h:217`). sim_telarray adds it to the FADC delay of each event
  (`fadc_delay`), so the light sits photon_delay later in the trace.
- `analog_step`, `trace_start`, `trace_length` are keyword arguments (simulation
  settings with no model counterpart). sim_telarray's trace starts at the event time origin
  t0, so `trace_start` is 0 for the exporter. `trace_length` x `sampling_rate` must be a
  whole number of FADC bins (`fadc_bins`); otherwise the export raises.
- `nsb_autoscale_airmass` = `nsb_autoscale_airmass` (a, e) of the telescope, that is the
  telescope's design model unless the telescope overrides it. The zenith auto-scale is
  X = (1 - 0.96 sin^2 z)^-0.5 with z the zenith angle, and the NSB scale is
  ((1 - a) + a X) exp(-e (X - 1)). sim_telarray applies it only when `nsb_scaling_factor` is
  exactly 1 and a != 0 (sim_config.c:4036-4040, 5933-5938). It is a telescope value in simtools
  (instrument class Camera); the global block of a sim_telarray configuration is the default
  for all telescopes and a telescope block overrides it (sim_config.c:3718-4111), so the
  telescope value is the one applied. A manual `nsb_scaling_factor` other than 1 is already in
  `nsb_rate`, so [0, 0] (auto-scale off) is written then. Absent: sim_telarray default
  [0, 0.15] (`cta_defaults.h:400`, inactive).
- Precedence of the NSB settings in the exporter driver: telescope production override, then
  the design model, then the site (`nsb_scaling_factor`, `nsb_sky_map` of OBS-North or
  OBS-South), then the sim_telarray default. `export_camera_model` reads the merged
  parameters; the site values are merged by the caller.
- Gains: high gain from `fadc_*`, low gain from `fadc_lg_*` when `num_gains` is 2
  (1 gives the high gain only). A negative `fadc_lg_max_signal` takes `fadc_max_signal`
  (`sim_config.c:5298-5299`). `pulse_shape` comes from the `fadc_pulse_shape` table,
  normalised to a peak of 1. NOT confirmed as the single-photoelectron template.
- `trigger_path_offset` = -`disc_start` / `sampling_rate` (ns) for the discriminator
  kinds (`sim_signal.c:1479`, `sim_config.c:5260-5268`). Not written for digital sums,
  which take `disc_start` = 0 only.
- The discriminator window must not exceed the trace: `disc_bins` > `fadc_bins` raises for
  the discriminator kinds (sim_telarray widens its window to `fadc_bins` otherwise,
  `sim_config.c:5240-5243`).
- `pixel_current` (all kinds): `limit_ua` = `trigger_current_limit` (uA);
  `pm_gain` = `pm_average_gain` x `adjust_gain` (sim `ref_pm_gain`,
  `sim_config.c:5927`); `spe_norm` = the mean amplitude that sim_telarray achieves from
  the prompt single-p.e. table (see `achieved_spe_norm`); `elementary_charge_c` =
  1.609e-19 (`sim_signal.c:889-890`, written as the constant in `provenance`).


### Trigger

- `min_photons` and `min_photoelectrons` = the model parameters of the same names (design
  model or telescope override; sim_telarray default -1 off). Written as 0 (off) when <= 0
  (`minimum_count`; sim_telarray `sim_telarray.c:2646`, `:3356`). Absent from the design
  JSON files of 7.0.0; their values come from `configuration_sim_telarray` in the exporter.
- `kind` from `default_trigger` and the group `kind`; both must agree.
- `groups` from `camera_trigger_groups` (`group_order`) and `camera_trigger_members`
  (`member_order`). Rows of one member (same `member_order`) are ordered by `pixel_order`;
  the first row is the member pixel (the sim_telarray word `head`), and the other rows are
  its pre-summed pixels (`presum_from`, sim_telarray `head[a,b]`, the layout written by
  `simtel_file_writer`). Pre-summation: majority and digital sum only (analog sum raises). A
  required digital-sum member raises (sim accepts `+` only for majority).
  Multiplicity: `trigger_pixels` when `use_default_multiplicity`, else the group
  `multiplicity`.
- `time_step` = 1 / (sampling_rate * DISC_BITS_PER_BIN) for analog sum and majority,
  DISC_BITS_PER_BIN = 4 (sim_telarray `common/mc_aux.h`, `DISC_BITS_4`); 1 / sampling_rate
  for digital sum. It is derived, not a keyword.
- `delay` = minus `trigger_delay_compensation` of the kind: index 0 for majority
  (`sim_signal.c:3424-3425`), index 1 for analog sum (`sim_signal.c:3503-3504`), index 2
  for digital sum (`sim_signal.c:3676`). The sim_telarray group time is `t - compensation`,
  the obdeect group time `t + delay`.
- Analog sum: `pulse_shape` = `discriminator_pulse_shape` (peak 1), `amplitude` =
  `discriminator_amplitude`, `threshold` = `asum_threshold` (mV), `clipping` =
  `asum_clipping` (mV), `asum_offset` = `asum_offset` (ns), `asum_shape` empty (delta,
  as sim_telarray with `asum_shaping` none). A non-none `asum_shaping` raises
  (needs convolution). `gate_length` = |`discriminator_gate_length`|,
  `hysteresis` = `discriminator_hysteresis` (kept for the schema; the analog path does not
  use them).
- Majority: `threshold` = `discriminator_threshold` (mV), `threshold_scale` =
  `discriminator_scale_threshold`, `pulse_shape`, `amplitude` as analog,
  `gate_length` = |`discriminator_gate_length`|, `gate_strict` = (value < 0),
  `time_over_threshold` = `discriminator_time_over_threshold`, `sigsum_over_threshold` =
  `discriminator_sigsum_over_threshold`, `hysteresis`, `output_amplitude` =
  `discriminator_output_amplitude`, `output_rise_time`/`output_fall_time` =
  `discriminator_rise_time`/`discriminator_fall_time`, `min_time` =
  `teltrig_min_time`, `min_sigsum` = `teltrig_min_sigsum`. `multiplicity_offset` =
  `multiplicity_offset` when the parameter is present (schema default -0.5 otherwise).
  `clipping` = 0: sim_telarray clips neither the discriminator nor the majority group
  (clipping only in `sim_signal.c:2612` for analog and `:2681` for digital sums).
- Digital sum (sim_telarray DSUM_*, `sim_signal.c:2638-2796`, `3562-3733`):
  `threshold` = `dsum_threshold` (counts, integer); the group fires on a sum strictly above
  the threshold (`sim_signal.c:3667`). `clipping` = `dsum_clipping` (counts, after
  shaping and prescale). `dsum_pre_clipping` = `dsum_pre_clipping`. `dsum_pedsub` =
  `dsum_pedsub`. `dsum_shape` = the taps of `dsum_shaping` and `dsum_shape_offset` =
  the integer centre of gravity that sim_telarray `read_shape` computes for 1-sample steps
  (`sim_signal.c:4460-4540`); both must be integers (raises otherwise). A shape table with
  `dsum_shaping_renormalize` raises. `dsum_offset` = `dsum_offset` (ns, shape offset
  `(int)(dsum_offset x sampling_rate)` samples). `dsum_ignore_below`, `dsum_zero_clip`,
  `dsum_presum_shift`, `dsum_presum_max` (0 when sim_telarray's 16777215 or a value <= 0,
  both meaning no limit). `dsum_prescale` = [`dsum_prescale`] (equal entries written as
  [1, 1], which sim_telarray does not apply). `delay` = -`trigger_delay_compensation`
  index 2; `gate_length` and `hysteresis` are 0. `pulse_shape` and `amplitude` are
  omitted.


### Variations (always written; zero = no variation)

- `qe_relative_sigma` = `qe_variation`; `gain_relative_sigma` = `gain_variation`;
  `voltage_relative_sigma` = `pm_voltage_variation`.
- `voltage`: `transit_time` = `pm_transit_time[0]`, `transit_time_first_dynode` =
  `pm_transit_time[1]`, `first_dynode_fraction` = `[2] / [3]` (`[2]` when `[3]` is
  0), `gain_index` = `pm_gain_index` (`sim_config.c:6080-6081`).
- Per gain, high gain first: `sensitivity_relative_sigma` = `fadc_var_sensitivity` and
  `fadc_lg_var_sensitivity`; `pedestal_sigma` = `fadc_var_pedestal` and
  `fadc_lg_var_pedestal`; `pedestal_event_sigma` = `fadc_sysvar_pedestal` and
  `fadc_lg_sysvar_pedestal`. A negative low-gain value means "same as high gain"
  (`sim_signal.c:779-789`, `sim_config.c:5913`).
- `sensitivity_shared_between_gains` = true when sim_telarray uses one sensitivity draw for
  both gains: `fadc_lg_sensitivity` < 0 and `fadc_lg_var_sensitivity` < 0, or
  `fadc_lg_var_sensitivity` = -2 with `fadc_lg_sensitivity` equal to `fadc_sensitivity`
  (`sim_signal.c:783-785`). The low-gain sigma then equals the high-gain sigma.
- A low-gain sensitivity mean that is positive and differs from `fadc_sensitivity` raises
  (not represented; the obdeect camera configuration has no low-gain sensitivity mean).
- `discriminator_threshold_sigma` = `discriminator_var_threshold` x
  `discriminator_scale_threshold`; `discriminator_gate_length_sigma` =
  `discriminator_var_gate_length`; `discriminator_time_over_threshold_sigma` =
  `discriminator_var_time_over_threshold`. They act on the majority discriminators only.
- `transit_time_sigma` = `transit_time_random`; `flatfielding` = `flatfielding`.
- `transit_time_error` = `transit_time_error` when positive (Gaussian, sim_signal.c:906-946);
  negative values other than -1 are ignored by sim_telarray and written as 0. The special value
  -1 (uniform within one FADC bin) raises.
- `transit_time_compensate_step` = `transit_time_compensate_step` when positive, else 0;
  `transit_time_compensate_error` = `transit_time_compensate_error` (sim_signal.c:942-945).
- `discriminator_output_var_percent` = `discriminator_output_var_percent` (percent;
  sim_signal.c:882).


### Unsupported active settings (raise unless named in `ignore_unsupported`)

- All kinds: `fadc_long_event_threshold`, `fadc_long_sum_bins`, `fadc_long_sum_offset`,
  `fadc_per_channel` > 1, `hg_lg_variation`, `transit_time_calib_error` (sim_telarray
  applies it to the calibration times only, which are not represented),
  `discriminator_var_sigsum_over_threshold`,
  `pixeltrg_time_step` > 0 (pixel trigger times), `transit_time_error` = -1 (uniform error),
  a low-gain sensitivity mean that differs from the high-gain one (see above), and a
  `camera_trigger_presum`: pixels pre-summed in an analog-sum group (sim_telarray has no analog
  pre-summation; when ignored, only the member pixel is kept).
- Analog sum: `asum_shaping` other than none.
- All kinds: `nsb_sky_map` other than `none` (sim_config.c:3020-3051); ignored means factor 1.
- Digital sum: `disc_start` != 0 (the digital sum uses the FADC samples directly) and
  `dsum_shaping_renormalize` true.
- Settings absent from the model take their sim_telarray default for the check (see
  `_SIM_TELARRAY_DEFAULTS`); `ignore_unsupported` may name only active settings.


### Provenance

- Each used parameter is recorded with `instrument`, `parameter_version`, `unit` and
  a SHA-256 of its JSON-serialised value. For tables the digest covers the column contents
  as read through `read_table`, not the file bytes.
- A sim_telarray default that is used is recorded as `source` "sim_telarray default",
  `ref` (`cta_defaults.h:LINE`, the entry in `hess/cta_defaults.h`) and `value`.
- `detection.camera_transmission`: the parameter value (default 1); the camera applies it
  unless the efficiency status says it is applied upstream (docs/camera/model.md).
  The simulation constant of the pixel current is recorded as `source`
  "sim_telarray constant" with its `ref` (`sim_signal.c`).


## Camera-model backends

The camera-model export is selected by backend name through the simulation software catalog
(``camera_model_backend``). Callers use the request type and the contract; backend modules are
loaded by name.

```{eval-rst}
.. automodule:: simtools.camera.backends.interface
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.sim_telarray
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.backend
   :members:
```

### obdeect camera model

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model_spe
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model_geometry
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.model_optics
   :members:
```

```{eval-rst}
.. automodule:: simtools.camera.backends.obdeect.array_trigger
   :members:
```
