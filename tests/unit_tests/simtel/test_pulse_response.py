"""Tests for pulse-response tables and flasher scans."""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.table import Table

from simtools.simtel import pulse_response

TELESCOPE = "LSTN-01"
RESPONSE = "response"
AMPLITUDE = "amplitude"
INTENSITY = "intensity"
SCAN_FILE = "scan.simtel"
PEAK = "peak_adc"
ADC_SUM = "adc_sum"
SAMPLING_RATE = "telescope.camera.signal_chain.sampling_rate"
TIMING = "telescope.camera.photodetector.transit_time_variation"
SIGNAL_CHAIN = "telescope.camera.signal_chain"
_CAPTURED_FIGURES = []


def _capture_figure(figure):
    """Keep figures for checking their labels after PDF export."""
    _CAPTURED_FIGURES.append(figure)


def _unified_rows():
    """Return single-photoelectron and intensity-dependent template rows for both gains."""
    rows = []
    for gain in pulse_response.GAINS:
        rows.extend(
            {
                "template_kind": "single_pe",
                "gain": gain,
                INTENSITY: 1.0,
                "time": time,
                AMPLITUDE: amplitude,
            }
            for time, amplitude in zip(
                [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 0.0, 0.0], strict=True
            )
        )
        for intensity, amplitudes in (
            (10.0, [0.0, 0.0, 10.0, 0.0, 0.0]),
            (20.0, [0.0, 5.0, 15.0, 5.0, 0.0]),
        ):
            rows.extend(
                {
                    "template_kind": "intensity_dependent",
                    "gain": gain,
                    INTENSITY: intensity,
                    "time": time,
                    AMPLITUDE: amplitude,
                }
                for time, amplitude in zip([0.0, 1.0, 2.0, 3.0, 4.0], amplitudes, strict=True)
            )
    return rows


class _InMemoryTelescopeModel:
    """Dict-backed stand-in for a telescope model with the values set by ``override``.

    Parameter tables are read from the ECSV files referenced by the stored values.
    """

    def __init__(self):
        self._values = {}
        self.bundles = {"instrument": self}

    def set_value(self, path, value):
        self._values[path] = value

    def override(self, path, value):
        self._values[path] = value

    def value(self, path):
        return self._values[path]

    def quantity(self, path, field=None):
        node = self.value(path)
        if field:
            node = node[field]
        return u.Quantity(node["value"], node["unit"])

    def table(self, path, field="table"):
        return Table.read(self.value(path)[field], format="ascii.ecsv")


@pytest.fixture
def telescope_model_mst():
    """In-memory telescope model; the pulse-response inputs are set by the tests."""
    return _InMemoryTelescopeModel()


def _write_pulse_shape(model, directory, table):
    """Write a pulse-shape table to the directory and reference it from the model."""
    path = directory / "fadc_pulse_shape.ecsv"
    Table(table).write(path, format="ascii.ecsv", overwrite=True)
    # The descriptor rejects absolute table paths in override(); the bundle accepts them.
    model.bundles["instrument"].set_value(f"{SIGNAL_CHAIN}.pulse_shape", {"table": str(path)})


def _override_signal_chain(model, *, high_gain_sampling_rate=1.0, low_gain_maximum=None):
    """Set the digitiser, timing and signal chain of the model to the test values (in memory)."""
    model.override(SAMPLING_RATE, {"value": high_gain_sampling_rate, "unit": "GHz"})
    model.override(
        TIMING,
        {
            "photoelectron_jitter": {"value": 0.0, "unit": "ns"},
            "event_jitter": {"value": 0.0, "unit": "ns"},
            "pixel_offset": {"value": 0.0, "unit": "ns"},
            "calibration_uncertainty": {"value": 0.0, "unit": "ns"},
        },
    )
    model.override(
        f"{SIGNAL_CHAIN}.single_photoelectron_amplitude",
        {
            "channels": {
                "high_gain": {"value": 2.0, "unit": "count"},
                "low_gain": {"value": 1.0, "unit": "count"},
            }
        },
    )
    model.override(
        f"{SIGNAL_CHAIN}.sensitivity",
        {"channels": {"high_gain": {"value": 1.0, "unit": "ct / mV"}}},
    )
    model.override(
        f"{SIGNAL_CHAIN}.pedestal",
        {"channels": {"high_gain": {"nominal": {"value": 10.0, "unit": "count"}}}, "per": "sample"},
    )
    saturation = {"high_gain": {"value": 100, "unit": "count"}}
    if low_gain_maximum is not None:
        saturation["low_gain"] = {"value": low_gain_maximum, "unit": "count"}
    model.override(f"{SIGNAL_CHAIN}.saturation", {"channels": saturation})


@pytest.fixture
def pulse_model(telescope_model_mst, tmp_test_directory):
    """MST model with the unified test pulse shape and signal chain values."""
    _override_signal_chain(telescope_model_mst)
    _write_pulse_shape(telescope_model_mst, tmp_test_directory, Table(rows=_unified_rows()))
    return telescope_model_mst


def test_template_scaling_interpolation_and_holding(pulse_model):
    table, waves = pulse_response.template_responses(pulse_model, [5, 10, 15, 20, 30])
    selected = table[(table["gain"] == "HG") & (table[RESPONSE] == "nonlinear")]
    assert selected[PEAK].tolist() == pytest.approx([10, 20, 25, 30, 30])
    assert selected[ADC_SUM].tolist() == pytest.approx([10, 20, 35, 50, 50])
    assert selected["above_table"].tolist() == [False, False, False, False, True]
    assert len(waves) == 20


def test_unsorted_reference_samples(pulse_model, tmp_test_directory):
    expected, _ = pulse_response.template_responses(pulse_model, [5])
    _write_pulse_shape(pulse_model, tmp_test_directory, Table(rows=_unified_rows()[::-1]))
    actual, _ = pulse_response.template_responses(pulse_model, [5])
    assert actual[PEAK].tolist() == pytest.approx(expected[PEAK].tolist())
    assert actual[ADC_SUM].tolist() == pytest.approx(expected[ADC_SUM].tolist())


def test_first_response_level_uses_table(pulse_model, tmp_test_directory):
    rows = _unified_rows()
    for row in rows:
        if row["template_kind"] == "intensity_dependent" and row[INTENSITY] == 10:
            row[AMPLITUDE] *= 0.8
    _write_pulse_shape(pulse_model, tmp_test_directory, Table(rows=rows))
    result, _ = pulse_response.template_responses(pulse_model, [9, 10, 10.001])
    hg = result[(result["gain"] == "HG") & (result[RESPONSE] == "nonlinear")]
    assert hg[PEAK].tolist() == pytest.approx([18, 16, 16.0014])


@pytest.mark.parametrize("low_gain", [True, False])
def test_template_response_scan_with_linear_table(pulse_model, tmp_test_directory, low_gain):
    data = {"time": [0, 1, 2, 3, 4], AMPLITUDE: [0, 0, 1, 0, 0]}
    if low_gain:
        data["amplitude_low_gain"] = [0, 1, 1, 0, 0]
    _write_pulse_shape(pulse_model, tmp_test_directory, Table(data))
    table, waves = pulse_response.template_responses(pulse_model, [5, 10])
    assert set(table[RESPONSE]) == {"linear_clipped"}
    assert len(table) == len(waves) == 4
    assert table[PEAK].tolist() == pytest.approx([10, 20, 5, 10])
    assert table[ADC_SUM][-1] == pytest.approx(20 if low_gain else 10)


def test_template_clipping(pulse_model):
    table, _ = pulse_response.template_responses(pulse_model, [100])
    linear = table[(table["gain"] == "HG") & (table[RESPONSE] == "linear_clipped")]
    assert linear[PEAK][0] == pytest.approx(90)


@pytest.mark.parametrize(("maximum", "expected"), [(40, 30), (None, 90)])
def test_low_gain_clipping_uses_its_own_maximum(
    telescope_model_mst, tmp_test_directory, maximum, expected
):
    _override_signal_chain(telescope_model_mst, low_gain_maximum=maximum)
    _write_pulse_shape(telescope_model_mst, tmp_test_directory, Table(rows=_unified_rows()))
    table, _ = pulse_response.template_responses(telescope_model_mst, [100])
    linear = table[(table["gain"] == "LG") & (table[RESPONSE] == "linear_clipped")]
    assert linear[PEAK][0] == pytest.approx(expected)


def test_template_responses_reads_unified_reference_and_gain_templates(
    pulse_model, tmp_test_directory
):
    rows = []
    for gain in ("HG", "LG"):
        rows.extend(
            {
                "template_kind": "single_pe",
                "gain": gain,
                INTENSITY: 1.0,
                "time": time,
                AMPLITUDE: amplitude,
            }
            for time, amplitude in zip([0, 1, 2, 3, 4], [0, 0, 1, 0, 0], strict=True)
        )
        for intensity, pulse in ((10, [0, 0, 10, 0, 0]), (20, [0, 0, 20, 0, 0])):
            rows.extend(
                {
                    "template_kind": "intensity_dependent",
                    "gain": gain,
                    INTENSITY: intensity,
                    "time": time,
                    AMPLITUDE: amplitude,
                }
                for time, amplitude in zip([0, 1, 2, 3, 4], pulse, strict=True)
            )
    _write_pulse_shape(pulse_model, tmp_test_directory, Table(rows=rows))
    table, _ = pulse_response.template_responses(pulse_model, [10])
    assert table[table["response"] == "nonlinear"][PEAK].tolist() == pytest.approx([20, 10])


def test_invalid_intensities(pulse_model):
    with pytest.raises(ValueError, match="illumination"):
        pulse_response.template_responses(pulse_model, [-1])


def test_scan_reads_both_gains_and_pedestals():
    event = {
        "event_id": 1,
        "telescope_events": {1: {"adc_samples": np.array([[[10, 12, 10]], [[20, 21, 20]]])}},
        "camera_monitorings": {1: {"pedestal": [[20], [40]], "n_ped_slices": 2}},
    }

    class FakeStream:
        telescope_descriptions = {1: {"pixel_settings": {"time_slice": 1}}}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def __iter__(self):
            return iter([event])

    parsed = list(
        pulse_response._read_scan_file(
            SCAN_FILE,
            TELESCOPE,
            [0],
            np.asarray([100]),
            np.asarray([0]),
            {pulse_response.WIDTH_FRACTION: 0.95, pulse_response.THRESHOLD_ADC: None},
            None,
            stream_factory=lambda *_args, **_kwargs: FakeStream(),
            mapping_reader=lambda _file: {1: TELESCOPE},
        )
    )
    rows = [item[0] for item in parsed]
    assert [row[PEAK] for row in rows] == pytest.approx([2, 1])
    assert [row[ADC_SUM] for row in rows] == pytest.approx([2, 1])
    assert len(parsed) == 2
    with pytest.raises(ValueError, match="count"):
        list(
            pulse_response._read_scan_file(
                SCAN_FILE,
                TELESCOPE,
                [0],
                np.asarray([100]),
                np.asarray([0, 0]),
                {pulse_response.WIDTH_FRACTION: 0.95, pulse_response.THRESHOLD_ADC: None},
                None,
                stream_factory=lambda *_args, **_kwargs: FakeStream(),
                mapping_reader=lambda _file: {1: TELESCOPE},
            )
        )

    partial = list(
        pulse_response._read_scan_file(
            SCAN_FILE,
            TELESCOPE,
            [0],
            np.asarray([100]),
            np.asarray([0, 0]),
            {pulse_response.WIDTH_FRACTION: 0.95, pulse_response.THRESHOLD_ADC: None},
            None,
            stream_factory=lambda *_args, **_kwargs: FakeStream(),
            mapping_reader=lambda _file: {1: TELESCOPE},
            allow_incomplete=True,
        )
    )
    assert len(partial) == 2


def test_scan_rejects_ambiguous_steps():
    with pytest.raises(ValueError, match=r"one file|steps"):
        pulse_response.flasher_responses(["a", "b"], [1, 2, 3], [1], TELESCOPE, [0])


def test_summary_and_outputs(pulse_model, tmp_test_directory):
    table, waves = pulse_response.template_responses(pulse_model, [5, 15], threshold_adc=0.5)
    try:
        with plt.rc_context({"figure.hooks": [f"{__name__}:_capture_figure"]}):
            path = pulse_response.write_response(table, waves, tmp_test_directory, RESPONSE)
        assert len(_CAPTURED_FIGURES) == 2
        assert all(
            figure.axes[2].get_ylabel() == "Width above 0.5 ADC [ns]"
            for figure in _CAPTURED_FIGURES
        )
    finally:
        _CAPTURED_FIGURES.clear()
    loaded = Table.read(path)
    summary = Table.read(tmp_test_directory / "response_summary.ecsv")
    assert len(loaded) == len(summary) == 8
    assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    assert summary["event_count"].tolist() == [1] * 8
    assert np.allclose(summary["peak_adc_std"], 0)


def test_summary_keeps_repeated_illumination_steps_separate():
    table = Table(
        {
            "illumination": [100, 100],
            "gain": ["HG", "HG"],
            RESPONSE: ["flasher", "flasher"],
            "step": [0, 1],
            "pixel": [0, 0],
            "truncated": [False, False],
            PEAK: [10, 20],
            ADC_SUM: [10, 20],
            "integral_adc_ns": [10, 20],
            "width_ns": [1, 2],
        }
    )

    summary = pulse_response.summarize_response(table)

    assert summary["step"].tolist() == [0, 1]
    assert summary[PEAK].tolist() == [10, 20]
    assert summary["event_count"].tolist() == [1, 1]


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_gain_parameters(telescope_model_mst, tmp_test_directory, value):
    _override_signal_chain(telescope_model_mst)
    telescope_model_mst.override(
        f"{SIGNAL_CHAIN}.single_photoelectron_amplitude",
        {"channels": {"high_gain": {"value": value, "unit": "count"}}},
    )
    _write_pulse_shape(telescope_model_mst, tmp_test_directory, Table(rows=_unified_rows()))
    with pytest.raises(ValueError, match=r"positive"):
        pulse_response.template_responses(telescope_model_mst, [5])


def test_invalid_frequency(telescope_model_mst, tmp_test_directory):
    _override_signal_chain(telescope_model_mst, high_gain_sampling_rate=0.0)
    _write_pulse_shape(telescope_model_mst, tmp_test_directory, Table(rows=_unified_rows()))
    with pytest.raises(ValueError, match="frequency"):
        pulse_response.template_responses(telescope_model_mst, [5])


def test_nonlinear_response_sorts_samples_before_interpolation():
    table = Table(
        {
            INTENSITY: [1, 1, 2, 2],
            "time": [1, 0, 1, 0],
            AMPLITUDE: [2, 0, 4, 0],
        }
    )

    response = pulse_response._interpolate_response(table, np.asarray([0, 0.5, 1]), np.ones(3), 2)

    assert response.tolist() == pytest.approx([0, 2, 4])


@pytest.mark.parametrize(
    "table",
    [
        Table({INTENSITY: [1, 1], "time": [0, 1], AMPLITUDE: [0, 1]}),
        Table({INTENSITY: [1, 1, 2, 2], "time": [0, 0, 0, 1], AMPLITUDE: [0, 1, 0, 2]}),
    ],
)
def test_invalid_nonlinear_table(table):
    with pytest.raises(ValueError, match=r"levels|increasing"):
        pulse_response._interpolate_response(table, np.arange(3), np.ones(3), 2)


def test_missing_or_explicit_pedestals():
    assert np.allclose(pulse_response._pedestals({}, 1, (2, 3), 10), 10)
    with pytest.raises(ValueError, match="monitoring pedestals"):
        pulse_response._pedestals({}, 1, (2, 3), None)
    with pytest.raises(ValueError, match="finite"):
        pulse_response._pedestals({}, 1, (2, 3), np.nan)


@pytest.mark.parametrize(
    ("counts", "pixels"), [([0], [0]), ([1, 2], [0]), ([1], []), ([1], [0, 0])]
)
def test_invalid_scan_configuration(counts, pixels):
    with pytest.raises(ValueError, match=r"counts|pixel"):
        pulse_response.flasher_responses(["a"], [100], counts, TELESCOPE, pixels)


def test_individual_scan_file_allows_zero_triggers():
    class EmptyStream:
        telescope_descriptions = {1: {"pixel_settings": {"time_slice": 1}}}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def __iter__(self):
            return iter(())

    rows = list(
        pulse_response._read_scan_file(
            SCAN_FILE,
            TELESCOPE,
            [0],
            np.asarray([100]),
            np.asarray([0] * 20),
            {pulse_response.WIDTH_FRACTION: 0.95, pulse_response.THRESHOLD_ADC: None},
            None,
            stream_factory=lambda *_args, **_kwargs: EmptyStream(),
            mapping_reader=lambda _file: {1: TELESCOPE},
            allow_incomplete=True,
        )
    )
    assert rows == []


def test_zero_trigger_level_is_reported_without_signal():
    empty = pulse_response._metrics_table([], "photons", 0.95, None)
    empty.meta["scan_levels"] = [100.0]
    empty.meta["scan_expected_events"] = [20]
    empty.meta["scan_pixels"] = [0]
    summary = pulse_response.summarize_response(empty)
    assert len(summary) == 1
    assert summary["illumination"][0] == 100
    assert summary["event_count"][0] == 0
    assert summary["expected_event_count"][0] == 20
    assert np.isnan(summary["peak_adc"][0])


def test_write_response_with_no_triggers_creates_report(tmp_test_directory):
    empty = pulse_response._metrics_table([], "photons", 0.95, None)
    empty.meta["scan_levels"] = [100.0]
    empty.meta["scan_expected_events"] = [20]
    empty.meta["scan_pixels"] = [0]
    path = pulse_response.write_response(empty, [], tmp_test_directory, "flasher_response")
    assert path.is_file()
    assert path.with_name("flasher_response_summary.ecsv").is_file()
    assert path.with_name("flasher_response.pdf").stat().st_size > 0


def test_empty_combined_scan_has_no_ambiguous_event_assignments():
    class EmptyStream:
        telescope_descriptions = {1: {"pixel_settings": {"time_slice": 1}}}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def __iter__(self):
            return iter(())

    rows = list(
        pulse_response._read_scan_file(
            SCAN_FILE,
            TELESCOPE,
            [0],
            np.asarray([100, 300]),
            np.asarray([0, 0, 1, 1]),
            {pulse_response.WIDTH_FRACTION: 0.95, pulse_response.THRESHOLD_ADC: None},
            None,
            stream_factory=lambda *_args, **_kwargs: EmptyStream(),
            mapping_reader=lambda _file: {1: TELESCOPE},
        )
    )
    assert rows == []


def test_summary_distinguishes_zero_and_partial_recorded_levels():
    row = {
        "file": "partial.simtel",
        "event_id": 1,
        "step": 1,
        "pixel": 0,
        "gain": "HG",
        "response": "flasher",
        "illumination": 300.0,
        **pulse_response.measure_waveform(np.array([0.0, 1.0, 0.0]), 1.0),
    }
    table = pulse_response._metrics_table([row], "photons", 0.95, None)
    table.meta["scan_levels"] = [100.0, 300.0]
    table.meta["scan_expected_events"] = [20, 20]
    table.meta["scan_pixels"] = [0]
    summary = pulse_response.summarize_response(table)
    assert summary["event_count"].tolist() == [0, 1]
    assert summary["expected_event_count"].tolist() == [20, 20]
    assert np.isnan(summary["peak_adc"][0])
    assert summary["peak_adc"][1] == pytest.approx(1.0)


class _ScanStream:
    """Event stream of a scan file with one time slice per sample."""

    telescope_descriptions = {1: {"pixel_settings": {"time_slice": 1}}}

    def __init__(self, events):
        self._events = events

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def __iter__(self):
        return iter(self._events)


def _scan_event(telescope_event=True):
    telescope_events = {1: {"adc_samples": np.array([[[10, 12, 10]]])}} if telescope_event else {}
    return {
        "event_id": 1,
        "telescope_events": telescope_events,
        "camera_monitorings": {1: {"pedestal": [[20]], "n_ped_slices": 2}},
    }


def _read_scan(events, telescope=TELESCOPE, expected=(0,)):
    return list(
        pulse_response._read_scan_file(
            SCAN_FILE,
            telescope,
            [0],
            np.asarray([100]),
            np.asarray(expected),
            {pulse_response.WIDTH_FRACTION: 0.95, pulse_response.THRESHOLD_ADC: None},
            None,
            stream_factory=lambda *_args, **_kwargs: _ScanStream(events),
            mapping_reader=lambda _file: {1: TELESCOPE},
        )
    )


def test_scan_rejects_unknown_telescope():
    with pytest.raises(ValueError, match="is missing from"):
        _read_scan([_scan_event()], telescope="MSTx-NectarCam")


def test_scan_rejects_event_without_telescope_data():
    with pytest.raises(ValueError, match="Missing telescope event"):
        _read_scan([_scan_event(telescope_event=False)])


def test_scan_rejects_more_events_than_declared():
    with pytest.raises(ValueError, match="exceeds the declared scan"):
        _read_scan([_scan_event(), _scan_event()])


def test_scan_rejects_invalid_gain_channels_or_pixels():
    event = _scan_event()
    event["telescope_events"][1]["adc_samples"] = np.zeros((3, 1, 3))
    with pytest.raises(ValueError, match="raw gain channels"):
        _read_scan([event])


@pytest.mark.parametrize("monitoring", [{}, {"pedestal": [[20]], "n_ped_slices": 0}])
def test_scan_requires_valid_monitoring_pedestals(monitoring):
    event = _scan_event()
    event["camera_monitorings"] = {1: monitoring}
    with pytest.raises(ValueError, match="edestal"):
        _read_scan([event])


def test_scan_explicit_pedestal_must_be_finite():
    with pytest.raises(ValueError, match="pedestal must be finite"):
        pulse_response._pedestals(_scan_event(), 1, (1, 1), np.nan)
    assert pulse_response._pedestals(_scan_event(), 1, (1, 1), 3.0) == pytest.approx(3.0)


def test_finite_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite value for width"):
        pulse_response._finite(np.inf, "width")
    assert pulse_response._finite("2.5", "width") == pytest.approx(2.5)


def test_accumulate_waveform_rejects_inconsistent_sampling():
    sums = {}
    pulse_response._accumulate_waveform(sums, "key", np.ones(3), 1.0)
    pulse_response._accumulate_waveform(sums, "key", np.ones(3), 1.0)
    assert sums["key"][0].tolist() == [2.0, 2.0, 2.0]
    assert sums["key"][1] == 2
    with pytest.raises(ValueError, match="Inconsistent waveform sampling"):
        pulse_response._accumulate_waveform(sums, "key", np.ones(4), 1.0)
