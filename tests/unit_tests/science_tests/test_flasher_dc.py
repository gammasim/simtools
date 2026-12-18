"""Tests for DC-flasher science metrics."""

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import flasher_dc
from simtools.science_tests.flasher_dc import compare_rates, response_model_rms

TELESCOPE = "MSTS-04"
PIXEL_COUNT = 6
EVENTS_PER_SAMPLE = 4
SAMPLES_PER_WAVEFORM = 8


def test_compare_rates_preserves_pixel_qe_and_zero_map():
    photon_map = np.array([0.5, 1.5, 0.0])
    qe = np.array([0.8, 1.2, 0.0])
    off = np.array([0.2, 0.3, 0.0])
    on = off + 3 * photon_map * qe
    expected, residual = compare_rates(off, on, photon_map, qe, 3.0)
    assert expected == pytest.approx([1.2, 5.4, 0.0])
    assert residual == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_compare_rates_rejects_mismatched_pixel_counts():
    with pytest.raises(ValueError, match="same pixel count"):
        compare_rates([0.1], [0.1, 0.2], [1.0], [1.0], 3.0)


def test_compare_rates_rejects_nonfinite_monitoring():
    with pytest.raises(ValueError, match="must be finite"):
        compare_rates([0.1], [float("nan")], [1.0], [1.0], 3.0)


@pytest.mark.parametrize("rates", [[1.0, 3.0], [0.0, 0.0], [0.0, -1.0]])
def test_analyze_rejects_invalid_rate_sequence(rates, tmp_test_directory):
    from simtools.science_tests.flasher_dc import analyze

    with pytest.raises(ValueError, match=r"zero-rate|non-negative|increase strictly"):
        analyze(["first", "second"], rates, "MSTS-04", "map.ecsv", tmp_test_directory)


def test_response_model_rms_is_zero_for_proportional_response():
    factors = np.array([0.9, 1.0, 1.1, 1.0])
    assert response_model_rms(300.0 * factors, factors, np.ones(4, dtype=bool)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_response_model_rms_detects_missing_factor():
    qe = np.array([0.95, 1.05, 0.97, 1.03])
    gain = 1.0 / qe
    shift = 300.0 * qe * gain
    active = np.ones(4, dtype=bool)
    assert response_model_rms(shift, qe * gain, active) == pytest.approx(0.0, abs=1e-12)
    assert response_model_rms(shift, qe, active) > 0.03


def test_response_model_rms_ignores_inactive_and_zero_factor_pixels():
    factors = np.array([1.0, 2.0, 0.0, 5.0])
    shift = np.array([10.0, 20.0, 7.0, 99.0])
    active = np.array([True, True, True, False])
    assert response_model_rms(shift, factors, active) == pytest.approx(0.0, abs=1e-12)


def test_response_model_rms_requires_two_pixels():
    with pytest.raises(ValueError, match="at least two pixels"):
        response_model_rms([1.0, 2.0], [1.0, 0.0], [True, True])


def _write_photon_table(path, pixel_ids, relative_photons):
    from astropy.table import Table

    Table({"pixel_id": pixel_ids, "relative_photons": relative_photons}).write(
        path, format="ascii.ecsv"
    )
    return path


def test_read_photon_map_orders_by_pixel_id(tmp_test_directory):
    from simtools.science_tests.flasher_dc import _read_photon_map

    path = _write_photon_table(tmp_test_directory / "map.ecsv", [2, 0, 1], [0.0, 0.5, 1.5])
    assert _read_photon_map(path) == pytest.approx([0.5, 1.5, 0.0])


@pytest.mark.parametrize(
    ("pixel_ids", "relative_photons"),
    [
        ([0, 0], [1.0, 1.0]),
        ([0, 2], [1.0, 1.0]),
        ([0.9, 1.2], [1.0, 1.0]),
        ([0, 1], [0.0, 0.0]),
        ([0, 1], [1.0, -1.0]),
    ],
)
def test_read_photon_map_rejects_invalid_tables(tmp_test_directory, pixel_ids, relative_photons):
    from simtools.science_tests.flasher_dc import _read_photon_map

    path = _write_photon_table(tmp_test_directory / "map.ecsv", pixel_ids, relative_photons)
    with pytest.raises(ValueError, match="Photon map must"):
        _read_photon_map(path)


PHOTON_MAP = np.array([1.0, 2.0, 0.5, 0.0, 1.5, 1.0])
QE = np.array([0.9, 1.0, 1.1, 1.0, 0.8, 1.0])
GAIN = np.array([1.0, 1.1, 0.9, 1.0, 1.0, 1.2])
BACKGROUND = np.full(PIXEL_COUNT, 0.2)
ADC_PER_GHZ = 5.0


class _FakeSimTelFile:
    """Stand-in for the eventio reader of a sim_telarray file (external library)."""

    # file name: (nominal DC rate in GHz, number of pedestal events, gain scale, monitoring)
    content = {}

    def __init__(self, path, skip_calibration=False):
        self.path = str(path)
        angle = np.linspace(0.0, 2.0 * np.pi, PIXEL_COUNT, endpoint=False)
        camera = {"pixel_x": np.cos(angle), "pixel_y": np.sin(angle), "cam_rot": 0.0}
        self.telescope_descriptions = {1: {"camera_settings": camera}}

    def close(self):
        """Close the file."""

    def __iter__(self):
        rate, count, gain_scale, monitored = self.content[self.path]
        rng = np.random.default_rng(1)
        events = [
            {"type": "shower"},
            {"type": "calibration", "calibration_type": 2},
            {"type": "calibration", "calibration_type": 1, "telescope_events": {2: {}}},
        ]
        mean = 400.0 + ADC_PER_GHZ * rate * PHOTON_MAP * QE * GAIN
        for index in range(count):
            noise = rng.normal(0.0, 1.0, (PIXEL_COUNT, SAMPLES_PER_WAVEFORM))
            noise -= noise.mean(axis=1, keepdims=True)
            event = {
                "type": "calibration",
                "calibration_type": 1,
                "telescope_events": {1: {"adc_samples": [mean[:, np.newaxis] + noise]}},
            }
            if index == 0 and monitored:
                event["pixel_monitorings"] = {
                    1: {
                        "nsb_rate": BACKGROUND + rate * PHOTON_MAP * QE,
                        "qe_rel": QE,
                        "gain_rel": GAIN * gain_scale,
                        "disabled": np.array([False, False, False, False, False, True]),
                    }
                }
            events.append(event)
        return iter(events)


def _scan_content(files, rates=(0.0, 1.0, 2.0), count=EVENTS_PER_SAMPLE, gain_scale=1.0):
    return {
        path: (rate, count, gain_scale if rate == rates[-1] else 1.0, True)
        for path, rate in zip(files, rates)
    }


@pytest.fixture
def scan_files(tmp_test_directory, monkeypatch):
    """Sample files of a scan (zero rate, 1 and 2 GHz) with the file readers replaced."""
    monkeypatch.setattr(flasher_dc, "SimTelFile", _FakeSimTelFile)
    monkeypatch.setattr(
        "simtools.sim_events.simtel_io_metadata.read_sim_telarray_metadata",
        lambda file: (
            {},
            {1: {"optics_config_variant": TELESCOPE}, 2: {"optics_config_variant": "MSTS-05"}},
        ),
    )
    files = [str(tmp_test_directory / f"sample_{index}.simtel") for index in range(3)]
    monkeypatch.setattr(_FakeSimTelFile, "content", _scan_content(files))
    return files


@pytest.fixture
def photon_map_file(tmp_test_directory):
    return _write_photon_table(
        tmp_test_directory / "map.ecsv", list(range(PIXEL_COUNT)), PHOTON_MAP
    )


def test_analyze_writes_per_pixel_table_summary_and_plot(
    scan_files, photon_map_file, tmp_test_directory
):
    output = Path(tmp_test_directory) / "analysis"

    flasher_dc.analyze(scan_files, [0.0, 1.0, 2.0], TELESCOPE, photon_map_file, output)

    table = Table.read(output / "flasher_dc_pixels.ecsv", format="ascii.ecsv")
    assert len(table) == 3 * PIXEL_COUNT
    level = table[np.isclose(table["nominal_rate_ghz"], 2.0)]
    assert level["expected_dc_rate_ghz"] == pytest.approx(2.0 * PHOTON_MAP * QE)
    assert level["rate_residual_ghz"] == pytest.approx(np.zeros(PIXEL_COUNT), abs=1e-9)
    summary = json.loads((Path(output) / "flasher_dc_summary.json").read_text(encoding="utf-8"))
    assert summary["photon_map"]["pixels"] == 5
    zero, one, two = summary["levels"]
    assert zero["relative_response_rms"] is None
    assert zero["response_model_rms"] is None
    assert zero["events"] == EVENTS_PER_SAMPLE
    assert one["disabled_pixels"] == 1
    assert one["max_abs_rate_residual_ghz"] == pytest.approx(0.0, abs=1e-9)
    assert two["mean_baseline_shift_adc"] > one["mean_baseline_shift_adc"] > 0.0
    assert two["response_model_rms_without_gain"] > 0.0
    assert (output / "flasher_dc.pdf").is_file()


def test_read_sample_requires_telescope(scan_files):
    with pytest.raises(ValueError, match="Telescope MSTS-99 not found"):
        flasher_dc._read_sample(scan_files[0], "MSTS-99")


@pytest.mark.parametrize(("count", "monitored"), [(1, True), (EVENTS_PER_SAMPLE, False)])
def test_read_sample_requires_two_waveforms_and_monitoring(
    scan_files, monkeypatch, count, monitored
):
    monkeypatch.setattr(_FakeSimTelFile, "content", {scan_files[0]: (0.0, count, 1.0, monitored)})
    with pytest.raises(ValueError, match="at least two pedestal waveforms"):
        flasher_dc._read_sample(scan_files[0], TELESCOPE)


@pytest.mark.parametrize("mismatch", ["events", "gain"])
def test_analyze_requires_matched_samples(scan_files, photon_map_file, monkeypatch, mismatch):
    content = _scan_content(scan_files, gain_scale=1.1 if mismatch == "gain" else 1.0)
    if mismatch == "events":
        content[scan_files[1]] = (1.0, EVENTS_PER_SAMPLE + 1, 1.0, True)
    monkeypatch.setattr(_FakeSimTelFile, "content", content)
    with pytest.raises(ValueError, match="matched event counts, efficiencies and gains"):
        flasher_dc.analyze(
            scan_files, [0.0, 1.0, 2.0], TELESCOPE, photon_map_file, Path(scan_files[0]).parent
        )
