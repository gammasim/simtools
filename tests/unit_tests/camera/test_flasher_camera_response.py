from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.camera import flasher_camera_response as camera

TELESCOPE = "LSTN-01"
PIXELS = 4
SAMPLES = 10
PEDESTAL = 100.0


def _event(high, low=None, pe=None, noise=1.0):
    """Return an event with a single-sample pulse of the given amplitude per pixel."""
    gains = [high] if low is None else [high, low]
    adc = np.full((len(gains), PIXELS, SAMPLES), PEDESTAL)
    for gain, amplitude in enumerate(gains):
        adc[gain, :, 3] += amplitude
    event = {
        "telescope_events": {1: {"adc_samples": adc}},
        "camera_monitorings": {
            1: {
                "n_ped_slices": SAMPLES,
                "pedestal": np.full((len(gains), PIXELS), PEDESTAL * SAMPLES),
                "noise": np.full((len(gains), PIXELS), noise),
            }
        },
    }
    if pe is not None:
        # One value per telescope of the file, in the order of the header: telescope 1 is index 1.
        event["photoelectron_sums"] = {"n_pe": np.array([1000 * PIXELS, pe * PIXELS, 5])}
    return event


def _measure(files, levels, counts, **kwargs):
    """Measure in-memory files: ``files`` maps a file name to its events."""

    class Stream:
        def __init__(self, file, **_kwargs):
            self.events = files[file]
            self.header = {"tel_id": [3, 1, 2]}

        def __enter__(self):
            return self

        def __iter__(self):
            return iter(self.events)

        def __exit__(self, *_args):
            return False

    return camera.measure_camera_response(
        list(files),
        levels,
        counts,
        TELESCOPE,
        stream_factory=Stream,
        mapping_reader=lambda _file: {1: TELESCOPE},
        **kwargs,
    )


def _row(summary, illumination, gain):
    (row,) = summary[(summary["illumination"] == illumination) & (summary["gain"] == gain)]
    return row


def test_gain_switching_and_trigger_fraction(monkeypatch):
    monkeypatch.setattr(camera, "MINIMUM_RATIO_PIXEL_EVENTS", 1)
    ratio = 10.0
    low_level = [_event(np.array([200.0, 210, 190, 200]), np.array([20.0, 21, 19, 20]), pe=20)]
    # The high gain clips at 1000 counts, the low gain does not.
    high_level = [_event(np.full(PIXELS, 900.0), np.full(PIXELS, 200.0), pe=200)] * 2
    summary, spectra = _measure(
        {"low": low_level, "high": high_level},
        [1e4, 1e6],
        [4, 2],
        saturation_adc=(PEDESTAL + 900, 4095.0),
    )

    assert summary.meta["hg_lg_ratio"] == pytest.approx(ratio)
    assert set(summary["gain"]) == {"HG", "LG", "switched"}
    assert _row(summary, 1e4, "HG")["trigger_fraction"] == pytest.approx(0.25)
    assert _row(summary, 1e4, "HG")["saturated_fraction"] == pytest.approx(0)
    assert _row(summary, 1e6, "HG")["saturated_fraction"] == pytest.approx(1)
    assert _row(summary, 1e6, "LG")["saturated_fraction"] == pytest.approx(0)
    assert _row(summary, 1e6, "switched")["charge"] == pytest.approx(ratio * 200)
    assert _row(summary, 1e4, "switched")["charge"] == pytest.approx(200)
    assert _row(summary, 1e4, "HG")["pixel_spread"] == pytest.approx(
        np.std([200, 210, 190, 200], ddof=1) / 200
    )
    assert _row(summary, 1e6, "HG")["resolution"] == pytest.approx(0)
    assert _row(summary, 1e4, "HG")["photoelectrons"] == pytest.approx(20)
    assert summary["charge"].unit == u.ct
    assert len(spectra) == 0


def test_single_pe_level_and_empty_level(tmp_test_directory):
    events = [_event(np.array([0.0, 0, 0, 40]), pe=0.1)] * 3
    events.append({"telescope_events": {}})
    summary, spectra = _measure({"empty": [], "spe": events}, [10, 1000], [5])

    assert set(summary["gain"]) == {"HG"}
    empty = _row(summary, 10, "HG")
    assert empty["trigger_fraction"] == pytest.approx(0)
    assert np.isnan(empty["charge"])
    row = _row(summary, 1000, "HG")
    assert row["trigger_fraction"] == pytest.approx(0.6)
    assert row["charge_per_pe"] == pytest.approx(100)
    assert set(spectra["illumination"]) == {1000.0}

    camera.write_camera_response(summary, spectra, Path(tmp_test_directory) / "out")
    written = Table.read(Path(tmp_test_directory) / "out" / camera.SUMMARY_FILE)
    assert len(written) == 2
    assert (Path(tmp_test_directory) / "out" / camera.SPECTRUM_FILE).is_file()


def test_single_gain_switched_charge_and_missing_photoelectrons(tmp_test_directory):
    summary, spectra = _measure(
        {"file": [_event(np.full(PIXELS, 50.0))]}, [100], [1], saturation_adc=(4095.0, 4095.0)
    )

    assert set(summary["gain"]) == {"HG", "switched"}
    assert _row(summary, 100, "switched")["charge"] == pytest.approx(50)
    assert np.isnan(_row(summary, 100, "HG")["photoelectrons"])
    camera.write_camera_response(summary, spectra, Path(tmp_test_directory) / "single")
    assert not (Path(tmp_test_directory) / "single" / camera.SPECTRUM_FILE).exists()


def test_saturated_fraction_of_switched_charge():
    # Pixels 0-1: high gain clips, low gain does not; pixel 2: both clip; pixel 3: neither.
    high = np.array([900.0, 900, 900, 100])
    low = np.array([200.0, 200, 4000, 10])
    kwargs = {"saturation_adc": (PEDESTAL + 900, PEDESTAL + 4000)}
    summary, _ = _measure({"file": [_event(high, low)]}, [1e6], [1], **kwargs)
    single, _ = _measure({"file": [_event(high)]}, [1e6], [1], **kwargs)

    assert _row(summary, 1e6, "HG")["saturated_fraction"] == pytest.approx(0.75)
    assert _row(summary, 1e6, "LG")["saturated_fraction"] == pytest.approx(0.25)
    assert _row(summary, 1e6, "switched")["saturated_fraction"] == pytest.approx(0.25)
    assert _row(single, 1e6, "switched")["saturated_fraction"] == pytest.approx(0.75)
    assert _row(summary, 1e6, "HG")["pixels"] == PIXELS


def test_invalid_inputs():
    with pytest.raises(ValueError, match="one file and event count per intensity"):
        _measure({"file": []}, [1, 2], [1])
    with pytest.raises(ValueError, match="exceeds the 1 simulated events"):
        _measure({"file": [_event(np.zeros(PIXELS))] * 2}, [1], [1])
    with pytest.raises(ValueError, match="is missing from file"):
        camera.measure_camera_response(
            ["file"], [1], [1], TELESCOPE, mapping_reader=lambda _file: {1: "other"}
        )


@pytest.mark.parametrize(("low", "expected"), [(4288, 4288.0), (-1, 4095.0)])
def test_model_saturation_adc(low, expected):
    values = {"fadc_max_signal": 4095, "fadc_lg_max_signal": low}
    model = SimpleNamespace(get_parameter_value=values.get)

    assert camera.model_saturation_adc(model) == (4095.0, expected)
