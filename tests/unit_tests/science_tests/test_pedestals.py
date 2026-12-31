import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import pedestals

MODULE = "simtools.science_tests.pedestals"


class _Source(list):
    def close(self):
        pass


def _event(adc, event_type="calibration", tel_id=1, calibration_type=1):
    return {
        "type": event_type,
        "calibration_type": calibration_type,
        "telescope_events": {tel_id: {"adc_samples": adc}},
    }


def _patch(mocker, events, mapping=None):
    mocker.patch(
        f"{MODULE}.get_sim_telarray_telescope_id_to_telescope_name_mapping",
        return_value={1: "LSTN-01"} if mapping is None else mapping,
    )
    mocker.patch(f"{MODULE}.SimTelFile", side_effect=lambda *a, **k: _Source(events))


def test_analyze_pools_samples_of_pedestal_events(mocker, tmp_test_directory):
    first = np.array([[[1, 3], [10, 10]], [[5, 5], [0, 2]]])
    second = np.array([[[5, 7], [10, 10]], [[5, 5], [2, 4]]])
    shower = _event(np.full((2, 2, 2), 1000), event_type="data")
    other = [
        _event(np.full((2, 2, 2), 1000), calibration_type=calibration_type)
        for calibration_type in (0, 2, 3)  # dark, in-lid LED, flat-field laser
    ]
    _patch(mocker, [_event(first), shower, *other, _event(second)])

    table = pedestals.analyze(["a.simtel.zst"], "LSTN-01", tmp_test_directory)

    assert list(table["gain"]) == ["HG", "HG", "LG", "LG"]
    np.testing.assert_allclose(table["pedestal_mean"], [4, 10, 5, 2])
    np.testing.assert_allclose(table["pedestal_std"], [np.sqrt(5), 0, 0, np.sqrt(2)])
    assert list(table["event_count"]) == [2] * 4
    written = Table.read(tmp_test_directory / pedestals.PEDESTAL_SUMMARY, format="ascii.ecsv")
    assert written.meta["camera_median"]["HG"]["pedestal_mean_ct"] == pytest.approx(7)


@pytest.mark.parametrize(
    ("events", "mapping", "message"),
    [
        ([], None, "No pedestal events"),
        ([_event(np.zeros((1, 2, 2)), calibration_type=3)], None, "No pedestal events"),
        ([], {1: "MSTN-01"}, "not found"),
        ([_event(np.zeros((2, 2)))], None, "raw ADC samples"),
        ([_event(np.zeros((1, 2, 2))), _event(np.zeros((1, 3, 2)))], None, "Inconsistent"),
    ],
)
def test_analyze_errors(mocker, tmp_test_directory, events, mapping, message):
    _patch(mocker, events, mapping)
    with pytest.raises(ValueError, match=message):
        pedestals.analyze(["a.simtel.zst"], "LSTN-01", tmp_test_directory)
