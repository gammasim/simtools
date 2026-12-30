#!/usr/bin/python3

import logging
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from simtools.corsika.corsika_histograms import CorsikaHistograms, _WeightedHistogram


# Common test fixtures and helpers
@pytest.fixture
def photon_dtype():
    """Standard photon bunch data type."""
    return [
        ("x", "f8"),
        ("y", "f8"),
        ("cx", "f8"),
        ("cy", "f8"),
        ("time", "f8"),
        ("zem", "f8"),
        ("photons", "f8"),
        ("wavelength", "f8"),
    ]


@pytest.fixture
def dummy_photon(photon_dtype):
    """Standard dummy photon bunch."""
    return np.array([(10.0, 20.0, 0.1, 0.2, 5.0, 100.0, 1.0, 400.0)], dtype=photon_dtype)


@pytest.fixture
def telescope_positions():
    """Standard telescope positions array."""
    return np.array([(0.0, 0.0)], dtype=[("x", "f8"), ("y", "f8")])


@pytest.fixture
def event_dtype():
    """Standard event data type."""
    return [("azimuth_deg", "f8"), ("zenith_deg", "f8"), ("num_photons", "f8")]


def create_dummy_event(pid, energy, az, ze, photon_bunches=None):
    """Create a dummy event with given parameters."""

    class DummyEvent:
        def __init__(self):
            self.header = {
                "particle_id": pid,
                "total_energy": energy,
                "azimuth": az,
                "zenith": ze,
            }
            if photon_bunches is not None:
                self.photon_bunches = photon_bunches

    return DummyEvent()


def create_dummy_iact_file(events, telescope_positions_data=None):
    """Create a dummy IACT file class with given events and positions."""

    class DummyIACTFile:
        def __init__(self, *args, **kwargs):
            if telescope_positions_data is None:
                self.telescope_positions = [(0.0, 0.0)]
            else:
                self.telescope_positions = telescope_positions_data

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            # Dummy context manager does not require cleanup,
            pass

        def __iter__(self):
            return iter(events)

    return DummyIACTFile


def test_update_distributions_runs(monkeypatch):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.input_file = Path("dummy")
    ch.hist = ch._set_2d_distributions()
    ch.hist.update(ch._set_1d_distributions())
    monkeypatch.setattr(ch, "_populate_density_from_probes", lambda: None)
    monkeypatch.setattr(ch, "_populate_density_from_counts", lambda: None)
    monkeypatch.setattr(ch, "_filter_density_histograms", lambda: None)
    monkeypatch.setattr(
        ch,
        "get_hist_1d_projection",
        lambda key, value: (np.zeros((1, 10)), np.arange(11).reshape(1, -1), None),
    )
    monkeypatch.setattr(
        ch,
        "get_hist_2d_projection",
        lambda hist: (
            np.zeros((1, 10, 10)),
            np.arange(11).reshape(1, -1),
            np.arange(11).reshape(1, -1),
            None,
        ),
    )
    ch._update_distributions()
    for value in ch.hist.values():
        assert "input_file_name" in value
        if value["is_1d"]:
            assert "hist_values" in value
            assert "x_bin_edges" in value
            assert "uncertainties" in value
        else:
            assert "hist_values" in value
            assert "x_bin_edges" in value
            assert "y_bin_edges" in value
            assert "uncertainties" in value


def test__get_hist_1d_from_numpy_linear(monkeypatch):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.events = np.array([(1,), (2,), (3,), (4,), (5,)], dtype=[("dummy", "f8")])
    hist = {"x_bins": [5, 1, 6, "linear"]}
    values, edges, _uncertainties = ch._get_hist_1d_from_numpy("dummy", hist)
    assert values.shape == (1, 5)
    assert edges.shape == (1, 6)
    assert np.sum(values) == 5


def test__get_hist_1d_from_numpy_log(monkeypatch):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.events = np.array([(1,), (10,), (100,), (1000,), (10000,)], dtype=[("dummy", "f8")])
    hist = {"x_bins": [5, 1, 10000, "log"]}
    values, edges, _uncertainties = ch._get_hist_1d_from_numpy("dummy", hist)
    assert values.shape == (1, 5)
    assert edges.shape == (1, 6)
    assert np.sum(values) == 5


def test__get_hist_1d_from_numpy_with_none(monkeypatch):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.events = np.array([(2,), (4,), (6,), (8,)], dtype=[("dummy", "f8")])
    hist = {"x_bins": [4, None, None, "linear"]}
    values, edges, _uncertainties = ch._get_hist_1d_from_numpy("dummy", hist)
    assert values.shape == (1, 4)
    assert edges.shape == (1, 5)
    assert np.sum(values) == 4


def test_get_hist_2d_projection_returns_expected_shapes():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    # Create a simple 2D histogram
    hist = _WeightedHistogram([np.linspace(-1, 2, 4), np.linspace(0, 4, 5)])
    # Fill with some values
    hist.fill([0], [1], weight=[1])
    hist.fill([1], [2], weight=[1])
    # Call the method
    values, x_edges, y_edges, _uncertainties = ch.get_hist_2d_projection(hist)
    assert values.shape == (1, 4, 3)  # Transposed: (1, y_bins, x_bins)
    assert x_edges.shape == (1, 4)  # First axis edges (3 bins -> 4 edges)
    assert y_edges.shape == (1, 5)  # Second axis edges (4 bins -> 5 edges)
    # Check that the returned arrays are numpy arrays
    assert isinstance(values, np.ndarray)
    assert isinstance(x_edges, np.ndarray)
    assert isinstance(y_edges, np.ndarray)


def test_weighted_photon_counts_projections_and_density(photon_dtype):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.hist = ch._set_2d_distributions(xy_maximum=1 * u.m, xy_bin=2)
    ch.hist.update(ch._set_1d_distributions(r_max=2 * u.m, bins=2))
    ch.events = np.zeros(1, dtype=[("zenith_deg", "f8"), ("num_photons", "f8")])
    ch._density_samples = []
    photons = np.array(
        [
            (-50, -50, 0, 0, 0, 100, 2, 400),
            (50, 50, 0, 0, 0, 100, 3, 400),
            (50, 200, 0, 0, 0, 100, 5, 400),
            (100, 0, 0, 0, 0, 100, 7, 400),
        ],
        dtype=photon_dtype,
    )
    telescope = np.array([(0, 0, 100)], dtype=[("x", "f8"), ("y", "f8"), ("r", "f8")])
    ch._fill_histograms({0: photons}, 0, telescope, rotate_photons=False)
    ch._fill_histograms({0: photons}, 0, telescope, rotate_photons=False)

    values, x_edges, y_edges, errors = ch.get_hist_2d_projection(ch.hist["counts_xy"]["histogram"])
    np.testing.assert_allclose(values, [[[4, 0], [0, 6]]])
    np.testing.assert_allclose(errors, [[[np.sqrt(8), 0], [0, np.sqrt(18)]]])
    np.testing.assert_allclose(x_edges, [[-1, 0, 1]])
    np.testing.assert_allclose(y_edges, [[-1, 0, 1]])
    for axis, expected, variance in (("x", [4, 16], [8, 68]), ("y", [4, 20], [8, 116])):
        counts, edges, uncertainty = ch.get_hist_1d_projection(
            "unused", {"projection": ["counts_xy", axis]}
        )
        np.testing.assert_allclose(counts, [expected])
        np.testing.assert_allclose(uncertainty, [np.sqrt(variance)])
        np.testing.assert_allclose(edges, [[-1, 0, 1]])

    ch._populate_density_from_counts()
    density = ch.hist["density_xy_from_counts"]
    np.testing.assert_allclose(density["hist_values"], values)
    np.testing.assert_allclose(density["uncertainties"], errors)
    radial = ch.hist["density_r_from_counts"]
    np.testing.assert_allclose(radial["hist_values"], [[10 / np.pi, 14 / (3 * np.pi)]])
    np.testing.assert_allclose(
        radial["uncertainties"], [[np.sqrt(26) / np.pi, np.sqrt(98) / (3 * np.pi)]]
    )
    assert np.isclose(ch.events["num_photons"][0], 34)


def test_descending_axis_boundaries_and_flow():
    hist = _WeightedHistogram([np.linspace(120, 0, 5)])
    hist.fill([121, 120, 90, 60, 30, 0, -1], weight=np.arange(1, 8))
    view = hist.view(flow=True)
    np.testing.assert_allclose(view["value"], [1, 2, 3, 4, 5, 13])
    np.testing.assert_allclose(view["variance"], [1, 4, 9, 16, 25, 85])


def test_logarithmic_axis_weighted_bins():
    hist = _WeightedHistogram([np.array([1, 10, 100])], ["log"])
    hist.fill([0, 1, 10, 100], weight=[1, 2, 3, 4])
    view = hist.view(flow=True)
    np.testing.assert_allclose(view["value"], [1, 2, 3, 4])
    np.testing.assert_allclose(view["variance"], [1, 4, 9, 16])


@pytest.mark.parametrize("rotate", [True, False])
def test__fill_histograms(monkeypatch, photon_dtype, rotate):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch._density_samples = []
    event_dtype = [("azimuth_deg", "f8"), ("zenith_deg", "f8"), ("num_photons", "f8")]
    ch.events = np.zeros(1, dtype=event_dtype)
    ch.events["azimuth_deg"][0] = 0.0
    ch.events["zenith_deg"][0] = 0.0
    ch.hist = ch._set_2d_distributions(xy_maximum=1 * u.m, xy_bin=2)
    ch.hist.update(ch._set_1d_distributions(r_max=2 * u.m, bins=2))

    photons = {0: np.array([(10.0, 20.0, 0.1, 0.2, 5.0, 100.0, 1.0, 400.0)], dtype=photon_dtype)}
    telescope_positions = np.array(
        [(0.0, 0.0, 1000.0)], dtype=[("x", "f8"), ("y", "f8"), ("r", "f8")]
    )

    monkeypatch.setattr("simtools.corsika.corsika_histograms.rotate", lambda x, y, az, ze: (x, y))

    ch._fill_histograms(photons, 0, telescope_positions, rotate_photons=rotate)

    def assert_hist_filled(hist_key):
        view = ch.hist[hist_key]["histogram"].view()
        values = view["value"] if hasattr(view, "dtype") and view.dtype.names else view
        assert np.any(values > 0)

    for key in ["counts_xy", "counts_r"]:
        assert_hist_filled(key)

    if rotate:
        for key in [
            "direction_xy",
            "time_altitude",
            "wavelength_altitude",
        ]:
            assert_hist_filled(key)

    assert ch.events["num_photons"][0] > 0
    assert len(ch._density_samples) > 0


@pytest.mark.parametrize("scale", ["linear", "log", "with_units"])
def test_create_regular_axes_parametrized(scale):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    if scale == "linear":
        hist = {"x_bins": [5, 0, 10, "linear"], "y_bins": [4, -2, 2, "linear"]}
        axes = ch._create_regular_axes(hist, ["x_bins", "y_bins"])
        np.testing.assert_allclose(axes[0], np.linspace(0, 10, 6))
        np.testing.assert_allclose(axes[1], np.linspace(-2, 2, 5))
    elif scale == "log":
        hist = {"x_bins": [3, 1, 100, "log"], "y_bins": [2, 10, 100, "log"]}
        axes = ch._create_regular_axes(hist, ["x_bins", "y_bins"])
        np.testing.assert_allclose(axes[0], np.geomspace(1, 100, 4))
        np.testing.assert_allclose(axes[1], np.geomspace(10, 100, 3))
    else:  # with units
        hist = {
            "x_bins": [2, 0 * u.m, 2 * u.m, "linear"],
            "y_bins": [2, -1 * u.s, 1 * u.s, "linear"],
        }
        axes = ch._create_regular_axes(hist, ["x_bins", "y_bins"])
        np.testing.assert_allclose(axes[0], [0, 1, 2])
        np.testing.assert_allclose(axes[1], [-1, 0, 1])


def test_read_event_headers_creates_events(monkeypatch, tmp_path):
    events = [
        create_dummy_event(1, 10.0, np.deg2rad(30), np.deg2rad(45)),
        create_dummy_event(2, 20.0, np.deg2rad(60), np.deg2rad(80)),
    ]
    dummy_iact_file = create_dummy_iact_file(events)
    monkeypatch.setattr("simtools.corsika.corsika_histograms.IACTFile", dummy_iact_file)

    dummy_file = tmp_path / "dummy.iact"
    dummy_file.write_text("dummy")

    ch = CorsikaHistograms(dummy_file)
    ch._read_event_headers()

    assert ch.events.shape == (2,)
    assert ch.events["particle_id"][0] == 1
    assert ch.events["particle_id"][1] == 2
    assert np.isclose(ch.events["azimuth_deg"][0], 30)
    assert np.isclose(ch.events["zenith_deg"][1], 80)
    assert np.isclose(ch.events["num_photons"][0], 0.0)


def test_fill_runs_and_updates_hist(monkeypatch, tmp_path, photon_dtype):
    dummy_photon = np.array([(10.0, 20.0, 0.1, 0.2, 5.0, 100.0, 1.0, 400.0)], dtype=photon_dtype)
    event = create_dummy_event(
        1, 10.0, np.deg2rad(30), np.deg2rad(45), photon_bunches={0: dummy_photon}
    )
    telescope_pos = np.array([(0.0, 0.0, 1000.0)], dtype=[("x", "f8"), ("y", "f8"), ("r", "f8")])
    dummy_iact_file = create_dummy_iact_file([event], telescope_pos)

    monkeypatch.setattr("simtools.corsika.corsika_histograms.IACTFile", dummy_iact_file)
    monkeypatch.setattr("simtools.corsika.corsika_histograms.rotate", lambda x, y, az, ze: (x, y))

    dummy_file = tmp_path / "dummy.iact"
    dummy_file.write_text("dummy")

    ch = CorsikaHistograms(dummy_file)
    ch.fill()

    assert ch.events["num_photons"][0] == pytest.approx(1.0)
    counts = ch.hist["counts_xy"]
    x_bin = np.searchsorted(counts["x_bin_edges"][0], 0.1, side="right") - 1
    y_bin = np.searchsorted(counts["y_bin_edges"][0], 0.2, side="right") - 1
    assert counts["hist_values"][0, y_bin, x_bin] == pytest.approx(1.0)
    assert counts["uncertainties"][0, y_bin, x_bin] == pytest.approx(1.0)
    assert counts["hist_values"].sum() == pytest.approx(1.0)


def _photon_histograms(monkeypatch, tmp_test_directory, events, telescopes, normalization):
    """Return filled histograms for a dummy CORSIKA IACT file."""
    telescope_pos = np.array(telescopes, dtype=[("x", "f8"), ("y", "f8"), ("r", "f8")])
    monkeypatch.setattr(
        "simtools.corsika.corsika_histograms.IACTFile",
        create_dummy_iact_file(events, telescope_pos),
    )
    dummy_file = Path(tmp_test_directory) / "dummy.iact"
    dummy_file.touch()
    histograms = CorsikaHistograms(dummy_file, normalization_method=normalization)
    histograms.fill()
    return histograms


def test_photons_are_assigned_by_telescope_index(monkeypatch, tmp_test_directory, photon_dtype):
    """Telescope 0 has no photons and is missing in the event."""
    photons = np.array([(50010.0, 20.0, 0.1, 0.2, 5.0, 100.0, 4.0, 400.0)], dtype=photon_dtype)
    event = create_dummy_event(1, 10.0, 0.0, 0.0, photon_bunches={1: photons})
    ch = _photon_histograms(
        monkeypatch, tmp_test_directory, [event], [(0, 0, 100), (50000, 0, 100)], "per-telescope"
    )

    assert [sample["density"] for sample in ch._density_samples] == pytest.approx([0, 4 / np.pi])
    counts = ch.hist["counts_r"]
    assert counts["hist_values"][0, 0] == pytest.approx(4)


@pytest.mark.parametrize("n_empty", [0, 1, 3])
def test_per_bin_density_is_normalized_by_events(
    monkeypatch, tmp_test_directory, photon_dtype, n_empty
):
    photons = np.array([(10.0, 20.0, 0.1, 0.2, 5.0, 100.0, 8.0, 400.0)], dtype=photon_dtype)
    n_filled = 2
    events = [
        create_dummy_event(1, 10.0, 0.0, 0.0, photon_bunches={0: bunches})
        for bunches in [photons] * n_filled + [photons[:0]] * n_empty
    ]
    ch = _photon_histograms(monkeypatch, tmp_test_directory, events, [(0, 0, 100)], "per-bin")

    n_events = n_filled + n_empty
    for key, area in (("density_xy_from_counts", 20.0**2), ("density_r_from_counts", np.pi * 400)):
        density = ch.hist[key]
        assert density["hist_values"].sum() == pytest.approx(16 / area / n_events)
        assert density["uncertainties"].sum() == pytest.approx(np.sqrt(128) / area / n_events)


def test_photons_per_event_with_empty_events(monkeypatch, tmp_test_directory, photon_dtype, caplog):
    photons = np.zeros(1, dtype=photon_dtype)
    bunches = []
    for number in (0, 1000, 20000):
        photons["photons"] = number
        bunches.append(photons.copy())
    events = [create_dummy_event(1, 10.0, 0.0, 0.0, photon_bunches={0: b}) for b in bunches]
    ch = _photon_histograms(monkeypatch, tmp_test_directory, events, [(0, 0, 100)], "per-telescope")

    hist = ch.hist["num_photons"]
    assert hist["hist_values"].sum() == 2
    assert hist["x_bin_edges"][0, [0, -1]] == pytest.approx([1000, 20000])
    assert "1 of 3 events with num_photons=0" in caplog.text


@pytest.mark.parametrize("photon_numbers", [(1234.5,), (1234.5, 1234.5), (3.3, 8191.7, 20000.1)])
def test_photons_per_event_includes_lowest_and_highest_value(
    monkeypatch, tmp_test_directory, photon_dtype, photon_numbers
):
    events = []
    for number in photon_numbers:
        photons = np.zeros(1, dtype=photon_dtype)
        photons["photons"] = number
        events.append(create_dummy_event(1, 10.0, 0.0, 0.0, photon_bunches={0: photons}))
    ch = _photon_histograms(monkeypatch, tmp_test_directory, events, [(0, 0, 100)], "per-telescope")

    assert ch.hist["num_photons"]["hist_values"].sum() == len(photon_numbers)


def test_photons_per_event_without_any_photons(monkeypatch, tmp_test_directory, photon_dtype):
    event = create_dummy_event(
        1, 10.0, 0.0, 0.0, photon_bunches={0: np.zeros(0, dtype=photon_dtype)}
    )
    ch = _photon_histograms(
        monkeypatch, tmp_test_directory, [event], [(0, 0, 100)], "per-telescope"
    )

    hist = ch.hist["num_photons"]
    assert hist["hist_values"].sum() == 0
    assert np.all(np.isfinite(hist["x_bin_edges"]))


def test_fill_rejects_file_without_events(monkeypatch, tmp_test_directory):
    with pytest.raises(ValueError, match=r"No events found in .*dummy\.iact"):
        _photon_histograms(monkeypatch, tmp_test_directory, [], [(0, 0, 100)], "per-telescope")


@pytest.mark.parametrize(
    ("start", "stop", "expected"),
    [(100, 10000, (100, 10000)), (100, None, (100, 1000)), (0, 50, (5, 50)), (0, None, (1, 10))],
)
def test_empty_logarithmic_histogram_keeps_explicit_bounds(start, stop, expected):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch._logger = logging.getLogger(__name__)
    ch.events = np.zeros(2, dtype=[("num_photons", "f8")])
    counts, edges, uncertainties = ch.get_hist_1d_projection(
        "num_photons", {"x_bins": [5, start, stop, "log"]}
    )
    np.testing.assert_allclose(counts, np.zeros((1, 5)))
    np.testing.assert_allclose(uncertainties, np.zeros((1, 5)))
    np.testing.assert_allclose(edges, [np.geomspace(*expected, 6)])


def test_corsika_histograms_init_file_not_exists(tmp_path):
    non_existing_file = tmp_path / "notfound.iact"
    with pytest.raises(FileNotFoundError):
        CorsikaHistograms(non_existing_file)


def test_get_hist_1d_projection_weighted_hist():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    hist = {
        "x_bins": [5, 0, 5, "linear"],
        "histogram": _WeightedHistogram([np.linspace(0, 5, 6)]),
    }
    # Fill histogram with values
    hist["histogram"].fill([0, 1, 2, 3, 4], weight=np.ones(5))
    result = ch.get_hist_1d_projection("dummy", hist)
    counts, edges, uncertainties = result
    assert counts.shape == (1, 5)
    assert edges.shape == (1, 6)
    np.testing.assert_allclose(uncertainties, [[1, 1, 1, 1, 1]])
    assert np.sum(counts) == 5


def test_get_hist_1d_projection_2d_projection():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    hist_2d = _WeightedHistogram([np.arange(4), np.arange(3)])
    hist_2d.fill([0], [0], weight=[1])
    hist_2d.fill([1], [1], weight=[1])
    ch.hist = {"test_2d": {"histogram": hist_2d}}
    hist = {"projection": ["test_2d", "x"]}
    result = ch.get_hist_1d_projection("dummy", hist)
    counts, edges, uncertainties = result
    assert counts.shape[1] == 3
    assert edges.shape[1] == 4
    np.testing.assert_allclose(uncertainties, [[1, 1, 0]])
    assert np.sum(counts) == 2


def test_get_hist_1d_projection_projection_none_no_events(monkeypatch):
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    if hasattr(ch, "events"):
        delattr(ch, "events")
    hist = {"projection": None}
    # Should not raise, just skip the numpy histogram branch
    result = ch.get_hist_1d_projection("dummy", hist)
    assert isinstance(result, tuple)
    assert len(result) == 3


def test__check_for_all_attributes_no_dtype():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)

    class DummyView:
        pass

    view = DummyView()
    assert ch._check_for_all_attributes(view) is False


def test_filter_density_histograms_per_bin():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.normalization_method = "per-bin"
    ch.hist = {
        "density_xy": {"is_1d": False},
        "density_x": {"is_1d": True},
        "density_y": {"is_1d": True},
        "density_r": {"is_1d": True},
        "density_xy_from_counts": {"is_1d": False},
        "density_r_from_counts": {"is_1d": True},
        "counts_xy": {"is_1d": False},
    }
    ch._filter_density_histograms()
    assert "density_xy" not in ch.hist
    assert "density_x" not in ch.hist
    assert "density_y" not in ch.hist
    assert "density_r" not in ch.hist
    assert "density_xy_from_counts" in ch.hist
    assert "density_r_from_counts" in ch.hist
    assert "counts_xy" in ch.hist


def test_filter_density_histograms_invalid_method():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.normalization_method = "invalid-method"
    ch.hist = {"density_xy": {"is_1d": False}}
    with pytest.raises(ValueError, match="Unknown normalization_method"):
        ch._filter_density_histograms()


def test_filter_density_histograms_missing_keys():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)
    ch.normalization_method = "per-telescope"
    ch.hist = {
        "counts_xy": {"is_1d": False},
        "density_xy": {"is_1d": False},
    }
    ch._filter_density_histograms()
    assert "density_xy" in ch.hist
    assert "counts_xy" in ch.hist


def test_density_and_unc_with_double_storage():
    ch = CorsikaHistograms.__new__(CorsikaHistograms)

    view = np.array([5, 10, 15])
    areas = np.array([2.0, 2.0, 2.0])

    density, unc = ch._density_and_unc(view, areas)

    expected_density = view / areas
    expected_unc = np.sqrt(view) / areas

    np.testing.assert_allclose(density, expected_density)
    np.testing.assert_allclose(unc, expected_unc)
