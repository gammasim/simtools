"""Tests for the in-process camera-efficiency calculator."""

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable, Table

from simtools.camera.camera_efficiency_calculator import (
    CameraEfficiencyCalculator,
    _atmospheric_transmission,
    _column_values,
    _emission_altitude,
    _interpolate,
    _is_dual_mirror,
    _is_parabolic_dish,
    _nearest,
    _parameter_table,
    _same_table_source,
    _spectral_curve,
    _table_from_file,
    _weights,
)

_FACETS_PATH = "telescope.optics.primary.segmented.facets"
_LIGHTGUIDE_ANGLE_PATH = "telescope.camera.pixels.lightguide_response.incidence_angle"
_LIGHTGUIDE_WAVELENGTH_PATH = "telescope.camera.pixels.lightguide_response.wavelength"
_NSB_CORRECTION_PATH = "software.sim_telarray.correct_nsb_for_altitude"
_QE_PATH = "telescope.camera.photodetector.detection_efficiency"
_MIRROR_REFLECTIVITY_PATH = "telescope.optics.primary.reflectivity"
_PRIMARY_INCIDENCE_PATH = "telescope.optics.primary.incidence_angle"
_SECONDARY_INCIDENCE_PATH = "telescope.optics.secondary.incidence_angle"
_CAMERA_FILTER_PATH = "telescope.camera.entrance.window.filter.transmission"
_CAMERA_FILTER_INCIDENCE_PATH = "telescope.camera.entrance.window.filter.incidence_angle"


def _profile(bottom_thickness=1000.0):
    return Table(
        {
            "altitude": [0.0, 10.0] * u.km,
            "thickness": [bottom_thickness, 0.0] * (u.g / u.cm**2),
        }
    )


def _incidence_table(fractions):
    return Table({"incidence_angle": [0.0, 10.0] * u.deg, "fraction": fractions})


class _TableSource:
    """Serve one table for any parameter path (the table access of a model)."""

    def __init__(self, table):
        self._table = table

    def table(self, _path):
        return self._table


def _weighting_model(fractions=(0.25, 0.75)):
    return _TableSource(_incidence_table(list(fractions)))


class _InMemoryTelescopeModel:
    """Dict-backed stand-in for a telescope model; parameter tables are read from ECSV files."""

    def __init__(self):
        self._values = {}

    def has(self, path):
        return path in self._values

    def set_value(self, path, value):
        self._values[path] = value

    def table(self, path, field="table"):
        return Table.read(self._values[path][field], format="ascii.ecsv")


@pytest.fixture
def telescope_model_mst():
    """In-memory telescope model; the parameter tables are set by the tests."""
    return _InMemoryTelescopeModel()


@pytest.fixture
def telescope_model_sst():
    """In-memory telescope model; the parameter tables are set by the tests."""
    return _InMemoryTelescopeModel()


def _set_table(model, path, table, directory):
    """Write a table to the directory and reference it from the model parameter."""
    file_path = Path(directory) / f"{path.replace('.', '_')}.ecsv"
    table.write(file_path, format="ascii.ecsv", overwrite=True)
    model.set_value(path, {"table": str(file_path)})


def test_column_values_handles_quantity_table_columns():
    table = QTable({"wavelength": [400.0, 500.0] * u.nm})
    np.testing.assert_allclose(_column_values(table, "wavelength", u.nm), [400.0, 500.0])


def test_interpolation_helpers():
    np.testing.assert_allclose(
        _interpolate([10.0, 0.0], [2.0, 1.0], [-1.0, 5.0, 20.0]), [1.0, 1.5, 2.0]
    )
    np.testing.assert_allclose(
        _interpolate([0.0, 10.0], [1.0, 2.0], [-1.0, 5.0, 11.0], clip=True), [0.0, 1.5, 0.0]
    )
    np.testing.assert_array_equal(_interpolate([], [], [400.0]), [0.0])
    np.testing.assert_array_equal(_nearest([], [], [10.0]), [0.0])


def test_same_table_source_compares_loaded_table_metadata(tmp_test_directory):
    source = Path(tmp_test_directory) / "lightguide.dat"
    first = Table(meta={"File": source})
    second = Table(meta={"File": source})
    different = Table(meta={"File": Path(tmp_test_directory) / "other.dat"})

    assert _same_table_source(first, second)
    assert not _same_table_source(first, different)
    assert not _same_table_source(first, Table())


def test_parameter_table_reads_model_table(telescope_model_mst, tmp_test_directory):
    _set_table(
        telescope_model_mst,
        _QE_PATH,
        Table({"wavelength": [300.0, 400.0] * u.nm, "efficiency": [0.2, 0.3]}),
        tmp_test_directory,
    )
    table = _parameter_table(telescope_model_mst, _QE_PATH)
    assert {"wavelength", "efficiency"} <= set(table.colnames)
    assert len(table) > 0


def test_table_from_file_accepts_tables_and_reads_paths(tmp_test_directory):
    table = Table()
    assert _table_from_file(table) is table

    source = Path(tmp_test_directory) / "nsb.ecsv"
    Table({"wavelength": [400.0], "flux": [1.0]}).write(source, format="ascii.ecsv")
    assert len(_table_from_file(source)) == 1


def test_weights_rejects_invalid_distribution_table():
    source = _TableSource(Table({"incidence_angle": [0.0]}))

    with pytest.raises(ValueError, match="Invalid incidence-angle"):
        _weights(source, "incidence")


def test_spectral_curve_weighting_and_candidates():
    angle_table = Table(
        {
            "wavelength": [400.0, 400.0, 500.0, 500.0] * u.nm,
            "incidence_angle": [0.0, 10.0, 0.0, 10.0] * u.deg,
            "efficiency": [0.8, 0.4, 0.6, 0.2],
        }
    )
    result = _spectral_curve(
        angle_table,
        np.array([400.0, 500.0]),
        model=_weighting_model(),
        weighting_parameter="incidence",
    )
    np.testing.assert_allclose(result, [0.5, 0.3])

    unweighted = _spectral_curve(
        angle_table, np.array([400.0, 500.0]), candidates=("transmission", "efficiency")
    )
    np.testing.assert_allclose(unweighted, [0.6, 0.4])


def test_spectral_curve_weights_angle_groups_in_original_order():
    table = Table(
        {
            "wavelength": [400.0, 400.0, 500.0, 500.0] * u.nm,
            "incidence_angle": [0.0, 10.0, 10.0, 0.0] * u.deg,
            "efficiency": [0.8, 0.4, 0.2, 0.6],
        }
    )
    result = _spectral_curve(
        table, np.array([400.0, 500.0]), model=_weighting_model(), weighting_parameter="incidence"
    )
    np.testing.assert_allclose(result, [0.5, 0.3])


def test_spectral_curve_averages_rpol_columns():
    table = Table(
        {
            "wavelength": [400.0, 500.0] * u.nm,
            "transmission_0deg": [0.8, 0.6],
            "transmission_10deg": [0.4, 0.2],
        }
    )
    result = _spectral_curve(
        table,
        np.array([400.0, 500.0]),
        model=_weighting_model(),
        weighting_parameter="incidence",
        candidates=("transmission", "efficiency"),
    )
    np.testing.assert_allclose(result, [0.5, 0.3])


def test_spectral_curve_uses_nearest_incidence_weight():
    table = Table(
        {
            "wavelength": [400.0, 400.0] * u.nm,
            "incidence_angle": [0.0, 10.0] * u.deg,
            "efficiency": [0.8, 0.4],
        }
    )
    result = _spectral_curve(
        table, np.array([400.0]), model=_weighting_model(), weighting_parameter="incidence"
    )
    assert result[0] == pytest.approx(0.5)


def test_spectral_curve_rejects_invalid_tables():
    with pytest.raises(ValueError, match="efficiency"):
        _spectral_curve(Table({"wavelength": [400.0] * u.nm}), np.array([400.0]))

    incomplete = Table(
        {
            "wavelength": [400.0, 400.0, 500.0] * u.nm,
            "incidence_angle": [0.0, 10.0, 0.0] * u.deg,
            "efficiency": [0.8, 0.4, 0.6],
        }
    )
    with pytest.raises(ValueError, match="every incidence angle"):
        _spectral_curve(incomplete, np.array([400.0, 500.0]))


def test_camera_filter_uses_photon_incident_angle_distribution(
    telescope_model_sst, tmp_test_directory
):
    _set_table(
        telescope_model_sst,
        _CAMERA_FILTER_PATH,
        Table(
            {
                "wavelength": [400.0, 400.0] * u.nm,
                "incidence_angle": [0.0, 10.0] * u.deg,
                "transmission": [0.8, 0.4],
            }
        ),
        tmp_test_directory,
    )
    _set_table(
        telescope_model_sst,
        _CAMERA_FILTER_INCIDENCE_PATH,
        _incidence_table([0.25, 0.75]),
        tmp_test_directory,
    )
    result = CameraEfficiencyCalculator(telescope_model_sst, None)._camera_filter(np.array([400.0]))
    assert result[0] == pytest.approx(0.5)


def test_atmospheric_transmission_uses_log_altitude():
    table = Table(
        {
            "wavelength": [400.0, 400.0] * u.nm,
            "altitude": [1.0, 10.0] * u.km,
            "extinction": [2.0, 0.0],
        }
    )
    result = _atmospheric_transmission(table, np.array([350.0, 400.0]), 10.0**0.5, 2.0)
    np.testing.assert_allclose(result, [np.exp(-2.0), np.exp(-2.0)], rtol=1e-12)
    np.testing.assert_allclose(_atmospheric_transmission(table, [400.0], 0.5, 1.0), [0.0])


def test_emission_altitude_scales_xmax_by_airmass():
    profile = Table(
        {"altitude": [0.0, 10.0] * u.km, "thickness": [1000.0, 100.0] * (u.g / u.cm**2)}
    )
    assert _emission_altitude(profile, 500.0, 2.0) == pytest.approx(6.0206, rel=1e-4)
    assert _emission_altitude(profile, 2000.0, 1.0) == pytest.approx(0.0)


def test_emission_altitude_rejects_profile_without_positive_depth():
    with pytest.raises(ValueError, match="positive thickness"):
        _emission_altitude(_profile(bottom_thickness=0.0), 300.0, 1.0)


@pytest.mark.parametrize("zenith_angle", [-0.1, 90.0, 100.0, np.nan, np.inf])
def test_camera_efficiency_rejects_invalid_secant_zenith(zenith_angle):
    calculator = CameraEfficiencyCalculator(None, None, zenith_angle=zenith_angle)
    with pytest.raises(ValueError, match=r"range \[0, 90\)"):
        calculator.calculate()


def test_camera_efficiency_accepts_zenith_below_horizon(mocker):
    calculator = CameraEfficiencyCalculator(None, None, zenith_angle=89.9)
    mocker.patch.object(calculator, "_optical_efficiency", return_value={})
    mocker.patch("simtools.camera.camera_efficiency_calculator._parameter_table", return_value={})
    mock_emission = mocker.patch(
        "simtools.camera.camera_efficiency_calculator._emission_altitude", return_value=1.0
    )
    mocker.patch(
        "simtools.camera.camera_efficiency_calculator._atmospheric_transmission",
        return_value=np.array([1.0]),
    )
    mocker.patch.object(calculator, "_nsb_values", return_value={})
    mocker.patch.object(calculator, "_result_table", return_value={})

    calculator.calculate()

    assert np.isfinite(mock_emission.call_args.args[2])
    assert mock_emission.call_args.args[2] > 0


def test_dual_mirror_reflectivity_uses_both_incidence_distributions(
    telescope_model_sst, tmp_test_directory
):
    _set_table(
        telescope_model_sst,
        _MIRROR_REFLECTIVITY_PATH,
        Table(
            {
                "wavelength": [200.0, 200.0, 1000.0, 1000.0] * u.nm,
                "incidence_angle": [0.0, 10.0, 0.0, 10.0] * u.deg,
                "reflectivity": [0.8, 0.4, 0.8, 0.4],
            }
        ),
        tmp_test_directory,
    )
    _set_table(
        telescope_model_sst,
        _PRIMARY_INCIDENCE_PATH,
        _incidence_table([1.0, 0.0]),
        tmp_test_directory,
    )
    _set_table(
        telescope_model_sst,
        _SECONDARY_INCIDENCE_PATH,
        _incidence_table([0.0, 1.0]),
        tmp_test_directory,
    )
    calculator = CameraEfficiencyCalculator(telescope_model_sst, None)
    wavelengths = np.array([200.0])

    assert calculator._mirror_reflection(wavelengths, dual_mirror=False)[0] == pytest.approx(0.8)
    assert calculator._mirror_reflection(wavelengths, dual_mirror=True)[0] == pytest.approx(
        0.8 * 0.4
    )


def test_result_table_combines_efficiency_components(mocker):
    telescope_model = mocker.MagicMock()
    telescope_model.camera.get_pixel_shape.return_value = 1
    telescope_model.camera.get_pixel_diameter.return_value = 10.0
    telescope_model.get_telescope_effective_focal_length.return_value = 28.0
    wavelengths = np.arange(200.0, 1001.0)
    qe = np.full_like(wavelengths, 0.3)
    funnel = np.full_like(wavelengths, 0.5)
    efficiency = qe * 0.8 * 0.9 * funnel
    optical = {
        "qe": qe,
        "reflection": np.full_like(wavelengths, 0.8),
        "telescope_transmission": 0.9,
        "filter": np.ones_like(wavelengths),
        "funnel": funnel,
        "efficiency": efficiency,
        "mirror_area": 100.0,
        "edge": 40.0,
    }
    atmosphere = np.full_like(wavelengths, 0.5)
    nsb = {key: np.ones_like(wavelengths) for key in ("original", "correction", "site")}

    table = CameraEfficiencyCalculator(telescope_model, None)._result_table(
        wavelengths, optical, atmosphere, nsb
    )

    assert len(table) == len(wavelengths)
    assert table.colnames[:3] == ["wl", "eff", "eff_atm"]
    assert all(table[name].description for name in table.colnames)
    assert table["wl"].description == "Wavelength in nm."
    assert table["pixel"].description == "Lightguide collection efficiency."
    np.testing.assert_allclose(table["eff"], efficiency)
    np.testing.assert_allclose(table["eff_atm"], efficiency * 0.5)
    assert table["masts"][0] == pytest.approx(0.9)
    assert table.meta["mirror_area"] == pytest.approx(100.0)
    assert table.meta["mirror_edge_angle"] == pytest.approx(40.0)


class _OpticsModel(_InMemoryTelescopeModel):
    """In-memory model that also serves record values and quantities."""

    def __init__(self, focal_length_m=10.0):
        super().__init__()
        self._focal_length_m = focal_length_m
        self.camera = SimpleNamespace(get_pixel_shape=lambda: 1, get_pixel_diameter=lambda: 5.0)

    def value(self, path):
        return self._values[path]

    def quantity(self, path, field=None):
        node = self._values[path]
        return u.Quantity(node[field]["value"] if field else node["value"], "m")

    def get_telescope_effective_focal_length(self, unit, from_parameters):
        return self._focal_length_m


_SHAPE_CODES = {"circle": 0.0, "square": 2.0, "hexagon": 3.0}


def _facets(shape=("circle", "square", "hexagon"), with_z=False):
    columns = {
        "mirror_x": [0.0, 100.0, 0.0] * u.cm,
        "mirror_y": [0.0, 0.0, 200.0] * u.cm,
        "mirror_diameter": [120.0, 120.0, 120.0] * u.cm,
        "shape_type": [_SHAPE_CODES[name] for name in shape],
    }
    if with_z:
        columns["mirror_z"] = [0.0, 1.0, 2.0] * u.cm
    return Table(columns)


def test_mirror_type_helpers():
    model = _OpticsModel()
    model.set_value("telescope.optics.type", {"selected": "dual_mirror"})
    model.set_value("telescope.optics.primary.segmented.dish", {"shape": "parabolic"})
    assert _is_dual_mirror(model) is True
    assert _is_parabolic_dish(model) is True
    model.set_value("telescope.optics.type", {"selected": "single_mirror"})
    model.set_value("telescope.optics.primary.segmented.dish", {"shape": "spherical"})
    assert _is_dual_mirror(model) is False
    assert _is_parabolic_dish(model) is False


@pytest.mark.parametrize(
    ("optics", "shape", "expected"),
    [("dual_mirror", "x", 4.0), ("single_mirror", "parabolic", 24.0), ("single_mirror", "s", 12.0)],
)
def test_curvature_radius(optics, shape, expected):
    model = _OpticsModel()
    model.set_value("telescope.optics.type", {"selected": optics})
    model.set_value(
        "telescope.optics.primary.segmented.dish", {"shape": shape, "shape_length": {"value": 12.0}}
    )
    model.set_value("telescope.optics.primary.aspheric.diameter", {"value": 4.0})
    assert CameraEfficiencyCalculator(model, None)._curvature_radius() == pytest.approx(expected)


@pytest.mark.parametrize("with_z", [False, True])
def test_mirror_geometry_area_and_edge(with_z):
    model = _OpticsModel(focal_length_m=10.0)
    model.set_value("telescope.optics.type", {"selected": "single_mirror"})
    model.set_value(
        "telescope.optics.primary.segmented.dish",
        {"shape": "spherical", "shape_length": {"value": 20.0}},
    )
    calculator = CameraEfficiencyCalculator(model, None)
    angle = np.array([0.0, 30.0])
    area, funnel, edge = calculator._mirror_geometry(
        _facets(with_z=with_z), angle, np.array([1.0, 0.5])
    )
    nominal = np.pi / 4 * 1.2**2 + 1.2**2 + 0.5 * np.sqrt(3) * 1.2**2
    assert nominal * 0.99 < area <= nominal
    assert 0.5 < funnel < 1.0
    assert edge == pytest.approx(np.degrees(np.arctan2(2.0 + 0.6, 10.0)), rel=0.05)


def test_mirror_geometry_single_mirror_at_centre_has_unit_funnel():
    model = _OpticsModel()
    model.set_value("telescope.optics.type", {"selected": "single_mirror"})
    model.set_value(
        "telescope.optics.primary.segmented.dish",
        {"shape": "spherical", "shape_length": {"value": 20.0}},
    )
    centre = Table(
        {
            "mirror_x": [0.0] * u.cm,
            "mirror_y": [0.0] * u.cm,
            "mirror_diameter": [100.0] * u.cm,
            "shape_type": [0.0],
        }
    )
    _, funnel, _ = CameraEfficiencyCalculator(model, None)._mirror_geometry(
        centre, np.array([0.0, 30.0]), np.array([0.7, 0.5])
    )
    assert funnel == pytest.approx(1.0)


def _funnel_model(tmp_test_directory, wavelength_table=None):
    model = _OpticsModel()
    model.set_value("telescope.optics.type", {"selected": "single_mirror"})
    model.set_value(
        "telescope.optics.primary.segmented.dish",
        {"shape": "spherical", "shape_length": {"value": 20.0}},
    )
    _set_table(model, _FACETS_PATH, _facets(), tmp_test_directory)
    _set_table(
        model,
        _LIGHTGUIDE_ANGLE_PATH,
        Table({"incidence_angle": [0.0, 30.0] * u.deg, "efficiency": [1.0, 0.5]}),
        tmp_test_directory,
    )
    if wavelength_table is not None:
        _set_table(model, _LIGHTGUIDE_WAVELENGTH_PATH, wavelength_table, tmp_test_directory)
    return model


def test_funnel_efficiency_without_wavelength_dependence(tmp_test_directory):
    model = _funnel_model(tmp_test_directory)
    wavelengths = np.array([300.0, 400.0, 500.0])
    area, funnel, edge = CameraEfficiencyCalculator(model, None)._funnel_efficiency(wavelengths)
    assert area > 0.0
    assert edge > 0.0
    assert funnel == pytest.approx(np.full(3, funnel[0]))


def test_funnel_efficiency_applies_wavelength_dependence(tmp_test_directory):
    wavelength_table = Table({"wavelength": [200.0, 1000.0] * u.nm, "efficiency": [0.5, 0.5]})
    plain = _funnel_model(tmp_test_directory)
    scaled = _funnel_model(tmp_test_directory, wavelength_table)
    wavelengths = np.array([400.0])
    reference = CameraEfficiencyCalculator(plain, None)._funnel_efficiency(wavelengths)[1]
    result = CameraEfficiencyCalculator(scaled, None)._funnel_efficiency(wavelengths)[1]
    assert result == pytest.approx(0.5 * reference)


def test_funnel_efficiency_ignores_wavelength_table_from_angle_table(tmp_test_directory):
    angle_file = Path(tmp_test_directory) / "lightguide.ecsv"
    both = Table({"incidence_angle": [0.0, 30.0] * u.deg, "efficiency": [1.0, 0.5]})
    both.write(angle_file, format="ascii.ecsv", overwrite=True)
    model = _funnel_model(tmp_test_directory)
    model.set_value(_LIGHTGUIDE_WAVELENGTH_PATH, {"table": str(angle_file)})
    model.set_value(_LIGHTGUIDE_ANGLE_PATH, {"table": str(angle_file)})
    model.table = lambda path, field="table": (
        Table.read(model._values[path][field], format="ascii.ecsv")
        if path == _FACETS_PATH
        else _with_source(angle_file)
    )
    wavelengths = np.array([400.0])
    funnel = CameraEfficiencyCalculator(model, None)._funnel_efficiency(wavelengths)[1]
    assert 0.5 < funnel[0] <= 1.0


def _with_source(angle_file):
    table = Table.read(angle_file, format="ascii.ecsv")
    table.meta["File"] = str(angle_file)
    return table


def test_optical_efficiency_combines_components(tmp_test_directory):
    model = _funnel_model(tmp_test_directory)
    flat = Table({"wavelength": [200.0, 1000.0] * u.nm, "efficiency": [0.4, 0.4]})
    _set_table(model, _QE_PATH, flat, tmp_test_directory)
    _set_table(
        model,
        _MIRROR_REFLECTIVITY_PATH,
        Table({"wavelength": [200.0, 1000.0] * u.nm, "reflectivity": [0.9, 0.9]}),
        tmp_test_directory,
    )
    model.set_value(
        "telescope.optics.obscuration.parametrised.transmission", {"on_axis": {"value": 0.8}}
    )
    model.quantity = lambda path, field=None: u.Quantity(
        model._values[path][field]["value"] if field else model._values[path]["value"], "m"
    )
    model.set_value("telescope.camera.entrance.transmission", {"value": 0.5})
    result = CameraEfficiencyCalculator(model, None)._optical_efficiency(np.array([400.0]))
    funnel = result["funnel"][0]
    assert result["qe"][0] == pytest.approx(0.4)
    assert result["reflection"][0] == pytest.approx(0.9)
    assert result["filter"][0] == pytest.approx(0.5)
    assert result["efficiency"][0] == pytest.approx(0.4 * 0.9 * 0.8 * 0.5 * funnel)
    assert result["edge"] > 0.0


def _atmosphere(extinction):
    return Table(
        {
            "wavelength": [300.0, 300.0, 600.0, 600.0] * u.nm,
            "altitude": [2.0, 10.0, 2.0, 10.0] * u.km,
            "extinction": extinction,
        }
    )


def _site_with_spectrum(spectrum):
    return _TableSource(spectrum)


def test_nsb_values_from_site_model_spectrum():
    spectrum = Table(
        {
            "wavelength": [300.0, 700.0] * u.nm,
            "differential_photon_rate": [1.0, 3.0],
        }
    )
    calculator = CameraEfficiencyCalculator(
        _TableSource(_atmosphere([0.1, 0.0, 0.1, 0.0])),
        _site_with_spectrum(spectrum),
        skip_correction_to_nsb_spectrum=True,
    )
    wavelengths = np.array([300.0, 500.0, 700.0])
    nsb = calculator._nsb_values(_atmosphere([0.1, 0.0, 0.1, 0.0]), wavelengths, 2.0)
    assert nsb["original"] == pytest.approx([1.0, 2.0, 3.0])
    assert nsb["correction"] == pytest.approx(1.0)
    assert nsb["site"] == pytest.approx(nsb["original"] * (0.4 + 0.6 * 2.0))


def test_nsb_values_from_file_rescale_per_wavelength_columns(tmp_test_directory):
    spectrum = Table({"wavelength": [300.0, 700.0] * u.nm, "nsb_lam": [1.0, 1.0]})
    spectrum_file = Path(tmp_test_directory) / "nsb.ecsv"
    spectrum.write(spectrum_file, format="ascii.ecsv", overwrite=True)
    calculator = CameraEfficiencyCalculator(
        None, None, nsb_spectrum=spectrum_file, skip_correction_to_nsb_spectrum=True
    )
    nsb = calculator._nsb_values(None, np.array([642.0]), 1.0)
    assert nsb["original"] == pytest.approx([1.0])


@pytest.mark.parametrize("with_correction_table", [False, True])
def test_nsb_correction_uses_atmosphere_ratios(with_correction_table, tmp_test_directory):
    model = _InMemoryTelescopeModel()
    site_atmosphere = _atmosphere([0.2, 0.1, 0.2, 0.1])
    if with_correction_table:
        _set_table(
            model, _NSB_CORRECTION_PATH, _atmosphere([0.1, 0.05, 0.1, 0.05]), tmp_test_directory
        )
    calculator = CameraEfficiencyCalculator(model, None)
    wavelengths = np.array([300.0, 600.0])
    correction = calculator._nsb_correction(site_atmosphere, wavelengths, 1.5)
    assert correction.shape == wavelengths.shape
    assert np.all(np.isfinite(correction))
    if not with_correction_table:
        vertical_ratio = 1.0
        inclined = _atmospheric_transmission(site_atmosphere, wavelengths, 100.0, 1.5)
        vertical = _atmospheric_transmission(site_atmosphere, wavelengths, 120.0, 1.0)
        assert correction == pytest.approx(vertical_ratio * (inclined / vertical) ** 0.4)


def test_nsb_correction_can_be_skipped():
    calculator = CameraEfficiencyCalculator(None, None, skip_correction_to_nsb_spectrum=True)
    assert calculator._nsb_correction(None, np.array([300.0, 400.0]), 2.0) == pytest.approx(1.0)


def test_spectral_curve_columns_requires_angle_columns():
    table = Table({"wavelength": [300.0, 400.0] * u.nm, "other": [1.0, 2.0]})
    with pytest.raises(ValueError, match="does not contain any of"):
        _spectral_curve(table, np.array([350.0]))


def test_angle_averaged_curve_with_unequal_slices_raises():
    table = Table(
        {
            "wavelength": [400.0, 400.0, 500.0] * u.nm,
            "incidence_angle": [0.0, 10.0, 0.0] * u.deg,
            "efficiency": [0.8, 0.4, 0.8],
        }
    )
    with pytest.raises(ValueError, match="every incidence angle"):
        _spectral_curve(table, np.array([400.0]))
