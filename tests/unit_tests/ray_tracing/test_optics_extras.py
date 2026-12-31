from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.io import science_products
from simtools.ray_tracing import optics_extras


def _image(time, incidence, d68=2.0):
    image = MagicMock()
    image.photon_time_ns = np.asarray(time)
    image.photon_incidence_deg = np.asarray(incidence)
    image.get_psf.return_value = d68
    return image


def _models(mirror_class):
    telescope = MagicMock(site="North")
    telescope.name = "LSTN-01"
    telescope.get_parameter_value.return_value = mirror_class
    return telescope, MagicMock()


def _context(path, test=False):
    args = {"zenith_angle": 20 * u.deg, "source_distance": 10 * u.km, "test": test}
    paths = SimpleNamespace(get_output_directory=lambda: Path(path))
    return SimpleNamespace(args=args, paths=paths)


@pytest.fixture
def ray():
    return SimpleNamespace(
        psf_images={
            (0.0, 0.0): _image([10.0, 12.0], [14.0, 16.0]),
            (1.0, 0.0): _image([12.0, 16.0], [15.0, 19.0], d68=3.0),
        }
    )


def test_export_single_mirror(ray, tmp_test_directory):
    path = optics_extras.export(ray, *_models(1), "label", _context(tmp_test_directory))

    table = science_products.read_optics_extras_file(path)
    assert path.name == "optics_extras_North_LSTN-01_label.ecsv"
    assert table[(1.0, 0.0)] == pytest.approx(
        {
            "d68": 3.0,
            "time_rms": 2.0,
            "time_delay": 3.0,
            "incidence_focal_mean": 17.0,
            "incidence_focal_rms": 2.0,
        }
    )
    assert table[(0.0, 0.0)]["time_delay"] == pytest.approx(0.0)


def test_export_without_on_axis_image(ray, tmp_test_directory):
    del ray.psf_images[(0.0, 0.0)]

    path = optics_extras.export(ray, *_models(1), "label", _context(tmp_test_directory))

    assert np.isnan(science_products.read_optics_extras_file(path)[(1.0, 0.0)]["time_delay"])


def test_export_without_arrival_times(ray, tmp_test_directory):
    ray.psf_images[(1.0, 0.0)].photon_time_ns = None

    with pytest.raises(RuntimeError, match="No photon arrival times"):
        optics_extras.export(ray, *_models(1), "label", _context(tmp_test_directory))


@pytest.mark.parametrize(
    ("test", "photons"),
    [(False, optics_extras.MIRROR_PHOTONS), (True, optics_extras.TEST_PHOTONS)],
)
def test_export_dual_mirror(ray, tmp_test_directory, mocker, test, photons):
    backend = MagicMock()
    backend.incidence_angles.return_value = (
        {
            "angle_incidence_primary": [9.0, 11.0, np.nan],
            "angle_incidence_secondary": [33.0, 33.0],
        },
        [],
    )
    backend_class = MagicMock(return_value=backend)
    mocker.patch.object(optics_extras.interface, "get_backend", return_value=backend_class)
    mocker.patch.object(optics_extras.simtel_seeds, "instance_seed_pairs", return_value=[(1, 2)])

    path = optics_extras.export(ray, *_models(2), "label", _context(tmp_test_directory, test))

    row = science_products.read_optics_extras_file(path)[(1.0, 0.0)]
    assert row["incidence_primary_mean"] == pytest.approx(10.0)
    assert row["incidence_primary_rms"] == pytest.approx(1.0)
    assert row["incidence_secondary_mean"] == pytest.approx(33.0)
    assert backend_class.call_args.args[3] == pytest.approx(20.0)
    request = backend.incidence_angles.call_args.args[0]
    assert (request.off_axis_x, request.source_distance_km) == (1.0, 10.0)
    assert request.photons_per_instance == photons
    # The intermediate files of the additional runs are removed.
    assert not list(Path(tmp_test_directory).glob("tmp*"))


def test_read_extras_without_offsets(tmp_test_directory):
    path = Path(tmp_test_directory) / "optics_extras_x.ecsv"
    Table({"d68": [1.0]}).write(path, format="ascii.ecsv")

    with pytest.raises(ValueError, match="Invalid optics extras table"):
        science_products.read_optics_extras_file(path)
