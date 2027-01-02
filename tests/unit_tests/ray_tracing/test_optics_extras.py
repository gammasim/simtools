import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.io import science_products
from simtools.ray_tracing import optics_extras
from simtools.runtime.context import RunContext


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


def test_export_image_values(ray, tmp_test_directory, mocker):
    mocker.patch.object(optics_extras, "_add_mirror_angles")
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
    assert np.isclose(table[(0.0, 0.0)]["time_delay"], 0.0, atol=1e-12)


def test_export_without_on_axis_image(ray, tmp_test_directory, mocker):
    mocker.patch.object(optics_extras, "_add_mirror_angles")
    del ray.psf_images[(0.0, 0.0)]

    path = optics_extras.export(ray, *_models(1), "label", _context(tmp_test_directory))

    assert np.isnan(science_products.read_optics_extras_file(path)[(1.0, 0.0)]["time_delay"])


def test_export_without_arrival_times(ray, tmp_test_directory):
    ray.psf_images[(1.0, 0.0)].photon_time_ns = None

    with pytest.raises(RuntimeError, match="No photon arrival times"):
        optics_extras.export(ray, *_models(1), "label", _context(tmp_test_directory))


_IMAGING_HEADER = "".join(
    f"# Column {number}: {text}\n"
    for number, text in (
        (2, "Pixel number hit"),
        (22, "Angle to pixel normal (if pixel hit) or focal surface normal [deg.]"),
        (26, "Angle of incidence at focal surface, w.r.t. optical axis [deg.]"),
        (29, "X reflection point on primary mirror [cm]"),
        (30, "Y reflection point on primary mirror [cm]"),
        (32, "Angle of incidence on primary mirror, w.r.t. normal [deg.]"),
        (33, "X reflection point on secondary mirror [cm]"),
        (34, "Y reflection point on secondary mirror [cm]"),
        (36, "Angle of incidence on secondary mirror, w.r.t. normal [deg.]"),
    )
)


def _imaging_list(rows):
    """Imaging list with (focal, primary, secondary) incidence angles in the right columns."""
    lines = [_IMAGING_HEADER]
    for focal, primary, secondary in rows:
        parts = ["0"] * 25 + [str(focal), "0", "0", "0", "0", "0", str(primary)]
        parts += ["0", "0", "0", str(secondary)]
        lines.append(" ".join(parts) + "\n")
    return "".join(lines)


@pytest.mark.parametrize(
    ("mirror_class", "test", "photons"),
    [
        (2, False, optics_extras.MIRROR_PHOTONS),
        (2, True, optics_extras.TEST_PHOTONS),
        (0, True, optics_extras.TEST_PHOTONS),
    ],
)
@pytest.mark.usefixtures("_mock_settings_env_vars")
def test_export_mirror_angles(
    ray, tmp_test_directory, run_context, command_runner, mirror_class, test, photons, mocker
):
    """Real sim_telarray backend; only the external sim_telarray run is replaced."""
    debug_executable = run_context.software.sim_telarray_path / "bin" / "sim_telarray_debug_trace"
    debug_executable.touch()
    debug_executable.chmod(0o755)
    args = {
        "zenith_angle": 20 * u.deg,
        "source_distance": 10 * u.km,
        "test": test,
        "instrument_seed": 1,
        "simulation_seed": 2,
    }
    context = RunContext.from_arguments(
        args, model_reader=run_context.model_reader, paths=run_context.paths
    )
    telescope, site = _models(mirror_class)
    telescope.configuration_writers = {"sim_telarray": MagicMock()}

    def run(script):
        text = Path(script).read_text()
        photons_file = Path(re.search(r"IMAGING_LIST=(\S+)", text).group(1))
        secondary = 33.0 if mirror_class == 2 else np.nan
        rows = [(15.0, 9.0, secondary), (15.0, 11.0, secondary), (15.0, np.nan, secondary)]
        photons_file.write_text(_imaging_list(rows), encoding="utf-8")
        run.scripts.append(text)

    run.scripts = []
    command_runner.side_effect = run

    seed_pairs = mocker.spy(optics_extras.simtel_seeds, "instance_seed_pairs")
    path = optics_extras.export(ray, telescope, site, "label", context)

    row = science_products.read_optics_extras_file(path)[(1.0, 0.0)]
    assert np.isclose(row["incidence_primary_mean"], 10.0)
    assert np.isclose(row["incidence_primary_rms"], 1.0)
    if mirror_class == 2:
        assert np.isclose(row["incidence_secondary_mean"], 33.0)
    else:
        assert "incidence_secondary_mean" not in row
    # One additional run per offset, pointed by the field angle and with the photon number.
    assert len(run.scripts) == len(ray.psf_images)
    assert f"telescope_theta={20.0 - 1.0}" in run.scripts[1].replace("'", "")
    assert f"{photons}" in run.scripts[1]
    # All field angles use the same instrument realization.
    seed_pairs.assert_called_once()
    # The intermediate files of the additional runs are removed.
    assert not list(Path(run_context.paths.get_output_directory()).glob("tmp*"))


def test_read_extras_without_offsets(tmp_test_directory):
    path = Path(tmp_test_directory) / "optics_extras_x.ecsv"
    Table({"d68": [1.0]}).write(path, format="ascii.ecsv")

    with pytest.raises(ValueError, match="Invalid optics extras table"):
        science_products.read_optics_extras_file(path)
