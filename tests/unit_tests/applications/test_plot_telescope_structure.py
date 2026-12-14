"""Tests for the telescope-structure plotting application."""

import sys
from pathlib import Path
from types import MappingProxyType, ModuleType

import pytest

from simtools.applications import plot_telescope_structure as app
from simtools.configuration.commandline_parser import CommandLineParser

_CORNERS = [f"{axis}{i}" for i in range(1, 9) for axis in "xyz"]


def _structure_ecsv(name):
    """ECSV text of a structure with one cylinder (eight corner slots, two used)."""
    columns = ["id", "group", "shape", "diameter", *_CORNERS]
    header = "# %ECSV 1.0\n# ---\n# datatype:\n"
    header += "".join(
        f"# - {{name: {c}, datatype: string}}\n"
        if c in ("id", "group", "shape")
        else f"# - {{name: {c}, unit: m, datatype: float64}}\n"
        for c in columns
    )
    header += "# meta: !!omap\n# - {coordinate_frame: primary_mirror_frame}\n"
    used = {"x1": 1, "y1": 0, "z1": 0, "x2": 1, "y2": 0, "z2": 1}
    values = [name, "mast", "cylinder", "0.1"] + [str(used.get(c, "nan")) for c in _CORNERS]
    return header + " ".join(columns) + "\n" + " ".join(values) + "\n"


def _segmented_telescope(model_repository, make_ecsv):
    """Add a small segmented telescope (two facets, camera body) to the test repository."""
    facets = make_ecsv(
        {
            "mirror_x": ("cm", [0.0, 100.0]),
            "mirror_y": ("cm", [0.0, 0.0]),
            "mirror_diameter": ("cm", [120.0, 120.0]),
            "focal_length": ("cm", [1600.0, 1600.0]),
            "shape_type": (None, [1, 1]),
            "mirror_z": ("cm", [0.0, 0.0]),
            "mirror_panel_id": (None, [1, 2]),
        }
    )
    records = {
        "telescope.optics.type": {"selected": "single_mirror"},
        "telescope.optics.primary.segmented.dish": {
            "shape": "spherical",
            "shape_length": {"value": 19.2, "unit": "m"},
            "vertex_offset": {"value": 0.0, "unit": "m"},
        },
        "telescope.optics.focal_surface": {"focal_length": {"value": 16.0, "unit": "m"}},
        "telescope.camera.body": {
            "diameter": {"value": 2.9, "unit": "m"},
            "depth": {"value": 0.5, "unit": "m"},
            "shape": {"type": "hexagon"},
        },
    }
    for path, value in records.items():
        model_repository.set_record("LSTN-01", path, value)
    model_repository.set_record(
        "LSTN-01",
        "telescope.optics.primary.segmented.facets",
        {"table": "facets.ecsv"},
        assets={"facets.ecsv": facets},
    )


def _run(monkeypatch, run_context, tmp_test_directory, extra, sites=("North",)):
    arguments = [
        "plot_telescope_structure",
        "--site",
        *sites,
        "--telescope",
        "LSTN-01",
        "--model_version",
        "8.0.0",
        "--output_path",
        str(tmp_test_directory),
        *extra,
    ]
    monkeypatch.setattr("sys.argv", arguments)
    args = vars(app.APPLICATION.build_parser().parse_args(arguments[1:]))
    context = run_context.replace(args=MappingProxyType(args))
    monkeypatch.setattr(type(app.APPLICATION), "start", lambda _application: context)
    app.main()


def test_cli_accepts_telescope_structure_file(tmp_test_directory):
    structure_file = tmp_test_directory / "structure.ecsv"
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)

    arguments = parser.parse_args(["--telescope_structure_file", str(structure_file)])

    assert arguments.telescope_structure_file == structure_file
    assert arguments.shadowing is False
    assert arguments.photons == 1_000_000


def test_application_plots_model_structure(
    monkeypatch, run_context, tmp_test_directory, model_repository, make_ecsv
):
    _segmented_telescope(model_repository, make_ecsv)
    _run(monkeypatch, run_context, tmp_test_directory, [])
    assert list(Path(tmp_test_directory).rglob("plot_telescope_structure*.png"))


def test_application_plot_custom_structure(
    monkeypatch, run_context, tmp_test_directory, model_repository, make_ecsv
):
    _segmented_telescope(model_repository, make_ecsv)
    model_repository.set_record(
        "LSTN-01",
        "telescope.optics.obscuration.structure.geometry",
        {"table": "structure.ecsv"},
        assets={"structure.ecsv": _structure_ecsv("model-mast")},
    )
    structure_file = tmp_test_directory / "custom.ecsv"
    structure_file.write_text(_structure_ecsv("mast"), encoding="utf-8")
    _run(
        monkeypatch,
        run_context,
        tmp_test_directory,
        ["--telescope_structure_file", str(structure_file)],
    )
    assert list(Path(tmp_test_directory).rglob("plot_telescope_structure*.png"))


def test_application_several_sites_get_suffix(
    monkeypatch, run_context, tmp_test_directory, model_repository, make_ecsv
):
    _segmented_telescope(model_repository, make_ecsv)
    _run(monkeypatch, run_context, tmp_test_directory, [], sites=("North", "North"))
    assert list(Path(tmp_test_directory).rglob("plot_telescope_structure_*_North*.png"))


def test_application_shadowing(
    monkeypatch, run_context, tmp_test_directory, model_repository, make_ecsv
):
    _segmented_telescope(model_repository, make_ecsv)
    calls = {}

    class Tracer:
        def __init__(self, tel_model):
            calls["model"] = tel_model.name

        def optical_model(self, zenith, instrument_seed):
            calls["zenith"] = zenith
            return self

        def star_photons(self, photons, seed):
            calls["photons"] = photons
            return photons

        def obscurer_hits(self, photons, seed):
            return {
                "name": ["mast", "cam"],
                "group": ["mast", "camera"],
                "sole": [1, 1],
                "crossed": [1, 1],
                "unobscured": 10,
            }

    backend = ModuleType("simtools.ray_tracing.backends.obdeect")
    backend.ObdeectRayTracer = Tracer
    monkeypatch.setitem(sys.modules, "simtools.ray_tracing.backends.obdeect", backend)
    _run(
        monkeypatch,
        run_context,
        tmp_test_directory,
        ["--shadowing", "--photons", "100", "--zenith_angle", "30"],
    )
    assert calls["zenith"] == pytest.approx(30.0)
    assert calls["photons"] == 100
    assert list(Path(tmp_test_directory).rglob("plot_telescope_structure*.png"))
