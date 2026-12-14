"""Tests of the obdeect array trigger configuration export (from model bundles)."""

import json
import math
from pathlib import Path

import pytest
from astropy.table import Table
from obdeect.camera import cli as camera_cli

from simtools.camera.backends.obdeect import array_trigger as obdeect_trigger
from simtools.simtel.simtel_config_writer import SimtelConfigWriter

LIGHT_SPEED = 0.299792458 / 1.0001922


def _trigger(name, multiplicity=1, width=120.0, separation=None, hard_stereo=False):
    """Return an array_triggers entry in the model format (min_separation omitted if None)."""
    entry = {
        "name": name,
        "multiplicity": {"value": multiplicity, "unit": None},
        "width": {"value": width, "unit": "ns"},
        "hard_stereo": {"value": hard_stereo, "unit": None},
    }
    if separation is not None:
        entry["min_separation"] = {"value": separation, "unit": "m"}
    return entry


NORTH_TRIGGERS = [
    _trigger("LSTN_array"),
    _trigger("LSTN_single_telescope"),
    _trigger("MSTN_array", width=200.0, separation=40.0),
    _trigger("MSTN_single_telescope", width=200.0),
]

SOUTH_LST_HARD_TRIGGERS = [
    _trigger("LSTS_array", multiplicity=2, width=120.0, hard_stereo=True),
    _trigger("LSTS_single_telescope", multiplicity=2, width=120.0, hard_stereo=True),
    _trigger("MSTS_array", multiplicity=2, width=400.0, separation=30.0),
    _trigger("MSTS_single_telescope", multiplicity=2, width=400.0),
]


@pytest.fixture(autouse=True)
def array_schema(monkeypatch):
    monkeypatch.setattr(camera_cli, "ARRAY_SCHEMA_VERSION", "0.1.0", raising=False)


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _write_bundle(directory, instrument, parameters, assets=None):
    """Write a minimal resolved bundle (model.json and assets) of the given parameter records."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    document = {"instrument": instrument, "parameters": parameters}
    (directory / "model.json").write_text(json.dumps(document), encoding="utf-8")
    for name, table in (assets or {}).items():
        table.write(directory / name, format="ascii.ecsv")
    return directory


@pytest.fixture
def site_bundle(tmp_test_directory):
    """Site bundle with the observation level, an atmospheric profile and the array triggers."""
    profile = Table(
        {
            "altitude": [0.0, 4.0],
            "refractive_index": [0.0003, 0.0001],
        }
    )
    profile["altitude"].unit = "km"
    parameters = {
        "array.location": {"value": {"observation_level": _quantity(2156.0, "m")}},
        "conditions.atmosphere.profile": {"value": {"table": "atmosphere.ecsv"}},
        "array.trigger.configuration": {"value": {"value": NORTH_TRIGGERS}},
    }
    return _write_bundle(
        Path(tmp_test_directory) / "OBS-North",
        "OBS-North",
        parameters,
        assets={"atmosphere.ecsv": profile},
    )


def _telescope_parameters(
    focus_bending=(0.0, 0.0), primary="segmented", x=-70.91, y=-52.35, z=45.0
):
    """Parameter records of a telescope bundle (the fields the array trigger reads)."""
    cosine, sine = focus_bending
    parameters = {
        "telescope.position": {
            "value": {
                "ground": {"x": _quantity(x, "m"), "y": _quantity(y, "m"), "z": _quantity(z, "m")}
            }
        },
        "telescope.optics.focal_surface": {
            "value": {
                "focal_length": _quantity(28.0, "m"),
                "focus_offset": {
                    "axial_offset": _quantity(0.0655, "m"),
                    "reference_zenith_angle": _quantity(28.0, "deg"),
                    "cosine_scale": _quantity(cosine, "m"),
                    "sine_scale": _quantity(sine, "m"),
                },
            }
        },
        "telescope.optics.primary.type": {"value": {"selected": primary}},
    }
    if primary == "segmented":
        parameters["telescope.optics.primary.segmented.dish"] = {
            "value": {"vertex_offset": _quantity(0.9325, "m")}
        }
    else:
        parameters["telescope.optics.primary.aspheric.vertex_offset"] = {
            "value": _quantity(-2.03, "m")
        }
    return parameters


def _telescope_bundle(directory, name, **kwargs):
    return _write_bundle(Path(directory) / name, name, _telescope_parameters(**kwargs))


def _telescope(name, x=0.0, y=0.0, z=0.0, focus=(6.55, 0.0, 0.0, 0.0), mirror=93.25):
    """Return a telescope entry of the layout (lengths in cm where stated)."""
    return {
        "name": name,
        "x_m": x,
        "y_m": y,
        "z_m": z,
        "focal_length_cm": 2800.0,
        "focus_offset_cm": focus[0],
        "mirror_offset_cm": mirror,
    }


def test_telescope_delay_is_negative_path_over_speed():
    speed = 0.3
    # (2800 + 6.55 + 93.25) cm = 28.9980 m.
    assert obdeect_trigger.telescope_delay_ns(2800.0, 6.55, 93.25, speed) == pytest.approx(
        -28.998 / speed, rel=1e-12
    )


def test_trigger_groups_north_mixes_plain_types_with_minimum_separation():
    groups = obdeect_trigger.trigger_groups(
        NORTH_TRIGGERS, ["LSTN-01", "LSTN-02", "MSTN-01", "MSTN-02"]
    )
    assert groups == [
        {
            "telescopes": [1, 2],
            "multiplicity": 1,
            "window": 120.0,
            "hard_stereo": False,
            "min_separation": 0.0,
        },
        {
            "telescopes": [3, 4],
            "multiplicity": 1,
            "window": 200.0,
            "hard_stereo": False,
            "min_separation": 40.0,
        },
        {
            "telescopes": [1, 2, 3, 4],
            "multiplicity": 1,
            "window": 120.0,
            "hard_stereo": False,
            "min_separation": 40.0,
        },
    ]


def test_trigger_groups_hard_stereo_type_is_its_own_group():
    groups = obdeect_trigger.trigger_groups(
        SOUTH_LST_HARD_TRIGGERS, ["LSTS-01", "LSTS-02", "MSTS-01", "MSTS-02"]
    )
    # Hard-stereo LSTs, then the single plain type (MSTs) as the combined group.
    assert [group["hard_stereo"] for group in groups] == [True, False]
    assert groups[0] == {
        "telescopes": [1, 2],
        "multiplicity": 2,
        "window": 120.0,
        "hard_stereo": True,
        "min_separation": 0.0,
    }
    assert groups[1]["telescopes"] == [3, 4]
    assert groups[1]["window"] == pytest.approx(400.0)
    assert groups[1]["min_separation"] == pytest.approx(30.0)


def test_trigger_groups_single_telescope_type_uses_single_trigger():
    groups = obdeect_trigger.trigger_groups(NORTH_TRIGGERS, ["LSTN-01", "MSTN-01"])
    # One telescope per type: the *_single_telescope triggers (windows 120 and 200 ns, no
    # separation), one group per distinct pair, then the combined group with the shortest window.
    assert [group["telescopes"] for group in groups] == [[1], [2], [1, 2]]
    assert [group["window"] for group in groups] == [
        pytest.approx(120.0),
        pytest.approx(200.0),
        pytest.approx(120.0),
    ]
    assert all(math.isclose(group["min_separation"], 0.0, abs_tol=1e-12) for group in groups)


def test_trigger_groups_multiplicity_differences_raise():
    triggers = [_trigger("LSTN_array", multiplicity=1), _trigger("MSTN_array", multiplicity=2)]
    with pytest.raises(ValueError, match="multiplicities differ"):
        obdeect_trigger.trigger_groups(triggers, ["LSTN-01", "LSTN-02", "MSTN-01", "MSTN-02"])


def test_trigger_groups_missing_array_trigger_raises():
    triggers = [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")]
    with pytest.raises(ValueError, match="no array trigger named 'MSTN_array'"):
        obdeect_trigger.trigger_groups(triggers, ["LSTN-01", "LSTN-02", "MSTN-01", "MSTN-02"])


def test_export_builds_schema_telescopes_and_groups():
    telescopes = [
        _telescope("LSTN-01", x=-70.91, y=-52.35, z=45.0),
        _telescope("LSTN-02", x=10.0, y=20.0, z=45.0),
    ]
    config = obdeect_trigger.export_obdeect_array_trigger(
        [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")],
        telescopes,
        light_speed_m_per_ns=LIGHT_SPEED,
        name="CTAO-North-LSTs",
        provenance={"model_version": "7.0.0"},
    )
    assert config["schema"] == camera_cli.ARRAY_SCHEMA == "obdeect.camera.array_trigger"
    assert config["schema_version"] == getattr(camera_cli, "ARRAY_SCHEMA_VERSION")
    assert config["name"] == "CTAO-North-LSTs"
    assert config["provenance"] == {"model_version": "7.0.0"}
    assert config["wavefront_speed"] == pytest.approx(LIGHT_SPEED)
    assert [t["telescope"] for t in config["telescopes"]] == [1, 2]
    assert [t["name"] for t in config["telescopes"]] == ["LSTN-01", "LSTN-02"]
    assert config["telescopes"][0]["x"] == pytest.approx(-70.91)
    assert config["telescopes"][1]["z"] == pytest.approx(45.0)
    expected_delay = obdeect_trigger.telescope_delay_ns(2800.0, 6.55, 93.25, LIGHT_SPEED)
    assert config["telescopes"][0]["delay"] == pytest.approx(expected_delay)
    assert config["groups"][0]["telescopes"] == [1, 2]


def test_export_requires_obdeect_array_schema_version(monkeypatch):
    monkeypatch.delattr(camera_cli, "ARRAY_SCHEMA_VERSION")
    with pytest.raises(RuntimeError, match="does not expose its array schema version"):
        obdeect_trigger.export_obdeect_array_trigger(
            [_trigger("LSTN_array")],
            [_telescope("LSTN-01"), _telescope("LSTN-02")],
            light_speed_m_per_ns=LIGHT_SPEED,
        )


def test_export_omits_optional_keys_when_absent():
    config = obdeect_trigger.export_obdeect_array_trigger(
        [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")],
        [_telescope("LSTN-01"), _telescope("LSTN-02")],
        light_speed_m_per_ns=LIGHT_SPEED,
    )
    assert "name" not in config
    assert "provenance" not in config


def test_export_rejects_duplicate_names():
    with pytest.raises(ValueError, match="must be unique"):
        obdeect_trigger.export_obdeect_array_trigger(
            NORTH_TRIGGERS,
            [_telescope("LSTN-01"), _telescope("LSTN-01")],
            light_speed_m_per_ns=LIGHT_SPEED,
        )


def test_telescope_from_bundle_reads_fields(tmp_test_directory):
    bundle = _telescope_bundle(Path(tmp_test_directory), "LSTN-01")
    entry = obdeect_trigger.telescope_from_bundle(bundle)
    assert entry == {
        "name": "LSTN-01",
        "x_m": pytest.approx(-70.91),
        "y_m": pytest.approx(-52.35),
        "z_m": pytest.approx(45.0),
        "focal_length_cm": pytest.approx(2800.0),
        "focus_offset_cm": pytest.approx(6.55),
        "mirror_offset_cm": pytest.approx(93.25),
    }


def test_telescope_from_bundle_uses_aspheric_offset_of_dual_mirrors(tmp_test_directory):
    bundle = _telescope_bundle(Path(tmp_test_directory), "SCTS-01", primary="aspheric")
    assert obdeect_trigger.telescope_from_bundle(bundle)["mirror_offset_cm"] == pytest.approx(
        -203.0
    )


def test_telescope_from_bundle_rejects_zenith_dependent_focus_bending(tmp_test_directory):
    bundle = _telescope_bundle(Path(tmp_test_directory), "LSTN-02", focus_bending=(0.0, 0.1))
    with pytest.raises(ValueError, match="zenith-dependent bending"):
        obdeect_trigger.telescope_from_bundle(bundle)


def test_light_speed_interpolates_refractive_index(site_bundle):
    # Refractive index at 2.156 km: linear between 0.0003 (0 km) and 0.0001 (4 km).
    expected_n_minus_1 = 0.0003 + (0.0001 - 0.0003) * 2.156 / 4.0
    assert obdeect_trigger.wavefront_speed_m_per_ns(site_bundle, 2156.0) == pytest.approx(
        0.299792458 / (1.0 + expected_n_minus_1)
    )


def test_light_speed_rejects_level_outside_profile(site_bundle):
    with pytest.raises(ValueError, match="Altitude out of bounds"):
        obdeect_trigger.wavefront_speed_m_per_ns(site_bundle, 5000.0)


def test_array_config_from_bundles(tmp_test_directory, site_bundle):
    first = _telescope_bundle(Path(tmp_test_directory) / "a", "LSTN-01", x=0.0, y=0.0, z=45.0)
    second = _telescope_bundle(Path(tmp_test_directory) / "b", "LSTN-02", x=100.0, y=0.0, z=45.0)
    config = obdeect_trigger.array_config_from_bundles(
        [(first, site_bundle), (second, site_bundle)], name="North"
    )
    assert config["name"] == "North"
    assert [t["name"] for t in config["telescopes"]] == ["LSTN-01", "LSTN-02"]
    assert config["telescopes"][1]["x"] == pytest.approx(100.0)
    assert config["wavefront_speed"] == pytest.approx(
        obdeect_trigger.wavefront_speed_m_per_ns(site_bundle, 2156.0)
    )
    assert config["groups"][0]["telescopes"] == [1, 2]


def test_array_config_from_bundles_requires_one_site(tmp_test_directory, site_bundle):
    other_site = _write_bundle(Path(tmp_test_directory) / "OBS-South", "OBS-South", {})
    first = _telescope_bundle(Path(tmp_test_directory) / "a", "LSTN-01")
    second = _telescope_bundle(Path(tmp_test_directory) / "b", "LSTN-02")
    with pytest.raises(ValueError, match="must share one site"):
        obdeect_trigger.array_config_from_bundles([(first, site_bundle), (second, other_site)])


def test_groups_match_sim_telarray_trigger_lines(tmp_path):
    """The groups equal the Trigger lines that simtools writes for sim_telarray."""
    names = ["LSTS-01", "LSTS-02", "MSTS-01", "MSTS-02", "MSTS-03"]
    telescope_model = dict.fromkeys(names)
    writer = SimtelConfigWriter.__new__(SimtelConfigWriter)
    writer._write_array_triggers_file(SOUTH_LST_HARD_TRIGGERS, tmp_path, telescope_model)
    lines = [
        line
        for line in (tmp_path / "array_triggers.dat").read_text(encoding="utf-8").splitlines()
        if line.startswith("Trigger")
    ]
    groups = obdeect_trigger.trigger_groups(SOUTH_LST_HARD_TRIGGERS, names)
    assert len(lines) == len(groups)
    for line, group in zip(lines, groups):
        members = line.split(" of ")[1].split(" width")[0]
        assert [int(member) for member in members.split(", ")] == group["telescopes"]
        assert f"width {group['window']}" in line
        assert ("hardstereo" in line) == group["hard_stereo"]
        if group["min_separation"] > 0:
            # obdeect groups are in m, sim_telarray min_sep is in cm
            assert f"minsep {group['min_separation'] * 100.0}" in line
