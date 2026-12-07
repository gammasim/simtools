"""Tests of the obdeect array trigger configuration export."""

import math
from pathlib import Path

import pytest
from obdeect.camera import cli as camera_cli

from simtools.atmosphere.atmosphere import AtmosphereProfile
from simtools.camera.backends.obdeect import array_trigger as obdeect_trigger
from simtools.simtel.simtel_config_writer import SimtelConfigWriter


def _trigger(name, multiplicity=1, width=120.0, separation=None, hard_stereo=False):
    """Return an array_triggers entry in the model format."""
    return {
        "name": name,
        "multiplicity": {"value": multiplicity, "unit": None},
        "width": {"value": width, "unit": "ns"},
        "min_separation": {
            "value": separation,
            "unit": "m" if separation is not None else None,
        },
        "hard_stereo": {"value": hard_stereo, "unit": None},
    }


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


def _telescope(name, x=0.0, y=0.0, z=0.0, focus=(6.55, 0.0, 0.0, 0.0), mirror=93.25):
    """Return a telescope entry of the layout (lengths in cm where stated)."""
    return {
        "name": name,
        "x_m": x,
        "y_m": y,
        "z_m": z,
        "focal_length_cm": 2800.0,
        "focus_offset_cm": list(focus),
        "mirror_offset_cm": mirror,
    }


@pytest.fixture(autouse=True)
def array_schema(monkeypatch):
    monkeypatch.setattr(camera_cli, "ARRAY_SCHEMA_VERSION", "0.1.0", raising=False)


@pytest.fixture
def atmosphere_profile(tmp_test_directory):
    path = Path(str(tmp_test_directory)) / "atmosphere.txt"
    path.write_text("0 1 1 0.0003 1 1 1\n4 1 1 0.0001 1 1 1\n", encoding="utf-8")
    return AtmosphereProfile(path)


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


def test_export_builds_schema_telescopes_and_groups(atmosphere_profile):
    telescopes = [
        _telescope("LSTN-01", x=-70.91, y=-52.35, z=45.0),
        _telescope("LSTN-02", x=10.0, y=20.0, z=45.0),
    ]
    config = obdeect_trigger.export_obdeect_array_trigger(
        [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")],
        telescopes,
        observation_height_m=2156.0,
        atmosphere_profile=atmosphere_profile,
        name="CTAO-North-LSTs",
        provenance={"model_version": "7.0.0"},
    )
    assert config["schema"] == camera_cli.ARRAY_SCHEMA == "obdeect.camera.array_trigger"
    assert config["schema_version"] == getattr(camera_cli, "ARRAY_SCHEMA_VERSION")
    assert config["name"] == "CTAO-North-LSTs"
    assert config["provenance"] == {"model_version": "7.0.0"}
    assert config["wavefront_speed"] == pytest.approx(0.299792458 / 1.0001922)
    assert [t["telescope"] for t in config["telescopes"]] == [1, 2]
    assert [t["name"] for t in config["telescopes"]] == ["LSTN-01", "LSTN-02"]
    assert config["telescopes"][0]["x"] == pytest.approx(-70.91)
    assert config["telescopes"][1]["z"] == pytest.approx(45.0)
    expected_delay = obdeect_trigger.telescope_delay_ns(
        2800.0, 6.55, 93.25, config["wavefront_speed"]
    )
    assert config["telescopes"][0]["delay"] == pytest.approx(expected_delay)
    assert config["groups"][0]["telescopes"] == [1, 2]


def test_export_requires_obdeect_array_schema_version(monkeypatch, atmosphere_profile):
    monkeypatch.delattr(camera_cli, "ARRAY_SCHEMA_VERSION")
    with pytest.raises(RuntimeError, match="does not expose its array schema version"):
        obdeect_trigger.export_obdeect_array_trigger(
            [_trigger("LSTN_array")],
            [_telescope("LSTN-01"), _telescope("LSTN-02")],
            observation_height_m=2156.0,
            atmosphere_profile=atmosphere_profile,
        )


def test_export_omits_optional_keys_when_absent(atmosphere_profile):
    config = obdeect_trigger.export_obdeect_array_trigger(
        [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")],
        [_telescope("LSTN-01"), _telescope("LSTN-02")],
        observation_height_m=2156.0,
        atmosphere_profile=atmosphere_profile,
    )
    assert "name" not in config
    assert "provenance" not in config


def test_export_rejects_zenith_dependent_focus_bending(atmosphere_profile):
    with pytest.raises(ValueError, match="zenith-dependent bending"):
        obdeect_trigger.export_obdeect_array_trigger(
            [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")],
            [_telescope("LSTN-01", focus=(6.55, 0.0, 0.1, 0.0)), _telescope("LSTN-02")],
            observation_height_m=2156.0,
            atmosphere_profile=atmosphere_profile,
        )


def test_export_accepts_zero_bending_terms(atmosphere_profile):
    config = obdeect_trigger.export_obdeect_array_trigger(
        [_trigger("LSTN_array"), _trigger("LSTN_single_telescope")],
        [_telescope("LSTN-01", focus=(6.55, 0.0, 0.0, 0.0)), _telescope("LSTN-02")],
        observation_height_m=2156.0,
        atmosphere_profile=atmosphere_profile,
    )
    assert len(config["telescopes"]) == 2


def test_export_rejects_duplicate_names(atmosphere_profile):
    with pytest.raises(ValueError, match="must be unique"):
        obdeect_trigger.export_obdeect_array_trigger(
            NORTH_TRIGGERS,
            [_telescope("LSTN-01"), _telescope("LSTN-01")],
            observation_height_m=2156.0,
            atmosphere_profile=atmosphere_profile,
        )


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
            # sim_telarray expects minimum separations in cm; trigger_groups reports metres.
            assert f"minsep {group['min_separation'] * 100}" in line
