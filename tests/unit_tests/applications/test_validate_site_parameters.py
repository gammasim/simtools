"""Tests for the site-parameter check application."""

import json
import sys
from pathlib import Path

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.applications import validate_site_parameters as app


@pytest.mark.parametrize(("site", "pressure"), [("North", True), ("South", True), ("South", False)])
def test_main(monkeypatch, tmp_test_directory, mock_model_reader, model_version, site, pressure):
    output = Path(tmp_test_directory)
    reader = mock_model_reader
    parameters = reader.get_model_parameters(site, None, "sites", model_version)
    for name, value in [("latitude", -24.0), ("longitude", -70.0)]:
        parameters[f"reference_point_{name}"] = dict(
            parameters["reference_point_altitude"], value=value, unit="deg"
        )
    reader.get_array_elements.return_value = ["LSTN-01", "LSTN-02", "LSTS-01"]
    reader.get_model_parameters.side_effect = lambda site, name, *args, **kwargs: (
        {} if name == "LSTN-02" else parameters
    )
    profile = Table({"altitude": [0, 3, 100] * u.km})
    if pressure:
        profile["pressure"] = [1013, 700, 1] * u.mbar
    tables = {
        "atmospheric_profile": profile,
        "atmospheric_transmission": Table(
            {
                "wavelength": [300, 600] * u.nm,
                "altitude": [100, 100] * u.km,
                "extinction": [0.8, 0.1],
            }
        ),
        "nsb_reference_spectrum": Table(
            {
                "wavelength": [300, 600] * u.nm,
                "differential_photon_rate": [5, 5] / (u.nm * u.s * u.sr * u.m**2),
            }
        ),
    }
    by_file = {parameters[name]["value"]: table for name, table in tables.items()}
    reader.get_parameter_table.side_effect = lambda parameter: by_file[parameter["value"]]
    monkeypatch.setattr(
        "simtools.application.model_reader.create_model_reader", lambda **kwargs: reader
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "simtools-validate-site-parameters",
            "--site",
            site,
            "--model_version",
            model_version,
            "--output_path",
            str(output),
        ],
    )

    app.main()

    summary = json.loads(next(output.rglob("site_checks.json")).read_text(encoding="utf-8"))
    assert summary["site"] == site
    assert summary["model_version"] == model_version
    expected = {"geopotential", "reference_point", "nsb"}
    if site == "South":
        expected.add("extinction")
    assert {row["check"] for row in summary["checks"]} == expected
    telescope = "LSTN-01" if site == "North" else "LSTS-01"
    assert any(f"1 telescopes (max, {telescope})" in row["quantity"] for row in summary["checks"])
    assert len(summary["extinction"]) == (5 if site == "South" and pressure else 0)


def test_main_rejects_multiple_model_versions(monkeypatch, tmp_test_directory, mock_model_reader):
    monkeypatch.setattr(
        "simtools.application.model_reader.create_model_reader",
        lambda **kwargs: mock_model_reader,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "simtools-validate-site-parameters",
            "--site",
            "North",
            "--model_version",
            "7.0.0",
            "8.0.0",
            "--output_path",
            str(tmp_test_directory),
        ],
    )

    with pytest.raises(ValueError, match="Exactly one --model_version"):
        app.main()
