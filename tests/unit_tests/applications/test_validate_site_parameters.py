"""Tests for the site-parameter check application."""

from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import pytest

from simtools.applications import validate_site_parameters as app


@pytest.mark.parametrize(
    ("site", "model_version", "has_extinction"),
    [("North", "8.0.0", False), ("South", ["8.0.0"], True)],
)
def test_main(mocker, tmp_test_directory, site, model_version, has_extinction):
    reader = Mock()
    reader.get_array_elements.return_value = ["LSTN-01", "LSTN-02", "LSTS-01"]
    position = {"value": [1.0, 2.0, 3.0]}
    reader.get_model_parameters.side_effect = lambda _site, name, *_args, **_kwargs: (
        {}
        if name == "LSTN-02"
        else {"array_element_position_ground": position, "array_element_position_utm": position}
    )
    context = SimpleNamespace(
        args={"site": site, "model_version": model_version},
        model_reader=reader,
        paths=Mock(),
    )
    context.paths.get_output_directory.return_value = tmp_test_directory
    mocker.patch.object(app.APPLICATION.__class__, "start", return_value=context)
    site_model = mocker.patch.object(app, "SiteModel").return_value
    site_model.get_parameter_value_with_unit.return_value = 28.0 * u.deg
    checks = mocker.patch.object(app, "site_checks")
    checks.geopotential_checks.return_value = [1]
    checks.reference_point_checks.return_value = [2]
    checks.extinction_checks.return_value = ([3], ["spectrum"])
    checks.dark_sky_checks.return_value = [4]

    app.main()

    positions = checks.reference_point_checks.call_args.args[-1]
    expected_name = "LSTN-01" if site == "North" else "LSTS-01"
    assert list(positions) == [expected_name]
    expected = [1, 2, 3, 4] if has_extinction else [1, 2, 4]
    checks.write_site_checks.assert_called_once_with(
        site, "8.0.0", expected, ["spectrum"] if has_extinction else [], tmp_test_directory
    )
