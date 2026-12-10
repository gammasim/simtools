#!/usr/bin/python3

import pytest

from simtools.model.telescope_geometry import asphere_coefficients


def test_asphere_coefficients_scale_by_reference_radius():
    surface = {
        "reference_radius": {"value": 0.5, "unit": "m"},
        "coefficients": {f"p{i}": {"value": 0.0} for i in range(20)},
    }
    surface["coefficients"]["p1"]["value"] = 2.0
    coefficients, scale = asphere_coefficients(surface)
    assert scale == pytest.approx(0.5)
    assert len(coefficients) == 20
    assert coefficients[1] == pytest.approx(1.0)
    assert coefficients[0] == pytest.approx(0.0)
