"""Tests for the simulate_pedestals application."""

import pytest

import simtools.applications.simulate_pedestals as app


def test_parser_excludes_redundant_telescope_argument():
    actions = {action.dest for action in app.APPLICATION.build_parser()._actions}

    assert "array_layout_name" in actions
    assert "telescope" not in actions


@pytest.mark.parametrize("software", [["corsika", "sim_telarray"], ["obdeect_camera"]])
def test_supported_pedestal_chain(software):
    app._validate_pedestal_chain(software)


@pytest.mark.parametrize("software", [["corsika"], ["sim_telarray"]])
def test_unsupported_pedestal_chain(software):
    with pytest.raises(ValueError, match="Pedestal simulations require"):
        app._validate_pedestal_chain(software)
