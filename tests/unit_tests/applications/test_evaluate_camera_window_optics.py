"""Command-line interface for the camera-window comparison."""

import math

import simtools.applications.evaluate_camera_window_optics as application


def test_parser_exposes_study_settings():
    actions = {action.dest: action for action in application.APPLICATION.build_parser()._actions}
    assert math.isclose(actions["wavelength_nm"].default, 400.0)
    assert math.isclose(actions["camera_azimuth_deg"].default, 0.0, abs_tol=1e-12)
    assert actions["instrument_seed"].default == 1
    assert actions["simulation_seed"].default == 1
    assert "offset_step" in actions
    assert "number_of_photons" in actions
