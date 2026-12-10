"""Command-line interface for the camera-window transmittance derivation."""

import simtools.applications.derive_camera_window_transmittance as application


def test_parser_exposes_model_and_output_arguments():
    actions = {action.dest for action in application.APPLICATION.build_parser()._actions}
    assert {
        "site",
        "telescope",
        "model_version",
        "output_file",
        "output_path",
        "refractive_index_file",
    } <= actions
