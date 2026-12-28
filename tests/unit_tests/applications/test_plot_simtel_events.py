from simtools.applications import plot_simtel_events as app
from simtools.configuration.commandline_parser import CommandLineParser


def _default_arguments():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)
    return vars(parser.parse_args(["--simtel_file", "events.simtel.zst"]))


def test_pixel_step_default_does_not_decimate_waveforms():
    assert _default_arguments()["pixel_step"] is None
