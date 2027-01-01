#!/usr/bin/python3

"""Tests for simulate_illuminator application."""

from unittest.mock import Mock

import pytest

_ILLUMINATOR = "ILLN-01"
_TELESCOPE = "MSTN-04"


def test_write_hdata_argument():
    from simtools.applications.simulate_illuminator import APPLICATION

    parser = APPLICATION.build_parser()
    assert parser.parse_args([]).write_hdata is False
    assert parser.parse_args(["--write_hdata"]).write_hdata is True


def _pair_selection_args(simulate_all, light_source=None, telescope=None):
    """Return the arguments read by the pair-selection validation."""
    return {"simulate_all": simulate_all, "light_source": light_source, "telescope": telescope}


@pytest.mark.parametrize(
    ("simulate_all", "light_source", "telescope", "is_valid"),
    [
        (True, None, None, True),
        (True, _ILLUMINATOR, None, True),
        (False, _ILLUMINATOR, _TELESCOPE, True),
        (False, None, None, False),
        (False, _ILLUMINATOR, None, False),
        (False, None, _TELESCOPE, False),
    ],
)
def test_validate_pair_selection(simulate_all, light_source, telescope, is_valid):
    from simtools.applications.simulate_illuminator import _validate_pair_selection

    parser = Mock()
    _validate_pair_selection(
        _pair_selection_args(simulate_all, light_source, telescope), {}, parser
    )

    if is_valid:
        parser.error.assert_not_called()
    else:
        parser.error.assert_called_once()
        assert "required for single-pair mode" in parser.error.call_args.args[0]


@pytest.mark.parametrize(
    ("wavelength", "is_valid"),
    [(None, False), ([], False), ([355], True), ([355, 473], False)],
)
def test_image_summary_requires_one_wavelength(wavelength, is_valid):
    from simtools.applications.simulate_illuminator import _validate_pair_selection

    parser = Mock()
    args = _pair_selection_args(False, _ILLUMINATOR, _TELESCOPE)
    _validate_pair_selection(args | {"image_summary": True, "wavelength": wavelength}, {}, parser)

    if is_valid:
        parser.error.assert_not_called()
    else:
        parser.error.assert_called_once_with("--image_summary requires exactly one --wavelength.")


def test_main_runs_the_illuminator_simulation(mocker):
    from simtools.applications import simulate_illuminator

    context = Mock(args={})
    mocker.patch.object(type(simulate_illuminator.APPLICATION), "start", return_value=context)
    simulation = mocker.patch.object(simulate_illuminator, "simulate_illuminators")
    summary = mocker.patch.object(simulate_illuminator.illuminator, "write_image_summary")
    simulate_illuminator.main()
    simulation.assert_called_once_with(context)
    summary.assert_not_called()

    context.args = {"image_summary": True}
    simulate_illuminator.main()
    summary.assert_called_once_with(context)


def test_image_summary_requires_single_pair():
    from simtools.applications.simulate_illuminator import _validate_pair_selection

    parser = Mock()
    _validate_pair_selection(_pair_selection_args(True) | {"image_summary": True}, {}, parser)
    parser.error.assert_called_once_with("--image_summary requires single-pair mode.")
