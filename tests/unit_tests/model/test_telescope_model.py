#!/usr/bin/python3

from simtools.model.telescope_model import trigger_threshold_parameter


def test_trigger_threshold_parameter():
    assert trigger_threshold_parameter("analogsum") == "asum_threshold"
    assert trigger_threshold_parameter("unknown_trigger") is None
