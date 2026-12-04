"""Tests for the reference defaults used in the obdeect model translation."""

from simtools.camera.backends.obdeect.model import _Source
from simtools.camera.backends.obdeect.reference_defaults import (
    SIM_DEFAULT_REVISION,
    SIM_DEFAULT_SOURCE,
    SIM_TELARRAY_DEFAULTS,
)


def test_reference_defaults_record_source_and_revision():
    source = _Source({}, None)
    for name, (value, unit) in SIM_TELARRAY_DEFAULTS.items():
        assert source.value(name) == value
        assert source.used[name]["unit"] == unit
        assert source.used[name]["instrument"] == SIM_DEFAULT_SOURCE
        assert source.used[name]["version"] == SIM_DEFAULT_REVISION
        assert len(source.used[name]["sha256"]) == 64
