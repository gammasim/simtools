"""Fixtures of the model unit tests."""

from pathlib import Path

import pytest

from tests.unit_tests.builders.model_export import (
    global_parameters,
    site_parameters,
    telescope_parameters,
    write_bundle,
)


@pytest.fixture
def bundles(tmp_test_directory):
    """Write telescope, site and global bundles and return their directories."""
    root = Path(tmp_test_directory) / "bundles"
    telescope = root / "LSTN-01"
    site = root / "OBS-North"
    global_dir = root / "global"
    write_bundle(telescope, "LSTN-01", telescope_parameters())
    write_bundle(site, "OBS-North", site_parameters())
    write_bundle(global_dir, "global", global_parameters())
    return telescope, site, global_dir
