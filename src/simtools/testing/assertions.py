"""Functions asserting certain conditions are met (used e.g., in integration tests)."""

import json
import logging
from pathlib import Path

import yaml
from astropy.io.fits import BinTableHDU

from simtools.io import table_handler
from simtools.io.log_inspector import check_plain_logs, check_tar_logs
from simtools.simtel import output_validation as validate_run_outputs

_logger = logging.getLogger(__name__)


def assert_file_type(file_type, file_name):
    """
    Assert that the file is of the given type.

    Parameters
    ----------
    file_type: str
        File type (json, yaml).
    file_name: str
        File name.

    """
    if file_type == "json":
        try:
            with open(file_name, encoding="utf-8") as file:
                json.load(file)
            return True
        except json.JSONDecodeError, FileNotFoundError:
            return False
    if file_type in ("yaml", "yml"):
        if Path(file_name).suffix[1:] not in ("yaml", "yml"):
            return False
        try:
            with open(file_name, encoding="utf-8") as file:
                yaml.safe_load(file)
            return True
        except yaml.YAMLError, FileNotFoundError:
            return False

    # no dedicated tests for other file types, checking suffix only
    _logger.info(f"File type test is checking suffix only for {file_name} (suffix: {file_type}))")
    return Path(file_name).suffix[1:] == file_type


def _named_bintable(hdus, file_name, table_name):
    """Return the binary table HDU with the given name or raise AssertionError."""
    try:
        hdu = hdus[table_name]
    except KeyError as exc:
        raise AssertionError(f"FITS file {file_name} has no table named '{table_name}'.") from exc
    if not isinstance(hdu, BinTableHDU):
        raise AssertionError(f"FITS file {file_name} entry '{table_name}' is not a binary table.")
    return hdu


def assert_fits_tables(file_name, expected_tables):
    """Assert that a FITS file contains the requested binary table extensions."""
    with table_handler.open_fits(file_name) as hdus:
        missing = []
        for table_name in expected_tables:
            try:
                _named_bintable(hdus, file_name, table_name)
            except AssertionError:
                missing.append(table_name)
        if missing:
            available = [hdu.name for hdu in hdus if isinstance(hdu, BinTableHDU)]
            raise AssertionError(
                f"FITS file {file_name} is missing tables {missing}. Available tables: {available}"
            )
    return True


def assert_fits_table_min_rows(file_name, expected_min_rows):
    """Assert that named FITS binary tables meet minimum row counts."""
    with table_handler.open_fits(file_name) as hdus:
        for table_name, minimum_rows in expected_min_rows.items():
            hdu = _named_bintable(hdus, file_name, table_name)
            actual_rows = hdu.header["NAXIS2"]
            if actual_rows < minimum_rows:
                raise AssertionError(
                    f"FITS table '{table_name}' in {file_name} has {actual_rows} row(s), "
                    f"expected at least {minimum_rows}."
                )
    return True


def check_output_from_sim_telarray(file, file_test):
    """
    Check that the sim_telarray simulation result is reasonable and matches the expected output.

    Parameters
    ----------
    file: Path
        Path to the sim_telarray file.
    file_test: dict
        File test description including expected output and metadata.

    Raises
    ------
    ValueError
        If the file is not a zstd compressed file.
    """
    if (
        "expected_sim_telarray_output" not in file_test
        and "expected_sim_telarray_metadata" not in file_test
    ):
        _logger.debug(f"No expected output or metadata provided, skipping checks {file_test}")
        return True

    assert_sim_telarray = []

    event_type = file_test.get("expected_sim_telarray_output") or {}
    event_type = event_type.get("event_type", "shower")
    if "expected_sim_telarray_output" in file_test:
        assert_sim_telarray.append(
            validate_run_outputs.assert_expected_sim_telarray_output_and_event_type(
                file=file,
                expected_sim_telarray_output=file_test["expected_sim_telarray_output"],
                event_type=event_type,
            )
        )
    if "expected_sim_telarray_metadata" in file_test:
        assert_sim_telarray.append(
            validate_run_outputs.assert_expected_sim_telarray_metadata(
                file=file,
                expected_sim_telarray_metadata=file_test["expected_sim_telarray_metadata"],
            )
        )
    if event_type == "shower":
        assert_sim_telarray.append(validate_run_outputs.assert_n_showers_and_energy_range(file))
    if "expected_sim_telarray_output" not in file_test:
        assert_sim_telarray.append(
            validate_run_outputs.assert_events_of_type(file, event_type=event_type)
        )

    return all(assert_sim_telarray)


def check_log_files(log_file, file_test):
    """
    Check log file (plain, tar) for wanted and forbidden patterns.

    Parameters
    ----------
    log_file : str
        Path to the log file.
    file_test : dict
        Dictionary with the test configuration.

    Returns
    -------
    bool
        True if the logs are correct.
    """
    if str(log_file).endswith(".tar.gz"):
        return check_tar_logs(log_file, file_test)
    return check_plain_logs(log_file, file_test)
