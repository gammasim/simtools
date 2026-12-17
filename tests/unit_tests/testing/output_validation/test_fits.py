"""Tests for FITS output validators."""

from pathlib import Path

import pytest

from simtools.testing.output_validation import fits


def test_validate_tables_rejects_non_fits_output():
    with pytest.raises(AssertionError, match="require a FITS output file"):
        fits.validate_datasets(Path("output.txt"), required=["DATA"])


def test_validate_tables_allows_optional_checks_to_be_omitted():
    fits.validate_datasets(Path("output.fits.zst"))


def test_fits_validators_dispatch(mocker):
    path = Path("output.fits.zst")
    required = mocker.patch.object(fits.assertions, "assert_fits_tables")
    minimum = mocker.patch.object(fits.assertions, "assert_fits_table_min_rows")
    fits.validate_datasets(path, required=["DATA"], minimum_rows={"DATA": 1})
    required.assert_called_once_with(path, ["DATA"])
    minimum.assert_called_once_with(path, {"DATA": 1})

    product = mocker.patch.object(fits, "validate_reduced_event_data_file")
    fits.validate_product(path, "reduced_event_data")
    product.assert_called_once_with(path)
    with pytest.raises(ValueError, match="Unsupported FITS product"):
        fits.validate_product(path, "missing")
