"""FITS integration-output validators."""

from simtools.sim_events.fits_output_validation import (
    validate_reduced_event_data_file,
    validate_trigger_histograms_file,
)
from simtools.testing import assertions


def validate_datasets(path, required=None, minimum_rows=None):
    """Validate configured FITS datasets and their minimum row counts."""
    if not str(path).lower().endswith((".fits", ".fits.gz", ".fits.zst")):
        raise AssertionError(f"FITS dataset checks require a FITS output file, got {path}.")
    if required:
        assertions.assert_fits_tables(path, required)
    if minimum_rows:
        assertions.assert_fits_table_min_rows(path, minimum_rows)


def validate_product(path, product):
    """Validate one structured FITS product using its registered validator."""
    validators = {
        "reduced_event_data": validate_reduced_event_data_file,
        "trigger_histograms": validate_trigger_histograms_file,
    }
    try:
        validator = validators[product]
    except KeyError as exc:
        raise ValueError(f"Unsupported FITS product '{product}'.") from exc
    validator(path)
