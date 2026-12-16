"""Definition and modeling of a calibration device."""

import logging

import astropy.units as u
import numpy as np

from simtools.model.model_parameter import InvalidModelParameterError, ModelParameter

SPECTRUM_PATH = "light_source.emission.spectrum"
DC_PIXEL_RATE_PATH = "light_source.emission.dc_illumination.pixel_rate"
DC_RELATIVE_PHOTONS_PATH = "light_source.emission.dc_illumination.relative_photons_at_pixel"


class CalibrationModel(ModelParameter):
    """
    CalibrationModel represents the MC model of an individual calibration device.

    It provides functionality to read the required parameters from the
    simulation-model repository.

    Parameters
    ----------
    site: str
        Site name (e.g., South or North).
    calibration_device_model_name: str
        Calibration device model name (ex. ILLS-01, ILLN-01, ...).
    model_version: str
        Model version.
    label: str, optional
        Instance label. Important for output file naming.
    overwrite_model_parameter_dict: dict, optional
        Dictionary to overwrite model parameters with provided values.
    model_directory: pathlib.Path or str, optional
        Directory for generated model assets and sim_telarray configuration files.
    """

    def __init__(
        self,
        site,
        calibration_device_model_name,
        model_version,
        label=None,
        overwrite_model_parameter_dict=None,
        model_reader=None,
        model_directory=None,
        context=None,
    ):
        """Initialize CalibrationModel."""
        super().__init__(
            site=site,
            array_element_name=calibration_device_model_name,
            model_version=model_version,
            label=label,
            overwrite_model_parameter_dict=overwrite_model_parameter_dict,
            model_reader=model_reader,
            model_directory=model_directory,
            context=context,
        )

        self._logger = logging.getLogger(__name__)


def emission_wavelength(model):
    """
    Return the emission wavelength of a light-source model.

    The emission spectrum is monochromatic or a table of relative intensity versus wavelength;
    a table is accepted only if it has a single wavelength (the light-emission simulations use
    one fixed wavelength).

    Parameters
    ----------
    model: ModelParameter
        Light-source (calibration device) model.

    Returns
    -------
    astropy.units.Quantity
        Emission wavelength.

    Raises
    ------
    InvalidModelParameterError
        If the spectrum is a table with several wavelengths.
    """
    if "wavelength" in model.value(SPECTRUM_PATH):
        return model.quantity(SPECTRUM_PATH, "wavelength")
    wavelengths = model.table(SPECTRUM_PATH)["wavelength"]
    if len(wavelengths) != 1:
        raise InvalidModelParameterError(
            f"{model.name}: the tabulated emission spectrum has {len(wavelengths)} wavelengths; "
            "only a monochromatic spectrum is supported for light-emission simulations."
        )
    return u.Quantity(wavelengths[0], wavelengths.unit)


def emission_wavelength_fwhm(model):
    """
    Return the full width at half maximum of the emission spectrum of a light-source model.

    Parameters
    ----------
    model: ModelParameter
        Light-source (calibration device) model.

    Returns
    -------
    astropy.units.Quantity
        FWHM of a Gaussian spectrum; zero for any other spectrum (monochromatic emission).
    """
    spectrum = model.value(SPECTRUM_PATH)
    if spectrum.get("type") != "gaussian":
        return 0.0 * u.nm
    return model.quantity(SPECTRUM_PATH, "fwhm")


def dc_pixel_rate(model):
    """
    Return the nominal photoelectron rate per pixel of a continuous (DC) light source.

    Parameters
    ----------
    model: ModelParameter
        DC light-source (calibration device) model.

    Returns
    -------
    astropy.units.Quantity
        Pixel rate (frequency).
    """
    return model.quantity(DC_PIXEL_RATE_PATH)


def dc_relative_photons(model):
    """
    Return the relative photon illumination of each pixel of a continuous (DC) light source.

    Parameters
    ----------
    model: ModelParameter
        DC light-source (calibration device) model.

    Returns
    -------
    numpy.ndarray
        Relative photons, indexed by pixel ID (zero for pixels not listed).

    Raises
    ------
    InvalidModelParameterError
        If a pixel ID is negative or listed twice.
    """
    table = model.table(DC_RELATIVE_PHOTONS_PATH)
    pixel_ids = np.asarray(table["pixel_id"], dtype=int)
    if len(pixel_ids) == 0:
        return np.zeros(0)
    if np.any(pixel_ids < 0) or len(np.unique(pixel_ids)) != len(pixel_ids):
        raise InvalidModelParameterError(
            f"{model.name}: the DC relative photon table needs unique non-negative pixel IDs."
        )
    relative = np.zeros(int(pixel_ids.max()) + 1)
    relative[pixel_ids] = np.asarray(table["relative_photons"], dtype=float)
    return relative
