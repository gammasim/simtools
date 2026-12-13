#!/usr/bin/python3
"""Definition of site model."""

import logging

import numpy as np
from astropy import units as u

from simtools.model.model_parameter import ModelParameter
from simtools.utils import names

SITE_LOCATION_PATH = "array.location"
GEOMAGNETIC_FIELD_PATH = "conditions.geomagnetic_field"
ARRAY_LAYOUT_PATH = "array.layout"
NSB_SPECTRUM_PATH = "conditions.night_sky.spectrum"


class SiteModel(ModelParameter):
    """
    Representation of an observatory site model.

    The site model includes (among others):

    - Reference point coordinates
    - Array layouts
    - Geomagnetic field parameters
    - NSB parameters

    Parameters
    ----------
    site: str
        Site name (e.g., South or North).
    model_version: str
        Model version.
    label: str, optional
        Instance label.
    overwrite_model_parameter_dict: dict, optional
        Dictionary ``{element: {path: value}}`` to overwrite model parameters in memory.
    model_reader: ModelRepository, optional
        Model repository. Defaults to the run context or the environment.
    context: RunContext, optional
        Run context.
    model_directory: pathlib.Path or str, optional
        Directory for generated model assets and sim_telarray configuration files.
    """

    def __init__(
        self,
        site,
        model_version,
        label=None,
        overwrite_model_parameter_dict=None,
        model_reader=None,
        context=None,
        model_directory=None,
    ):
        """Initialize SiteModel."""
        self._logger = logging.getLogger(__name__)
        self._logger.debug("Init SiteModel for site %s", site)
        super().__init__(
            site=site,
            model_version=model_version,
            label=label,
            overwrite_model_parameter_dict=overwrite_model_parameter_dict,
            model_reader=model_reader,
            context=context,
            model_directory=model_directory,
        )

    def get_reference_point(self):
        """
        Get reference point coordinates.

        Ground coordinates are calculated relative to this point.

        Returns
        -------
        dict
            Reference point coordinates.
        """
        return {
            "center_altitude": self.quantity(SITE_LOCATION_PATH, "reference_point.altitude"),
            "center_northing": self.quantity(SITE_LOCATION_PATH, "reference_point.utm_north"),
            "center_easting": self.quantity(SITE_LOCATION_PATH, "reference_point.utm_east"),
            "epsg_code": self.value(SITE_LOCATION_PATH)["coordinate_system"]["value"],
        }

    def get_corsika_site_parameters(self):
        """
        Get site-related CORSIKA parameters.

        Returns
        -------
        dict
            Observation level and geomagnetic field components of the site.
        """
        return {
            "observation_level": self.quantity(SITE_LOCATION_PATH, "observation_level"),
            "geomagnetic_horizontal": self.quantity(GEOMAGNETIC_FIELD_PATH, "horizontal"),
            "geomagnetic_vertical": self.quantity(GEOMAGNETIC_FIELD_PATH, "vertical"),
            "geomagnetic_direction": self.quantity(GEOMAGNETIC_FIELD_PATH, "direction"),
        }

    def get_array_elements_for_layout(self, layout_name):
        """
        Return list of array elements for a given array layout.

        If ``layout_name`` is not found in the model repository but is a valid,
        concrete telescope name
        (e.g., ``MSTN-05``) belonging to this site, a single-telescope layout is returned
        automatically.

        Parameters
        ----------
        layout_name: str
            Name of the array layout or a single telescope name (e.g., ``MSTN-05``).

        Returns
        -------
        list
            List of array elements.
        """
        for layout in self.value(ARRAY_LAYOUT_PATH)["value"]:
            if layout["name"].lower() == layout_name.lower():
                return layout["elements"]
        validated_name = self._validate_as_single_telescope(layout_name)
        if validated_name is not None:
            self._logger.debug(
                f"Array layout '{layout_name}' not found in the model repository; "
                "treating as single-telescope layout."
            )
            return [validated_name]
        raise ValueError(f"Array layout '{layout_name}' not found in '{self.site}' site model.")

    def _validate_as_single_telescope(self, layout_name):
        """
        Validate that layout_name is a concrete telescope belonging to this site.

        Parameters
        ----------
        layout_name: str
            Candidate telescope name.

        Returns
        -------
        str or None
            Validated and normalized telescope name, or None if not a valid single telescope.
        """
        try:
            validated_name = names.validate_array_element_name(layout_name)
            if names.get_collection_name_from_array_element_name(validated_name) != "telescopes":
                return None
            if names.is_design_type(validated_name):
                return None
            if names.get_site_from_array_element_name(validated_name) != self.site:
                return None
            if validated_name not in self.get_array_elements_of_type(
                names.get_array_element_type_from_name(validated_name)
            ):
                return None
        except ValueError:
            return None
        return validated_name

    def get_array_elements_of_type(self, array_element_type):
        """
        Get all array elements of a given type at this site.

        Elements are the production tables of the model version whose names start with the
        type (e.g. MSTN-). Design and non-element tables are excluded.

        Parameters
        ----------
        array_element_type : str
            Type of the array element (e.g. LSTN, MSTS)

        Returns
        -------
        list
            Sorted list with array element names.
        """
        try:
            names.get_collection_name_from_array_element_name(array_element_type)
        except ValueError:
            return []
        prefix = f"{array_element_type}-"
        return sorted(
            element
            for element in self.model_reader.production_table_names(self.model_version)
            if element.startswith(prefix)
            and not names.is_design_type(element)
            and names.get_site_from_array_element_name(element) == self.site
        )

    def get_list_of_array_layouts(self):
        """
        Get list of available array layouts.

        Returns
        -------
        list
            List of available array layouts
        """
        return [layout["name"] for layout in self.value(ARRAY_LAYOUT_PATH)["value"]]

    def get_nsb_integrated_flux(self, wavelength_min=300 * u.nm, wavelength_max=650 * u.nm):
        """
        Get the integrated flux for the NSB (Night Sky Background) model.

        Returns
        -------
        float
            Integrated flux value.
        """
        table = self.table(NSB_SPECTRUM_PATH)
        table.sort("wavelength")
        wavelength_column = table["wavelength"]
        rate_column = table["differential_photon_rate"]
        wl = getattr(wavelength_column, "quantity", wavelength_column).to(u.nm)
        rate = getattr(rate_column, "quantity", rate_column).to(1 / (u.nm * u.cm**2 * u.ns * u.sr))
        mask = (wl >= wavelength_min) & (wl <= wavelength_max)
        integral_cm2 = np.trapezoid(rate[mask], wl[mask])
        self._logger.debug(
            f"NSB integral between {wavelength_min} and {wavelength_max}: {integral_cm2}"
        )
        return float(getattr(integral_cm2, "value", integral_cm2))
