"""MC model of a telescope."""

import logging

import astropy.units as u
import numpy as np

from simtools.model.camera import Camera
from simtools.model.mirrors import Mirrors
from simtools.model.model_parameter import InvalidModelParameterError, ModelParameter
from simtools.utils import names
from simtools.utils.value_conversion import normalize_model_enum

CAMERA_PIXELS_LAYOUT_PATH = "telescope.camera.pixel.layout"
CAMERA_PIXEL_ENABLED_PATH = "telescope.camera.pixel.enabled"
#: Name suffix of each calibration device type paired with a telescope design.
CALIBRATION_DEVICE_SUFFIXES = {"flat_fielding": "", "flat_fielding_dc": "-DC"}
CAMERA_PIXEL_TYPES_PATH = "telescope.camera.pixel.geometry"
CAMERA_ROTATION_PATH = "telescope.camera.rotation"
EFFECTIVE_FOCAL_LENGTH_PATH = "telescope.derived.effective_focal_length"
FOCAL_LENGTH_PATH = "telescope.optics.focal_length"
FACETS_PATH = "telescope.optics.primary.segmented.mirror_panel"
OPTICS_PROPERTIES_PATH = "telescope.derived.optics_properties"
TELESCOPE_POSITION_PATH = "telescope.position"
COORDINATE_SYSTEMS = ("ground", "utm")


def trigger_threshold_parameter(trigger):
    """Return the threshold parameter for a model trigger type, or None if unknown."""
    return {
        "analogsum": "asum_threshold",
        "digitalsum": "dsum_threshold",
        "majority": "discriminator_threshold",
    }.get(normalize_model_enum(trigger))


class TelescopeModel(ModelParameter):
    """
    TelescopeModel represents the MC model of an individual telescope.

    TelescopeModel contains parameter values for a specific telescope model, identified by
    dotted parameter paths.

    Parameters
    ----------
    site: str
        Site name (e.g., South or North).
    telescope_name: str
        Telescope name (ex. LSTN-01, LSTN-design, ...).
    model_version: str
        Model version.
    label: str, optional
        Instance label.
    overwrite_model_parameter_dict: dict, optional
        Dictionary ``{element: {path: value}}`` to overwrite model parameters in memory.
    model_reader: ModelRepository, optional
        Model repository. Defaults to the run context or the environment.
    model_directory: pathlib.Path or str, optional
        Directory for generated model assets and sim_telarray configuration files.
    context: RunContext, optional
        Run context.
    """

    def __init__(
        self,
        site,
        telescope_name,
        model_version,
        label=None,
        overwrite_model_parameter_dict=None,
        model_reader=None,
        model_directory=None,
        context=None,
    ):
        """Initialize TelescopeModel."""
        super().__init__(
            site=site,
            array_element_name=telescope_name,
            model_version=model_version,
            label=label,
            overwrite_model_parameter_dict=overwrite_model_parameter_dict,
            model_reader=model_reader,
            model_directory=model_directory,
            context=context,
        )

        self._logger = logging.getLogger(__name__)

        self._mirrors = None
        self._camera = None

    @property
    def mirrors(self):
        """Load the mirror information if the class instance hasn't done it yet."""
        if self._mirrors is None:
            self._load_mirrors()
        return self._mirrors

    @property
    def camera(self):
        """Load the camera information if the class instance hasn't done it yet."""
        if self._camera is None:
            self._load_camera()
        return self._camera

    def _load_mirrors(self):
        """Load the attribute mirrors from the facet table of the primary mirror."""
        self._mirrors = Mirrors(self.table(FACETS_PATH))

    def get_telescope_effective_focal_length(
        self, unit: str = "m", return_focal_length_if_zero: bool = False
    ) -> float:
        """
        Return effective focal length.

        Parameters
        ----------
        unit: str
            Unit of the effective focal length. Default is 'm'.
        return_focal_length_if_zero: bool
            If True, return the focal length if the effective focal length is 0.

        Returns
        -------
        float:
            Effective focal length.
        """
        eff_focal_length = self.quantity(EFFECTIVE_FOCAL_LENGTH_PATH, "mean").to_value(unit)
        if return_focal_length_if_zero and np.isclose(eff_focal_length, 0.0):
            self._logger.warning("Using focal_length because effective_focal_length is 0")
            return self.quantity(FOCAL_LENGTH_PATH).to_value(unit)
        return eff_focal_length

    def _load_camera(self):
        """Load the camera from its model parameters."""
        configuration = {
            "rotate": self.quantity(CAMERA_ROTATION_PATH).to_value(u.deg),
            "pixel_types": self.value(CAMERA_PIXEL_TYPES_PATH)["value"],
            "pixels": self.table(CAMERA_PIXELS_LAYOUT_PATH),
            "enabled": self._pixel_enabled(),
        }
        focal_length = self.get_telescope_effective_focal_length("cm", True)
        self._camera = Camera.from_configuration(self.name, configuration, focal_length)

    def _pixel_enabled(self):
        """Return the on/off status by pixel_id (pixels without an entry are on)."""
        if not self.has(CAMERA_PIXEL_ENABLED_PATH):
            return {}
        return {
            int(row["pixel_id"]): bool(row["enabled"])
            for row in self.table(CAMERA_PIXEL_ENABLED_PATH)
        }

    def get_on_axis_eff_optical_area(self) -> u.Quantity:
        """Return the on-axis effective optical area of this telescope."""
        ray_tracing_data = self.table(OPTICS_PROPERTIES_PATH)
        if not np.isclose(ray_tracing_data["off_axis_angle"][0], 0):
            msg = (
                f"No value for the on-axis effective optical area exists."
                f" The minimum off-axis angle is {ray_tracing_data['off_axis_angle'][0]}"
            )
            raise ValueError(msg)
        return u.Quantity(ray_tracing_data["eff_area"][0], ray_tracing_data["eff_area"].unit)

    def position(self, coordinate_system: str = "ground") -> list:
        """
        Get coordinates in the given system.

        Parameters
        ----------
        coordinate_system: str
            Coordinates system ('ground' or 'utm'). Default is 'ground'.

        Returns
        -------
        list :
            List of telescope position (x, y, z) in the requested coordinate system.

        Raises
        ------
        InvalidModelParameterError
            If the coordinate system is not found.
        """
        if coordinate_system not in COORDINATE_SYSTEMS:
            raise InvalidModelParameterError(f"Coordinate system {coordinate_system} not found.")
        if coordinate_system not in self.value(TELESCOPE_POSITION_PATH):
            raise InvalidModelParameterError(
                f"{TELESCOPE_POSITION_PATH} of {self.name} has no {coordinate_system} coordinates."
            )
        return [
            self.quantity(TELESCOPE_POSITION_PATH, f"{coordinate_system}.{axis}")
            for axis in ("x", "y", "z")
        ]

    def get_calibration_device_name(self, device_type):
        """
        Get the calibration device name of this telescope.

        The ``flat_fielding`` device is the flat-fielding device of the telescope design (see
        :func:`utils.names.get_flat_fielding_device_name`); the ``flat_fielding_dc``
        device (continuous illumination) has the same name with the suffix ``-DC``. A device
        exists if the model version has a production table for it.

        Parameters
        ----------
        device_type: str
            Type of the calibration device ('flat_fielding' or 'flat_fielding_dc').

        Returns
        -------
        str or None
            Calibration device name or None if there is none.
        """
        if device_type not in CALIBRATION_DEVICE_SUFFIXES:
            return None
        device_name = names.get_flat_fielding_device_name(self.design_model)
        if device_name is None:
            return None
        device_name += CALIBRATION_DEVICE_SUFFIXES[device_type]
        if device_name not in self.model_reader.production_table_names(self.model_version):
            return None
        return device_name
