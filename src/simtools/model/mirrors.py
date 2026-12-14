"""Definition and modeling of mirror panels."""

import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

#: Optical train selection of a dual-mirror telescope.
DUAL_MIRROR_SELECTION = "dual_mirror"

#: Path of the optical train type of a telescope.
OPTICS_TYPE_PATH = "telescope.optics.type"

#: Path of the segmentation of the primary mirror.
PRIMARY_SEGMENTATION_PATH = "telescope.optics.primary.segmentation"

#: Columns required in a facet (mirror) table.
REQUIRED_MIRROR_COLUMNS = (
    "mirror_panel_id",
    "mirror_x",
    "mirror_y",
    "mirror_diameter",
    "focal_length",
    "shape_type",
)

#: Facet geometry codes (sim_telarray): circle, hexagon flat to x, square, hexagon flat to y.
FACET_SHAPE_CODES = (0, 1, 2, 3)


class InvalidMirrorListFileError(Exception):
    """Exception for invalid mirror list file."""


def is_dual_mirror(telescope_model):
    """Return whether a telescope model describes a dual-mirror telescope."""
    return telescope_model.value(OPTICS_TYPE_PATH)["selected"] == DUAL_MIRROR_SELECTION


def uses_segmented_dual_mirror_geometry(telescope_model):
    """Return whether the primary-mirror geometry of a dual-mirror telescope is segmented."""
    return bool(
        is_dual_mirror(telescope_model)
        and telescope_model.has(PRIMARY_SEGMENTATION_PATH)
        and telescope_model.value(PRIMARY_SEGMENTATION_PATH)["value"]
    )


def shape_code(shape, rotation=0.0):
    """
    Return the geometry code of a facet or camera shape.

    Codes: 0 circle, 1 hexagon with rotation 30 deg, 2 square, 3 hexagon with rotation 0 deg.

    Parameters
    ----------
    shape: str
        Shape type (circle, hexagon or square).
    rotation: float
        Shape rotation in deg (used for hexagons only).

    Raises
    ------
    ValueError
        If the shape type or the hexagon rotation has no geometry code.
    """
    if shape == "circle":
        return 0
    if shape == "square":
        return 2
    if shape == "hexagon":
        angle = float(rotation or 0.0) % 60.0
        if np.isclose(angle, 0.0):
            return 3
        if np.isclose(angle, 30.0):
            return 1
        raise ValueError(f"Hexagon rotation {rotation} deg has no geometry code (0 or 30 deg).")
    raise ValueError(f"Unknown shape type {shape}; expected circle, hexagon or square.")


class Mirrors:
    """
    Mirrors class, created from the facet (mirror panel) table of a telescope.

    Parameters
    ----------
    mirror_list: astropy.table.Table or str or Path
        Facet table (see ``telescope.optics.primary.segmented.facets``), or the path of an
        ECSV file with this table.
    """

    def __init__(self, mirror_list):
        """Initialize Mirrors."""
        self._logger = logging.getLogger(__name__)
        self._logger.debug("Mirrors Init")

        self.mirror_table = self._read_mirror_list(mirror_list)
        self.number_of_mirrors = len(self.mirror_table)
        self.mirror_diameter = u.Quantity(self.mirror_table["mirror_diameter"])[0]
        self.shape_type = int(self.mirror_table["shape_code"][0])

    @staticmethod
    def _read_mirror_list(mirror_list):
        """Return the facet table with the geometry code of each facet (column shape_code)."""
        if isinstance(mirror_list, Table):
            table = mirror_list.copy()
        else:
            if Path(mirror_list).suffix.lower() != ".ecsv":
                raise InvalidMirrorListFileError(
                    f"Mirror list {mirror_list} must be an ECSV table of the facet layout."
                )
            table = Table.read(mirror_list, format="ascii.ecsv")
        missing = [column for column in REQUIRED_MIRROR_COLUMNS if column not in table.colnames]
        if missing:
            raise InvalidMirrorListFileError(f"Mirror list misses required columns {missing}.")
        if len(table) == 0:
            raise InvalidMirrorListFileError("Mirror list contains no mirrors.")
        codes = np.asarray(table["shape_type"], dtype=float)
        if not np.all(np.isin(codes, FACET_SHAPE_CODES)):
            raise InvalidMirrorListFileError(
                f"Mirror list has shape_type codes outside {FACET_SHAPE_CODES}."
            )
        table["shape_code"] = codes.astype(int)
        return table

    def get_single_mirror_parameters(self, number: int) -> tuple:
        """
        Get parameters for a single mirror given by number.

        Parameters
        ----------
        number: int
            Mirror number (mirror_panel_id) of desired parameters. The first mirror is used
            if the number is not in the table.

        Returns
        -------
        tuple
            (pos_x, pos_y, mirror_diameter, focal_length, shape_code): X, Y positions, mirror
            diameter, focal length and geometry code of the mirror.
        """
        mask = np.asarray(self.mirror_table["mirror_panel_id"] == number)
        if not np.any(mask):
            self._logger.debug(f"Mirror id{number} not in table, using first mirror instead")
            mask[0] = True
        row = self.mirror_table[mask][0]
        return (
            u.Quantity(row["mirror_x"], self.mirror_table["mirror_x"].unit),
            u.Quantity(row["mirror_y"], self.mirror_table["mirror_y"].unit),
            u.Quantity(row["mirror_diameter"], self.mirror_table["mirror_diameter"].unit),
            u.Quantity(row["focal_length"], self.mirror_table["focal_length"].unit),
            u.Quantity(row["shape_code"]),
        )

    def plot_mirror_layout(self):
        """Plot the mirror layout (not implemented yet)."""
