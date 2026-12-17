"""Element, parameter and table access for model reports.

Reports read the model through :class:`model_repository.repository.ModelRepository`:
production tables give the elements of a model version, bundles give the resolved parameter
records (value, parameter version, owning production table) and descriptors give the
parameter descriptions.
"""

import re
from pathlib import Path

from simtools.data_model import model_schema
from simtools.utils import names

TABLE_FIELD = "table"
# Bundle-relative table path: directories and a file name made of plain names. Each name starts
# with a word character, which rules out absolute paths and "." or ".." segments.
TABLE_REFERENCE = re.compile(r"(?:\w[\w.-]*/)*(\w[\w.-]*)")
GLOBAL_TABLE = "global"
SITE_PREFIX = "OBS-"

ARRAY_LAYOUT = "array.layout"
ARRAY_TRIGGERS = "array.trigger.configuration"
CAMERA_PIXEL_LAYOUT = "telescope.camera.pixel.layout"
CAMERA_PIXEL_TYPES = "telescope.camera.pixel.geometry"
CAMERA_ROTATION = "telescope.camera.rotation"
CAMERA_TRIGGER_GROUPS = "telescope.camera.trigger.group.definition"
CAMERA_TRIGGER_MEMBERS = "telescope.camera.trigger.group.members"
CAMERA_READOUT_WINDOW = "telescope.camera.readout.window"
FLASHER_PULSE_SHAPE = "light_source.emission.pulse_shape"
MIRROR_LIST = "telescope.optics.primary.segmented.mirror_panel"
PRIMARY_SEGMENTATION = "telescope.optics.primary.aspheric.mirror_panel"
SECONDARY_SEGMENTATION = "telescope.optics.secondary.mirror_panel"


def collection_of(name):
    """Return the collection (telescopes, calibration_devices, sites) of a production table.

    Returns None for tables that are not array elements or sites (e.g. ``global``).
    """
    try:
        return names.get_collection_name_from_array_element_name(name, array_elements_only=False)
    except ValueError:
        return None


def element_names(model_reader, model_version, collection):
    """Return the production table names of one collection for a model version (sorted)."""
    return [
        name
        for name in model_reader.production_table_names(model_version)
        if collection_of(name) == collection
    ]


def versions_with_element(model_reader, element):
    """Return the model versions that contain a production table, oldest first."""
    return [
        version
        for version in model_reader.model_versions()
        if element in model_reader.production_table_names(version)
    ]


def design_model(model_reader, model_version, element):
    """Return the design production table an element inherits from (None if none)."""
    if element not in model_reader.production_table_names(model_version):
        return None
    return model_reader.production_table(model_version, element).get("design")


def model_update_info(model_reader, model_version):
    """Return the release record of a model version (empty dict if none)."""
    return model_reader.release_info(model_version) or {}


def resolved_parameters(model_reader, model_version, element, site=None):
    """Return the parameter records of an element as seen by its array element or site.

    The lookup order follows ``ModelParameter``: the element (including its design), its
    site (``OBS-<site>``) and the global table. Each record is a copy holding ``value``,
    ``parameter_version``, ``owner`` (production table that defines it) and ``schema_version``.

    Parameters
    ----------
    site : str, optional
        Site of the element (North or South). Needed for designs without a telescope position;
        otherwise the site follows from the element's position.
    """
    tables = [element]
    if not element.startswith(SITE_PREFIX) and element != GLOBAL_TABLE:
        tables.append(
            f"{SITE_PREFIX}{site}" if site else model_reader.site_of(model_version, element)
        )
    if element != GLOBAL_TABLE:
        tables.append(GLOBAL_TABLE)
    records = {}
    for table in dict.fromkeys(tables):
        for path, record in model_reader.bundle(model_version, table).parameters.items():
            records.setdefault(path, dict(record))
    return records


def owned_parameters(model_reader, model_version, element):
    """Return the parameter records defined by an element itself (not inherited)."""
    return {
        path: record
        for path, record in model_reader.bundle(model_version, element).parameters.items()
        if record["owner"] == element
    }


def table_reference(value):
    """Return the bundle-relative table file of a table-valued record value, or None."""
    if isinstance(value, dict) and isinstance(value.get(TABLE_FIELD), str):
        return value[TABLE_FIELD]
    return None


def calibration_elements_with_designs(model_reader, model_version):
    """Return the calibration devices of a model version and their design models (no duplicates)."""
    elements = element_names(model_reader, model_version, "calibration_devices")
    designs = []
    for element in elements:
        design = design_model(model_reader, model_version, element)
        if design and design not in elements and design not in designs:
            designs.append(design)
    return [*elements, *designs]


def node_value(value):
    """Return the payload of a ``{"value": ...}`` node (other values are returned unchanged)."""
    if isinstance(value, dict) and "value" in value and set(value) <= {"value", "unit"}:
        return value["value"]
    return value


def export_table_files(model_reader, model_version, records, destination):
    """Write the table files referenced by records into a directory.

    Parameters
    ----------
    model_reader : ModelRepository
        Repository that holds the tables.
    model_version : str
        Model version of the records.
    records : dict
        ``{path: record}`` as returned by :func:`resolved_parameters`.
    destination : str or Path
        Directory to write into (created if needed).

    Returns
    -------
    dict
        ``{path: Path}`` of the written table files.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    exported = {}
    for path, record in records.items():
        reference = table_reference(record["value"])
        if reference is None:
            continue
        match = TABLE_REFERENCE.fullmatch(reference)
        if match is None:
            raise ValueError(
                f"Table reference must be a relative path of plain names: {reference!r}"
            )
        root = destination.resolve()
        target = (root / match.group(1)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Table file escapes the destination directory: {reference!r}")
        target.write_bytes(
            model_reader.bundle(model_version, record["owner"]).table_bytes(reference)
        )
        exported[path] = target
    return exported


def parameter_description(path):
    """Return the description of a parameter path from its descriptor (None if unknown)."""
    return model_schema.all_descriptors().get(path, {}).get("description")


def parameter_section(path):
    """Return the report section of a parameter path (e.g. ``camera`` for telescope.camera.x)."""
    parts = path.split(".")
    return parts[1] if len(parts) > 2 else parts[0]


def table_heading(path):
    """Return the heading of a table-valued parameter section."""
    if path == ARRAY_LAYOUT:
        return "Array Layouts"
    if path == ARRAY_TRIGGERS:
        return "Array Trigger Configurations"
    return path.split(".")[-1].replace("_", " ").title()


def anchor(heading):
    """Return the Markdown anchor of a heading."""
    return heading.lower().replace(" ", "-")
