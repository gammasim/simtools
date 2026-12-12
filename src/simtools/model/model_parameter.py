#!/usr/bin/python3
"""Base class for the simulation model of one element (telescope, light source or site)."""

import copy
import functools
import logging
from pathlib import Path

import astropy.units as u

from simtools.data_model import model_schema
from simtools.model import model_export
from simtools.model_repository.asset_names import qualify_exported_tables
from simtools.model_repository.reader import resolve_model_reader
from simtools.runtime.context import RunContext
from simtools.utils import names

GLOBAL_ELEMENT = "global"
SITE_ELEMENT_PREFIX = "OBS-"


class InvalidModelParameterError(ValueError):
    """Exception for an unknown or invalid model parameter path."""


class ModelParameter:
    """
    Resolved simulation model of one element.

    Parameters are identified by dotted paths (e.g. ``telescope.optics.focal_surface``).
    A path is looked up in the element's own records, then in its site records, then in
    the global records.

    Parameters
    ----------
    model_version: str
        Model version (e.g. 6.0.0).
    site: str, optional
        Site name (North or South). Required for site models and for elements whose site
        does not follow from the model (light sources without a site in their name).
    array_element_name: str, optional
        Element name (e.g. LSTN-01, LSTN-design, ILLN-01). None for a site model.
    label: str, optional
        Instance label. Used for output file naming.
    overwrite_model_parameter_dict: dict, optional
        In-memory overrides ``{element: {path: value}}``. Elements are this model's
        element, its design, its site (``OBS-<site>``) or ``global``.
    model_reader: ModelRepository, optional
        Model repository. Defaults to the run context or the environment.
    model_directory: pathlib.Path or str, optional
        Directory for generated model assets and sim_telarray configuration files.
    context: RunContext, optional
        Run context.
    """

    def __init__(
        self,
        model_version,
        site=None,
        array_element_name=None,
        label=None,
        overwrite_model_parameter_dict=None,
        model_reader=None,
        model_directory=None,
        context=None,
    ):
        self._logger = logging.getLogger(__name__)
        self.context = context or RunContext.from_environment()
        self.io_handler = self.context.paths
        self.model_reader = resolve_model_reader(model_reader, self.context)
        if self.model_reader is None:
            raise RuntimeError("No simulation model repository is configured.")

        self.label = label
        self.model_version = model_version
        self.name = (
            names.validate_array_element_name(array_element_name)
            if array_element_name is not None
            else None
        )
        self.site = self._resolve_site(site)
        self._bundles = self._load_bundles()
        self.design_model = self._design_model()
        self._config_file_directory = Path(model_directory) if model_directory is not None else None
        self._config_file_path = None
        self.model_files_exported = False
        self.overwrite_model_parameter_dict = overwrite_model_parameter_dict or {}
        self._apply_overrides(self.overwrite_model_parameter_dict)

    def _resolve_site(self, site):
        """Return the site name, from the argument or from the element's position."""
        if site is not None:
            return names.validate_site_name(site)
        if self.name is None:
            raise ValueError("A site is required for a site model.")
        site_table = self.model_reader.site_of(self.model_version, self.name)
        return site_table.removeprefix(SITE_ELEMENT_PREFIX)

    def _design_model(self):
        """Return the design of this element; a design (no parent) is its own design model."""
        if self.name is None:
            return None
        return self._bundles["instrument"].design or self.name

    def _load_bundles(self):
        """Return copies of the instrument, site and global bundles of this model."""
        version = self.model_version
        bundles = {
            "instrument": (
                self.model_reader.bundle(version, self.name) if self.name is not None else None
            ),
            "site": self.model_reader.bundle(version, f"{SITE_ELEMENT_PREFIX}{self.site}"),
            "global": self.model_reader.bundle(version, GLOBAL_ELEMENT),
        }
        return {role: copy.copy(bundle) for role, bundle in bundles.items()}

    def _bundle_for(self, path):
        """Return the bundle that resolves a path (instrument, site, then global)."""
        for role in ("instrument", "site", "global"):
            bundle = self._bundles[role]
            if bundle is not None and bundle.has(path):
                return bundle
        raise InvalidModelParameterError(
            f"Parameter {path} is not resolved for {self.name or 'site'} ({self.site}, "
            f"model version {self.model_version})."
        )

    def has(self, path):
        """Return whether a parameter path is resolved for this model."""
        try:
            self._bundle_for(path)
        except InvalidModelParameterError:
            return False
        return True

    def value(self, path):
        """Return the record value of a parameter path (a dict, as stored in the model)."""
        return self._bundle_for(path).value(path)

    def quantity(self, path, field=None):
        """
        Return a ``{value, unit}`` node of a parameter as an astropy Quantity.

        Parameters
        ----------
        path: str
            Parameter path.
        field: str, optional
            Dotted field below the record value (e.g. ``"x"`` or ``"ground.z"``). Without
            a field, the record value itself must be a ``{value, unit}`` node.
        """
        node = self.value(path)
        for key in field.split(".") if field else ():
            node = node[key]
        if not isinstance(node, dict) or "value" not in node:
            raise InvalidModelParameterError(f"{path} {field or ''} is not a quantity node")
        unit = node.get("unit")
        return u.Quantity(node["value"], unit) if unit else u.Quantity(node["value"])

    def table(self, path, field="table"):
        """Return the table referenced by a parameter as an astropy Table."""
        return self._bundle_for(path).table(path, field)

    def table_text(self, path, field="table"):
        """Return the ECSV text of the table referenced by a parameter."""
        return self._bundle_for(path).table_text(path, field)

    def parameter_version(self, path):
        """Return the parameter version of a path used in this model."""
        return self._bundle_for(path).parameter_version(path)

    def paths(self):
        """Return all parameter paths resolved for this model (sorted)."""
        return sorted(
            {path for bundle in self._bundles.values() if bundle for path in bundle.parameters}
        )

    def override(self, path, value):
        """
        Replace the value of a parameter, or of one field of a grouped record, in memory.

        A path is a record path (the whole record value is replaced) or a record path with a
        dotted field below it (only that field is replaced; the rest of the record is kept).
        The resulting record value is validated against the descriptor of the record. Table
        references (``"table"`` fields) may be paths to existing ECSV files; their file name
        is validated. The repository is not modified.
        """
        record, field = split_record_path(path)
        if field is None:
            record_value = value
        else:
            record_value = replace_record_field(self.value(record), field, value)
        model_schema.validate_value(record, _with_table_file_names(record_value))
        self._bundle_for(record).set_value(record, _with_absolute_tables(record_value))
        self.model_files_exported = False

    def _apply_overrides(self, overrides):
        """
        Apply ``{element: {path: value}}`` overrides.

        Every element must be an element of the production of this model version. Overrides
        of this model (its element, design, site or ``global``) are applied and fully
        validated. Overrides of other production elements are validated at record level
        (path and value); their record fields are validated when those elements are built.
        """
        elements = set(self.model_reader.production_table_names(self.model_version))
        targets = {
            self.name,
            self.design_model,
            f"{SITE_ELEMENT_PREFIX}{self.site}",
            GLOBAL_ELEMENT,
        }
        for element, values in overrides.items():
            if element not in elements:
                raise ValueError(
                    f"Overwrite element {element!r} is not an element of model version "
                    f"{self.model_version}."
                )
            for path, value in (values or {}).items():
                if element in targets:
                    self.override(path, value)
                else:
                    _validate_record_value(path, value)

    @property
    def bundles(self):
        """Return the instrument, site and global bundles (instrument is None for sites)."""
        return dict(self._bundles)

    def sim_telarray_parameters(self):
        """
        Return the sim_telarray parameters and tables of this model.

        ECSV table file names are qualified with the element that owns the record
        (``<name>-<version>-<owner>.ecsv``), so that tables of several elements can share one
        directory.

        Returns
        -------
        tuple[dict, dict]
            sim_telarray parameter entries by name, and ECSV text by table file name.
        """
        if self._bundles["instrument"] is None:
            parameters, tables = model_export.to_sim_telarray_site_parameters(
                self._bundles["site"], self._bundles["global"]
            )
        else:
            parameters, tables = model_export.to_sim_telarray_parameters(
                self._bundles["instrument"], self._bundles["site"], self._bundles["global"]
            )
        return parameters, qualify_exported_tables(parameters, tables)

    @property
    def config_file_directory(self):
        """Directory for configuration files. Configure if not yet set."""
        if self._config_file_directory is None:
            self._set_config_file_directory_and_name()
        return self._config_file_directory

    @property
    def config_file_path(self):
        """Path of the config file. Configure, if necessary."""
        if self._config_file_path is None:
            self._set_config_file_directory_and_name()
        return self._config_file_path

    def _set_config_file_directory_and_name(self):
        """Set and create the directory and the name of the config file."""
        if self._config_file_directory is None:
            self._config_file_directory = self.io_handler.get_model_configuration_directory(
                model_version=self.model_version
            )
        self._config_file_path = self.config_file_directory.joinpath(
            names.sim_telarray_config_file_name(site=self.site, telescope_model_name=self.name)
        )


def split_record_path(path):
    """
    Return the record path and the field of a parameter path.

    The record path is the longest parameter descriptor path that prefixes ``path``. The
    field is the dotted remainder below the record value (None if ``path`` is a record path).

    Raises
    ------
    InvalidModelParameterError
        If no descriptor path prefixes ``path``.
    """
    if not isinstance(path, str):
        raise InvalidModelParameterError(f"Model parameter path must be a string: {path!r}")
    descriptors = model_schema.all_descriptors()
    parts = path.split(".")
    for end in range(len(parts), 0, -1):
        record = ".".join(parts[:end])
        if record in descriptors:
            return record, ".".join(parts[end:]) or None
    raise InvalidModelParameterError(f"Unknown model parameter path: {path}")


def _validate_record_value(path, value):
    """Validate the value of a record path against its descriptor (fields are not checked)."""
    record, field = split_record_path(path)
    if field is None:
        model_schema.validate_value(record, _with_table_file_names(value))


def replace_record_field(record_value, field, value):
    """
    Return a copy of a record value with the dotted field replaced.

    Missing intermediate nodes are created as dictionaries; the value is validated by the
    caller against the record descriptor.

    Raises
    ------
    InvalidModelParameterError
        If an intermediate node of the field is not a dictionary.
    """
    updated = copy.deepcopy(record_value)
    keys = field.split(".")
    node = updated
    for key in keys[:-1]:
        child = node.get(key)
        if child is None:
            child = node[key] = {}
        if not isinstance(child, dict):
            raise InvalidModelParameterError(f"{field} is not a field of the record value.")
        node = child
    node[keys[-1]] = value
    return updated


def _map_tables(node, function):
    """Return a copy of a record value with ``function`` applied to every ``"table"`` field."""
    if isinstance(node, dict):
        return {
            key: function(item)
            if key == "table" and isinstance(item, str)
            else (_map_tables(item, function))
            for key, item in node.items()
        }
    if isinstance(node, list):
        return [_map_tables(item, function) for item in node]
    return node


def _with_table_file_names(value):
    """Return a record value whose table references are reduced to file names."""
    return _map_tables(value, lambda reference: Path(reference).name)


def _with_absolute_tables(value):
    """Return a record value whose local table files are absolute paths.

    Bundle-relative references (``assets/...``) are kept; other references must name an
    existing file.
    """

    def absolute(reference):
        if reference.startswith("assets/"):
            return reference
        file_path = Path(reference).expanduser().resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Table file for override not found: {reference}")
        return str(file_path)

    return _map_tables(value, absolute)


def read_model_table(table_config, model_reader=None, *, context=None):
    """
    Read the table of a model parameter from the simulation-model repository.

    Parameters
    ----------
    table_config: dict
        Keys ``parameter`` (parameter path), ``site``, ``model_version`` and optionally
        ``telescope`` (array element; without it the site table is read) and ``field``
        (dotted path of the table reference below the parameter value, default ``table``).

    Returns
    -------
    astropy.table.Table
        Table referenced by the parameter.
    """
    context = context or RunContext.from_environment()
    model_reader = resolve_model_reader(model_reader, context)
    if model_reader is None:
        raise RuntimeError("No simulation model reader is configured.")
    if not table_config.get("model_version"):
        raise ValueError(f"A model version is required to read {table_config['parameter']}.")
    model = ModelParameter(
        model_version=table_config["model_version"],
        site=table_config["site"],
        array_element_name=table_config.get("telescope"),
        model_reader=model_reader,
        context=context,
    )
    return model.table(table_config["parameter"], table_config.get("field", "table"))


def table_reader(model_reader=None, *, context=None):
    """Return a function reading the table of a model parameter configuration."""
    return functools.partial(read_model_table, model_reader=model_reader, context=context)
