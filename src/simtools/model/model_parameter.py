#!/usr/bin/python3
"""Base class for the simulation model of one element (telescope, light source or site)."""

import copy
import functools
import logging
from pathlib import Path

import astropy.units as u
from astropy.table import Table

from simtools.data_model import model_schema
from simtools.data_model.model_schema import validate_table_columns
from simtools.model import model_export
from simtools.model_repository.asset_names import qualify_exported_tables
from simtools.model_repository.bundle import TABLE_KEY
from simtools.model_repository.reader import resolve_model_reader
from simtools.model_repository.repository import ModelRepositoryError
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

        self.configuration_writers = {}

    def _resolve_site(self, site):
        """
        Return the site name, from the argument or from the element's position.

        A given site must agree with the site of the element. Light sources whose site
        cannot be derived from the model keep the given site.
        """
        if self.name is None:
            if site is None:
                raise ValueError("A site is required for a site model.")
            return names.validate_site_name(site)
        if site is not None:
            site = names.validate_site_name(site)
        try:
            table_site = self.model_reader.site_of(self.model_version, self.name)
        except ModelRepositoryError:
            if site is None:
                raise
            return site
        table_site = table_site.removeprefix(SITE_ELEMENT_PREFIX)
        if site is None:
            return table_site
        if site != table_site:
            raise ValueError(
                f"{self.name} is a telescope at site {table_site}, not at site {site} "
                f"(model version {self.model_version})."
            )
        return site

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
        return {
            role: copy.deepcopy(bundle) if bundle is not None else None
            for role, bundle in bundles.items()
        }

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
        record, _ = split_record_path(path)
        self._write_override(self._bundle_for(record), path, value)

    def _write_override(self, bundle, path, value, owner=None):
        """Validate and store an override of ``path`` in ``bundle`` (``owner``: new owner)."""
        record, field = split_record_path(path)
        if _selects_version(value):
            self._select_record_version(bundle, record, field, value, owner)
            return
        record_value = _record_value_with(record, bundle.value(record), field, value)
        bundle.set_value(
            record,
            _validated_tables(record, _with_absolute_tables(record_value)),
            owner=owner,
        )
        self.model_files_exported = False

    def _select_record_version(self, bundle, record, field, value, owner=None):
        """
        Select a stored record version of the owner of ``record`` (``{"version": ...}``).

        The record version is read from the model repository exactly as a production table
        selects it (tables resolved to their stored files) and validated against the
        descriptor. Further keys of ``value`` replace the fields of that record value.
        """
        if field is not None:
            raise ValueError(
                f"A version selection applies to a record path, not to a field: {record}.{field}"
            )
        version = value["version"]
        if not isinstance(version, str) or not version:
            raise ValueError(f"Version of {record} must be a non-empty string: {version!r}")
        current = bundle.record(record)
        try:
            selected, assets = self.model_reader.resolve_record_version(
                current["owner"], record, version
            )
        except ModelRepositoryError as exc:
            raise ValueError(
                f"Cannot select version {version} of {record} for {current['owner']} "
                f"(model version {self.model_version}): {exc}"
            ) from exc
        for key, item in value.items():
            if key != "version":
                selected["value"] = replace_record_field(selected["value"], key, item)
        model_schema.validate_value(record, _with_table_file_names(selected["value"]))
        _validate_selected_tables(record, selected["value"], assets)
        selected["owner"] = owner or current["owner"]
        bundle.select_record(record, selected, assets)
        self.model_files_exported = False

    def _apply_overrides(self, overrides):
        """
        Apply ``{element: {path: value}}`` overrides.

        Every element must be an element of the production of this model version. An override
        changes the record of the named element only:

        - this telescope (instrument): the record of this telescope, which then is owned by it;
        - its design: the record only if this telescope does not own it (individual records
          win, independent of the order of the overrides);
        - ``OBS-<site>``: a path of the site bundle; ``global``: a path of the global bundle.

        A path the named element cannot hold raises a ValueError. Other production elements
        are validated (path, value and fields where the element holds the record).
        """
        elements = set(self.model_reader.production_table_names(self.model_version))
        for element, values in overrides.items():
            if element not in elements:
                raise ValueError(
                    f"Overwrite element {element!r} is not an element of model version "
                    f"{self.model_version}."
                )
            for path, value in (values or {}).items():
                self._apply_override(element, path, value)

    def _apply_override(self, element, path, value):
        """Apply one override of a named production element (see _apply_overrides)."""
        if element == self.name:
            self._write_override(
                self._held_bundle("instrument", element, path), path, value, owner=self.name
            )
        elif self.design_model is not None and element == self.design_model:
            self._apply_design_override(element, path, value)
        elif element == f"{SITE_ELEMENT_PREFIX}{self.site}":
            self._write_override(self._held_bundle("site", element, path), path, value)
        elif element == GLOBAL_ELEMENT:
            self._write_override(self._held_bundle("global", element, path), path, value)
        else:
            _validate_other_element_override(
                self.model_reader, self.model_version, element, path, value
            )

    def _apply_design_override(self, element, path, value):
        """Apply a design override unless this telescope owns the record itself."""
        bundle = self._held_bundle("instrument", element, path)
        record, field = split_record_path(path)
        if bundle.record(record)["owner"] == self.name:
            self._logger.debug("Design override %s ignored: %s owns %s", element, self.name, path)
            if not _selects_version(value):
                _record_value_with(record, bundle.value(record), field, value)
            return
        self._write_override(bundle, path, value)

    def _held_bundle(self, role, element, path):
        """Return the bundle of a role if it holds the record of a path (else ValueError)."""
        record, _ = split_record_path(path)
        bundle = self._bundles[role]
        if bundle is None or not bundle.has(record):
            raise ValueError(
                f"Overwrite element {element!r} cannot hold parameter {record!r} "
                f"(model version {self.model_version}, {self.name or self.site})."
            )
        return bundle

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


def _record_value_with(record, current, field, value):
    """
    Return the value of a record after an override, validated against its descriptor.

    Without a field, ``value`` is the whole record value; with a field, only that field of
    ``current`` is replaced.
    """
    record_value = value if field is None else replace_record_field(current, field, value)
    model_schema.validate_value(record, _with_table_file_names(record_value))
    return record_value


def _table_references(node, prefix=""):
    """Yield ``(dotted field, reference)`` for every table reference of a record value."""
    if isinstance(node, dict):
        for key, item in node.items():
            dotted = f"{prefix}.{key}" if prefix else key
            if key == TABLE_KEY and isinstance(item, str):
                yield dotted, item
            else:
                yield from _table_references(item, dotted)
    elif isinstance(node, list):
        for item in node:
            yield from _table_references(item, prefix)


def _validated_tables(record, value):
    """Validate the columns of local table files of a record value; return the value."""
    descriptor = model_schema.get_descriptor(record)
    for field, reference in _table_references(value):
        if Path(reference).is_absolute():
            validate_table_columns(record, reference, descriptor, field)
    return value


def _selects_version(value):
    """Return whether an override value selects a stored record version."""
    return isinstance(value, dict) and "version" in value


def _validate_selected_tables(record, value, assets):
    """Validate the columns of the stored tables of a selected record version."""
    for field, reference in _table_references(value):
        text = assets[reference].decode("utf-8")
        model_schema.validate_table(
            record, Table.read(text.splitlines(), format="ascii.ecsv"), field
        )


def _validate_other_element_override(model_reader, model_version, element, path, value):
    """
    Validate an override of a production element that is not overridden for this model.

    The record value is validated against its descriptor. Fields are validated when the
    element holds the record.
    """
    record, field = split_record_path(path)
    if _selects_version(value):
        return  # selected where the element holds the record
    if field is None:
        model_schema.validate_value(record, _with_table_file_names(value))
        return
    bundle = model_reader.bundle(model_version, element)
    if bundle.has(record):
        _record_value_with(record, bundle.value(record), field, value)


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
