#!/usr/bin/python3
"""Plot tabular data."""

import copy
import logging
from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.data_model import model_schema
from simtools.io import legacy_data_handler
from simtools.runtime.context import RunContext
from simtools.visualization import visualize

_logger = logging.getLogger(__name__)


def plot(config, output_file, data_path=None, table_reader=None, *, context=None, metadata=None):
    """
    Plot tabular data from data or from model parameter files.

    Parameters
    ----------
    config: dict
        Configuration dictionary for plotting.
    output_file: str
        Output file.
    data_path: Path or str, optional
        Path to the data files. All files are expected in the same directory.
    table_reader: callable, optional
        Function returning the table of a model parameter configuration (``parameter``,
        ``site``, ``model_version``, optionally ``telescope``); required for model parameters.
    metadata: dict, optional
        Metadata embedded in the figure file (PNG text chunk or PDF subject), e.g. the
        top-level metadata dictionary of a ``MetadataCollector``.
    """
    context = context or RunContext.from_environment()
    data = read_table_data(config, data_path, table_reader=table_reader)
    return _plot_data(data, config, output_file, context=context, metadata=metadata)


def _plot_data(data, config, output_file, *, context=None, metadata=None):
    """Render pre-read table data with the configured table-plot renderer."""
    visualize.save_figure(
        visualize.plot_1d(data, **config),
        output_file,
        close=True,
        context=context,
        metadata=metadata,
    )
    return output_file


def read_table_data(config, data_path=None, table_reader=None):
    """
    Read table data from file or parameter repository.

    Parameters
    ----------
    config: dict
        Configuration dictionary for plotting.
    data_path: Path or str, optional
        Path to the data files. All files are expected in the same directory.
    table_reader: callable, optional
        Function returning the table of a model parameter configuration.

    Returns
    -------
    Dict
        Dict with table data (numpy structured arrays).
    """
    data = {}
    for table_config in config["tables"]:
        if "file_name" in table_config:
            table = _read_table_file(table_config, data_path)
        elif "parameter" in table_config:
            if table_reader is None:
                raise ValueError("A table reader is required to read model parameter tables.")
            table = table_reader(table_config)
        else:
            raise ValueError("No table data defined in configuration.")
        data[_get_plotting_label(table_config, data)] = _process_table_data(table, table_config)
    return data


def _read_table_file(table_config, data_path):
    """Read one configured legacy or ECSV table file."""
    file_name = table_config["file_name"]
    if data_path is not None and not table_config.get("ignore_table_data_path", False):
        file_name = Path(data_path) / file_name
    _logger.info(f"Reading tabular data from {file_name}")
    if "legacy" in table_config.get("type", ""):
        return legacy_data_handler.read_legacy_data_as_table(file_name, table_config["type"])
    if Path(file_name).suffix.lower() != ".ecsv":
        raise ValueError(f"Model table files must use ECSV format: {file_name}")
    return Table.read(file_name, format="ascii.ecsv")


def _get_plotting_label(config, data):
    """Get a label for plotting based on the configuration, made unique within data."""
    label = config.get("label", f"{config.get('column_x')} vs {config.get('column_y')}")
    if label in data:
        index = 1
        while f"{label} ({index})" in data:
            index += 1
        label = f"{label} ({index})"
    return label


def _process_table_data(table, _config):
    """Normalise, select and convert table columns to a structured array."""
    if _config.get("normalize_y"):
        table[_config["column_y"]] = table[_config["column_y"]] / table[_config["column_y"]].max()
    if _config.get("select_values"):
        table = _select_values_from_table(
            table,
            _config["select_values"]["column_name"],
            _config["select_values"]["value"],
        )

    columns = [
        _config["column_x"],
        _config["column_y"],
        _config.get("column_x_err"),
        _config.get("column_y_err"),
    ]
    columns = [column for column in columns if column in table.colnames]
    return np.array(
        list(zip(*(np.array(table[column]) for column in columns))),
        dtype=[(column, np.array(table[column]).dtype) for column in columns],
    )


def _select_values_from_table(table, column_name, value):
    """Return a table with only the rows where column_name == value."""
    column = table[column_name]
    if getattr(column, "unit", None) is not None:
        if hasattr(value, "to_value"):
            value = value.to_value(column.unit)
        return table[np.isclose(column.value, value)]
    return table[np.isclose(column, value)]


def _validate_config_columns(config, valid_columns, logger):
    """Return True if the x and y columns of all tables of a config have valid data."""
    for table_config in config.get("tables", []):
        required_cols = [table_config.get("column_x"), table_config.get("column_y")]
        if not all(col in valid_columns for col in required_cols if col):
            missing_cols = [col for col in required_cols if col not in valid_columns]
            logger.info(
                f"Skipping plot config {config.get('type')}: "
                f"Missing valid data in columns: {missing_cols}"
            )
            return False
    return True


def _reference_table_config(config, parameter, base_config):
    """Return the table configuration that supplies the columns of a plot configuration.

    Nested tables name their parameter path and field in the first table entry.
    """
    entry = next(iter(config.get("tables", [])), {})
    return {
        "parameter": entry.get("parameter", parameter),
        **({"field": entry["field"]} if "field" in entry else {}),
        **base_config,
    }


def _valid_table_columns(table):
    """Return the names of the columns of a table that contain data."""
    return [
        col
        for col in table.colnames
        if not np.issubdtype(table[col].dtype, np.number) or not np.all(np.isnan(table[col]))
    ]


def generate_plot_configurations(
    parameter,
    site,
    telescope,
    output_path,
    plot_type,
    table_reader=None,
    model_version=None,
):
    """
    Generate plot configurations for a model parameter table.

    Parameters
    ----------
    parameter: str
        Model parameter path (e.g. ``telescope.camera.photodetector.detection_efficiency``).
    site: str
        Site name.
    telescope: str
        Array element name (None for site parameters).
    output_path: str or Path
        Output path for the plots.
    plot_type: str
        Plot type or "all" for all plots.
    table_reader: callable
        Function returning the table of a model parameter configuration.
    model_version: str
        Model version used to read the table data.

    Returns
    -------
    tuple or None
        List of plot configurations and list of output file names, or None if no
        plot configurations are defined or valid for the table.
    """
    logger = logging.getLogger(__name__)
    descriptor = model_schema.all_descriptors().get(parameter, {})
    configs = copy.deepcopy(descriptor.get("plot_configuration"))
    if not configs:
        return None

    base_config = {
        "site": site,
        "telescope": telescope,
        "model_version": model_version,
    }
    columns_by_table = {}

    def _columns(config):
        table_config = _reference_table_config(config, parameter, base_config)
        key = (table_config["parameter"], table_config.get("field"))
        if key not in columns_by_table:
            columns_by_table[key] = _valid_table_columns(table_reader(table_config))
        return columns_by_table[key]

    valid_configs = [
        config
        for config in configs
        if (plot_type == "all" or config.get("type") == plot_type)
        and _validate_config_columns(config, _columns(config), logger)
    ]
    if not valid_configs:
        if plot_type != "all":
            logger.warning("No valid plot config found.")
        return None

    output_files = []
    for _config in valid_configs:
        for _table in _config.get("tables", []):
            _table.setdefault("parameter", parameter)
            _table["site"] = site
            _table["telescope"] = telescope
            _table["model_version"] = model_version

        output_files.append(
            _generate_output_file_name(
                parameter=parameter,
                site=site,
                telescope=telescope,
                plot_type=_config.get("type"),
                output_path=output_path,
            )
        )

    return valid_configs, output_files


def _generate_output_file_name(
    parameter,
    site,
    telescope,
    plot_type,
    output_path=None,
    file_extension=".pdf",
):
    """Generate output file name based on the parameter path, site, element and plot type."""
    parts = [parameter.replace(".", "_"), site]
    if telescope:
        parts.append(telescope)
    if plot_type != parameter:
        parts.append(plot_type)
    filename = "_".join(parts) + file_extension

    return Path(output_path) / filename if output_path else Path(filename)
