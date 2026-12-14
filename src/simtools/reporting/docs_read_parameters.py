#!/usr/bin/python3

r"""Class to read and manage relevant model parameters for a given telescope model."""

import logging
import re
import textwrap
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from simtools.model.telescope_model import TelescopeModel
from simtools.model_repository.reader import resolve_model_reader
from simtools.reporting import model_listing as ml
from simtools.reporting.docs_parameter_delta import ParameterDeltaMixin
from simtools.reporting.docs_parameter_plots import ParameterPlotMixin, scope_kwargs, version_key
from simtools.reporting.model_figures import (
    write_flasher_pulse_shape_plots,
    write_telescope_structure_figure,
)
from simtools.runtime.context import RunContext
from simtools.utils import names
from simtools.version import base_version_for_patch_delta, sort_versions

logger = logging.getLogger()


def _split_unit(value):
    """Return the payload and unit of a value (``{"value": ..., "unit": ...}`` nodes unwrapped)."""
    if isinstance(value, dict) and "value" in value and set(value) <= {"value", "unit"}:
        return value["value"], value.get("unit") or " "
    return value, " "


def _is_list_of_dicts(value):
    """Return True if value is a non-empty list/tuple of dictionaries."""
    return bool(
        isinstance(value, (list, tuple)) and value and all(isinstance(v, dict) for v in value)
    )


class ReadParameters(ParameterDeltaMixin, ParameterPlotMixin):
    """Read and manage model parameter data for report generation."""

    def __init__(self, args, output_path, model_reader=None, context=None):
        """Initialise class."""
        self._logger = logging.getLogger(__name__)
        self.context = context or RunContext.from_environment()
        self.model_reader = resolve_model_reader(model_reader, self.context)
        self.array_element = args.get("telescope", None)
        self.site = args.get("site", None)
        self.model_version = args.get("model_version", None)
        self.output_path = output_path
        self.observatory = args.get("observatory")
        self.software = args.get("simulation_software", None)
        self._telescope_identifiers = {}

    @property
    def model_version(self):
        """Model version."""
        return self._model_version

    @model_version.setter
    def model_version(self, model_version):
        """Set the model version; a list is rejected."""
        if isinstance(model_version, list):
            raise ValueError(
                f"Only one model version can be passed to {self.__class__.__name__}, not a list."
            )
        self._model_version = model_version

    def _model_directory(self):
        """Return the directory of exported table files of the report."""
        return Path(self.output_path) / "model"

    def _format_file_parameter_value(
        self, parameter, file_name, parameter_version, telescope, site, model_version, owner
    ):
        """Return a Markdown link to a table file (converted to Markdown if versioned)."""
        if parameter_version is None:
            repository_url = self._get_parameter_repository_url(parameter, file_name, owner)
            return f"[{Path(file_name).name}]({repository_url})"
        output_file_name = self._convert_to_md(
            parameter,
            parameter_version,
            self._model_directory() / Path(file_name).name,
            **scope_kwargs(telescope, site),
            model_version=model_version,
            owner=owner,
        )
        return f"[{Path(file_name).name}]({output_file_name})"

    def _format_parameter_value(
        self,
        parameter,
        value,
        parameter_version=None,
        telescope=None,
        site=None,
        model_version=None,
        owner=None,
    ):
        """Format a parameter value for a report table cell."""
        file_name = ml.table_reference(value)
        if file_name is not None:
            return self._format_file_parameter_value(
                parameter, file_name, parameter_version, telescope, site, model_version, owner
            )

        raw, unit = _split_unit(value)
        if not isinstance(raw, (list, tuple)):
            return f"{raw} {unit}".strip()
        if _is_list_of_dicts(raw):
            heading = ml.table_heading(parameter)
            return f"[View {heading}](#{ml.anchor(heading)})"
        if len(raw) > 5 and np.allclose(raw, raw[0]):
            return f"all: {raw[0]} {unit}".strip()
        return ", ".join(f"{v} {unit}" for v in raw).strip()

    def _export_model_files(self, records, model_version):
        """Write the table files of the given records to the report model directory."""
        return ml.export_table_files(
            self.model_reader, model_version, records, self._model_directory()
        )

    def _group_model_versions_by_parameter_version(self, grouped_data):
        """Group model versions by parameter version and track the parameter values."""
        result = {}
        for parameter_name, items in grouped_data.items():
            groups = {}
            for item in items:
                group = groups.setdefault(
                    item["parameter_version"], {"versions": [], "entry": None}
                )
                group["versions"].append(item["model_version"])
                if group["entry"] is None or group["entry"]["value"] is None:
                    group["entry"] = item
            result[parameter_name] = [
                {
                    "value": group["entry"]["value"],
                    "parameter_version": param_version,
                    "file_flag": group["entry"]["file_flag"],
                    "dict_table": group["entry"].get("dict_table"),
                    "dict_unit": group["entry"].get("dict_unit"),
                    "model_version": ", ".join(sort_versions(group["versions"])),
                }
                for param_version, group in groups.items()
            ]
        return result

    def _build_version_parameter_item(self, version, parameter, record):
        """Build a grouped-data item for one parameter record of a model version."""
        raw, unit = _split_unit(record["value"])
        is_table = _is_list_of_dicts(raw)
        return {
            "value": self._format_parameter_value(
                parameter,
                record["value"],
                parameter_version=record["parameter_version"],
                model_version=version,
                owner=record["owner"],
            ),
            "parameter_version": record["parameter_version"],
            "model_version": version,
            "file_flag": ml.table_reference(record["value"]) is not None,
            "dict_table": raw if is_table else None,
            "dict_unit": unit if is_table else None,
        }

    def _compare_parameter_across_versions(self):
        """Compare the element's own parameters across all model versions (latest first).

        Returns
        -------
        dict
            ``{parameter: [item, ...]}`` with one item per parameter version, see
            :meth:`_group_model_versions_by_parameter_version`.
        """
        grouped_data = defaultdict(list)
        for version in reversed(ml.versions_with_element(self.model_reader, self.array_element)):
            records = {
                path: record
                for path, record in ml.owned_parameters(
                    self.model_reader, version, self.array_element
                ).items()
                if record["value"] is not None
            }
            self._export_model_files(records, version)
            for parameter, record in records.items():
                grouped_data[parameter].append(
                    self._build_version_parameter_item(version, parameter, record)
                )
        return self._group_model_versions_by_parameter_version(grouped_data)

    def _emphasize_specific(
        self, parameter, parameter_version, value, description, instrument, element
    ):
        """Return the row fields in bold and italics if the parameter is specific to the element."""
        if names.is_design_type(element) or instrument != element:
            return parameter, parameter_version, value, description
        return (
            f"***{parameter}***",
            f"***{parameter_version}***",
            value if self.is_markdown_link(value) else f"***{value}***",
            f"***{description}***",
        )

    def get_array_element_parameter_data(self, element, records):
        """
        Get model parameter rows and dictionary tables for an array element.

        Parameters
        ----------
        element : str
            Array element name.
        records : dict
            Resolved parameter records of the element (see ``model_listing.resolved_parameters``).

        Returns
        -------
        tuple: rows of [class, parameter, version, value, description, owner] and the
            dictionary tables (parameter, value, unit).
        """
        self._export_model_files(records, self.model_version)
        data = []
        dict_tables = []
        for parameter in sorted(records):
            record = records[parameter]
            if record["value"] is None:
                continue
            raw, unit = _split_unit(record["value"])
            if _is_list_of_dicts(raw):
                dict_tables.append((parameter, raw, unit))
            value = self._format_parameter_value(
                parameter,
                record["value"],
                parameter_version=record["parameter_version"],
                model_version=self.model_version,
                owner=record["owner"],
            )
            description = ml.parameter_description(parameter)
            data.append(
                [
                    ml.parameter_section(parameter),
                    *self._emphasize_specific(
                        parameter,
                        record["parameter_version"],
                        value,
                        description,
                        record["owner"],
                        element,
                    ),
                    record["owner"],
                ]
            )
        return data, dict_tables

    def get_simulation_configuration_data(self):
        """Get rows and dictionary tables of the simulation software configuration.

        Parameters of ``software.<simulation_software>`` are collected per production table
        (array element, site or global).
        """
        prefix = f"software.{self.software}."
        results = []
        dict_tables = []
        for scope in self.model_reader.production_table_names(self.model_version):
            records = {
                path: record
                for path, record in self.model_reader.bundle(
                    self.model_version, scope
                ).parameters.items()
                if path.startswith(prefix)
            }
            data, tables = self._get_simulation_configuration_rows(scope, records)
            results.extend(data)
            dict_tables.extend(tables)
        return results, dict_tables

    def _get_simulation_configuration_rows(self, scope, records):
        """Format the simulation software parameters of one scope."""
        if not records:
            return [], []
        self._export_model_files(records, self.model_version)
        site = None if scope == ml.GLOBAL_TABLE else names.get_site_from_array_element_name(scope)
        site = site[0] if isinstance(site, list) else site
        data = []
        dict_tables = []
        for parameter, record in sorted(records.items()):
            if record["value"] is None:
                continue
            raw, unit = _split_unit(record["value"])
            value = self._format_parameter_value(
                parameter,
                record["value"],
                parameter_version=record["parameter_version"],
                telescope=scope if scope != ml.GLOBAL_TABLE else None,
                site=site,
                model_version=self.model_version,
                owner=record["owner"],
            )
            if _is_list_of_dicts(raw):
                dict_tables.append((scope, parameter, raw, unit))
            description = ml.parameter_description(parameter)
            data.append(
                [
                    scope,
                    parameter,
                    record["parameter_version"],
                    value,
                    description,
                ]
            )
        return data, dict_tables

    def _write_to_file(self, data, file):
        """Write the parameter table (header, separator and rows)."""
        file.write(
            "| Parameter Name      |  Parameter Version     "
            "| Values      | Description                 |\n"
            "|---------------------|------------------------"
            "|-------------|-----------------------------|\n"
        )
        for _, parameter_name, parameter_version, value, description in data:
            wrapped_text = textwrap.fill(str(description), 60).replace("\n", " ")
            file.write(
                f"| {parameter_name:10} | {parameter_version:10} |"
                f" {value:20} | {wrapped_text:60} |\n"
            )
        file.write("\n\n")

    def produce_simulation_configuration_report(self):
        """Write simulation configuration report."""
        output_filename = Path(self.output_path / (f"configuration_{self.software}.md"))
        output_filename.parent.mkdir(parents=True, exist_ok=True)
        data, dict_tables = self.get_simulation_configuration_data()

        with output_filename.open("w", encoding="utf-8") as file:
            file.write(f"# configuration_{self.software}\n\n\n")
            if self.software == "sim_telarray":
                self._write_scoped_configuration_data(data, dict_tables, file)
            else:
                self._write_configuration_data(data, dict_tables, file)

    def _write_scoped_configuration_data(self, data, dict_tables, file):
        """Write sim_telarray configuration values grouped by production table."""
        data.sort(key=lambda x: (x[0], x[1]))
        tables_by_scope = {}
        for scope, parameter, value_data, unit in dict_tables:
            tables_by_scope.setdefault(scope, []).append((parameter, value_data, unit))
        for scope, group in groupby(data, key=lambda x: x[0]):
            heading = (
                "## global\n\n\n"
                if scope == ml.GLOBAL_TABLE
                else (f"## [{scope}]({scope}.md)\n\n\n")
            )
            file.write(heading)
            self._write_to_file(group, file)
            for parameter, value_data, unit in tables_by_scope.get(scope, []):
                self._write_dict_table(parameter, file, value_data, unit)

    def _write_configuration_data(self, data, dict_tables, file):
        """Write unscoped simulation configuration values and dictionary tables."""
        self._write_to_file(data, file)
        for _, parameter, value_data, unit in dict_tables:
            self._write_dict_table(parameter, file, value_data, unit)

    def _report_base_version(self, update_info):
        """Use declared patch history, falling back for versions without update metadata."""
        update_type = update_info.get("model_update")
        history = update_info.get("model_version_history") or []
        if update_type == "patch_update" and history:
            return history[-1]
        if update_type == "full_update":
            return None
        return base_version_for_patch_delta(self.model_version)

    def produce_array_element_report(self):
        """Produce a markdown report of all model parameters per array element."""
        if self.observatory:
            self.produce_observatory_report()
            return

        update_info = ml.model_update_info(self.model_reader, self.model_version)
        update_type = update_info.get("model_update")
        base_version = self._report_base_version(update_info)
        if base_version and self._produce_array_element_delta_report(base_version):
            return

        telescope_model = TelescopeModel(
            site=self.site,
            telescope_name=self.array_element,
            model_version=self.model_version,
            label="reports",
            model_reader=self.model_reader,
            model_directory=self._model_directory(),
            context=self.context,
        )

        output_filename = Path(self.output_path / (telescope_model.name + ".md"))
        output_filename.parent.mkdir(parents=True, exist_ok=True)
        records = ml.resolved_parameters(
            self.model_reader, self.model_version, telescope_model.name
        )
        data, dict_tables = self.get_array_element_parameter_data(telescope_model.name, records)
        is_design_model = telescope_model.name == telescope_model.design_model
        is_specific_selection = not is_design_model and update_type != "full_update"
        if is_specific_selection:
            data, dict_tables = self._select_specific_parameters(data, dict_tables)
        positions = [
            row
            for row in data
            if row[1].strip("*")
            in {
                "telescope.position",
                "light_source.position",
            }
        ]
        data = [row for row in data if row not in positions]
        data.sort(key=lambda x: (x[0], x[1]), reverse=True)

        with output_filename.open("w", encoding="utf-8") as file:
            file.write(f"# {telescope_model.name}\n")
            if not is_design_model:
                file.write(
                    "\nThis array element is based on the design model "
                    f"[{telescope_model.design_model}]({telescope_model.design_model}.md).\n\n"
                )
            if update_type != "patch_update":
                write_telescope_structure_figure(
                    file, telescope_model, self._logger, context=self.context
                )
            if is_specific_selection:
                file.write(
                    f"Parameters specific to {telescope_model.name}"
                    " (shown in ***bold and italics***).\n"
                    "All other parameters are inherited from the design model "
                    f"[{telescope_model.design_model}]({telescope_model.design_model}.md).\n\n"
                )
            if positions:
                file.write("## Positions\n\n")
                self._write_production_table(
                    sorted(positions, key=lambda row: row[1]),
                    file,
                    keep_emphasis=is_specific_selection,
                )
            for class_name, group in groupby(data, key=lambda x: x[0]):
                file.write(f"## {class_name}\n\n")
                self._write_production_table(
                    sorted(group, key=lambda x: x[1]),
                    file,
                    keep_emphasis=is_specific_selection,
                )
            for parameter, value_data, unit in dict_tables:
                self._write_dict_table(parameter, file, value_data, unit)

    def _write_production_table(self, data, file, keep_emphasis=False):
        """Write production values with links to parameter reference pages.

        With ``keep_emphasis``, rows emphasised as specific to the array element
        stay in bold italics.
        """
        file.write(
            "| Parameter Name | Parameter Version | Values |\n"
            "|----------------|------------------|--------|\n"
        )
        for row in data:
            _, parameter, parameter_version, value, _ = row[:5]
            instrument = row[5] if len(row) > 5 else None
            parameter_name = self._parameter_reference_link(parameter, instrument)
            clean_version = parameter_version.strip("*") if parameter_version else ""
            clean_value = value.replace("***", "") if isinstance(value, str) else value
            if keep_emphasis and parameter.startswith("***"):
                parameter_name, clean_version, clean_value = (
                    f"***{cell}***" if cell else cell
                    for cell in (parameter_name, clean_version, clean_value)
                )
            file.write(f"| {parameter_name} | {clean_version} | {clean_value} |\n")
        file.write("\n\n")

    def _parameter_reference_link(self, parameter, instrument=None):
        """Link to the parameter reference page of the instrument (path known, not checked)."""
        parameter = parameter.strip("*")
        instrument = instrument or self.array_element or (f"OBS-{self.site}" if self.site else None)
        if not instrument:
            return parameter
        anchor = re.sub(r"[^a-z0-9-]", "", parameter.lower().replace(".", "-").replace("_", "-"))
        return f'<a href="../../parameters/{instrument}.html#{anchor}">{parameter}</a>'

    @staticmethod
    def _select_specific_parameters(data, dict_tables):
        """Select the parameters specific to an array element (emphasised in bold italics)."""
        specific_data = [row for row in data if row[1].startswith("***")]
        specific_names = {row[1].strip("*") for row in specific_data}
        return specific_data, [e for e in dict_tables if e[0] in specific_names]

    def produce_model_parameter_reports(self):
        """
        Produce a markdown report of all model parameters for a given array element.

        Outputs one markdown report per array element with one section per model parameter,
        comparing parameter values across model versions.
        """
        logger.info(
            f"Comparing parameters across model versions for Telescope: {self.array_element}"
            f" and Site: {self.site}."
        )
        comparison_data = self._compare_parameter_across_versions()
        parameters = sorted(p for p, values in comparison_data.items() if values)
        if not parameters:
            return

        Path(self.output_path).mkdir(parents=True, exist_ok=True)
        output_filename = Path(self.output_path) / f"{self.array_element}.md"
        with output_filename.open("w", encoding="utf-8") as file:
            file.write(
                f"# {self.array_element}\n\n"
                "Model parameters and their values for all model versions.\n\n"
            )
            design_model = self._design_model_for_element()
            if design_model:
                file.write(f"Design model: {design_model}.\n\n")
            for parameter in parameters:
                self._write_parameter_section(file, parameter, comparison_data)

    def _design_model_for_element(self):
        """Return the newest declared design model for this element across versions."""
        for version in sort_versions(
            ml.versions_with_element(self.model_reader, self.array_element), reverse=True
        ):
            design_model = ml.design_model(self.model_reader, version, self.array_element)
            if design_model != self.array_element:
                return design_model
        return None

    def _write_parameter_section(self, file, parameter, comparison_data):
        """Write the section of a single parameter comparing values across model versions."""
        file.write(f"## {parameter}\n\n**Description**: {ml.parameter_description(parameter)}\n\n")
        file.write(
            "| Parameter Version      | Model Version(s)      "
            "| Value                |\n"
            "|------------------------|--------------------"
            "|----------------------|\n"
        )
        for item in comparison_data.get(parameter):
            file.write(
                f"| {item['parameter_version']} | {item['model_version']} | {item['value']} |\n"
            )
        file.write("\n")

        dict_items = [i for i in comparison_data.get(parameter) if i.get("dict_table") is not None]
        if dict_items:
            latest = max(dict_items, key=lambda x: version_key(x["parameter_version"]))
            self._write_dict_table(
                parameter,
                file,
                latest["dict_table"],
                latest.get("dict_unit") or " ",
                heading_level=3,
            )

        if comparison_data.get(parameter)[0]["file_flag"]:
            self._write_file_flag_section(file, parameter, comparison_data)
        elif parameter == ml.FLASHER_PULSE_SHAPE:
            write_flasher_pulse_shape_plots(
                file,
                comparison_data[parameter],
                self.model_reader,
                self.site,
                self.array_element,
                self.context,
            )
        file.write("\n\n")

    def _write_dict_table(self, parameter, file, value_data, unit, heading_level=2):
        """Write a markdown table for parameters that are lists of dictionaries."""
        if not value_data:
            return

        file.write(f"\n{'#' * heading_level} {ml.table_heading(parameter)}\n\n")
        headers = value_data[0].keys()
        file.write("| " + " | ".join(headers) + " |\n")
        file.write("|" + " --- |" * len(headers) + "\n")
        for entry in value_data:
            cells = []
            for h in headers:
                cell_value = entry.get(h, "")
                u = unit if h == "value" and cell_value is not None else ""
                cells.append(f"{cell_value} {u}".strip())
            file.write("| " + " | ".join(cells) + " |\n")

    def _write_array_triggers_section(self, file, trigger_configs):
        """Write the array triggers section of the report."""
        file.write(
            "\n## Array Trigger Configurations\n\n"
            "| Trigger Name | Multiplicity | Width | Hard Stereo | Min Separation |\n"
            "|--------------|--------------|--------|-------------|----------------|\n"
        )
        for config in trigger_configs:
            mult = f"{config['multiplicity']['value']} {config['multiplicity'].get('unit') or ''}"
            width = f"{config['width']['value']} {config['width'].get('unit') or ''}"
            stereo = "Yes" if config["hard_stereo"]["value"] else "No"
            separation = config.get("min_separation")
            min_sep = (
                "-"
                if separation is None
                else f"{separation['value']} {separation.get('unit') or '-'}"
            )
            file.write(
                f"| {config['name']} | {mult.strip()} | {width.strip()} | {stereo} "
                f"| {min_sep.strip()} |\n"
            )
        file.write("\n")

    def _write_parameters_table(self, file, records):
        """Write the main parameters table of the observatory report."""
        file.write(
            "| Parameter | Value | Parameter Version |\n"
            "|-----------|--------|-------------------|\n"
        )
        dict_tables = []
        for parameter, record in sorted(records.items()):
            if record["value"] is None:
                continue
            raw, unit = _split_unit(record["value"])
            if _is_list_of_dicts(raw) and parameter not in (ml.ARRAY_LAYOUT, ml.ARRAY_TRIGGERS):
                dict_tables.append((parameter, raw, unit))
            if parameter in (ml.ARRAY_LAYOUT, ml.ARRAY_TRIGGERS):
                heading = ml.table_heading(parameter)
                formatted_value = f"[View {heading}](#{ml.anchor(heading)})"
            else:
                formatted_value = self._format_parameter_value(
                    parameter,
                    record["value"],
                    parameter_version=record["parameter_version"],
                    model_version=self.model_version,
                    owner=record["owner"],
                )
            file.write(f"| {parameter} | {formatted_value} | {record['parameter_version']} |\n")

        file.write("\n")
        for parameter, value, unit in dict_tables:
            self._write_dict_table(parameter, file, value, unit)

    def produce_observatory_report(self):
        """Produce a markdown report of all observatory parameters for a given site."""
        update_info = ml.model_update_info(self.model_reader, self.model_version)
        base_version = self._report_base_version(update_info)
        if base_version and self._produce_observatory_delta_report(base_version):
            return

        output_filename = Path(self.output_path / f"OBS-{self.site}.md")
        output_filename.parent.mkdir(parents=True, exist_ok=True)
        element = f"OBS-{self.site}"
        if element not in self.model_reader.production_table_names(self.model_version):
            logger.warning(f"No observatory parameters found for site {self.site}")
            return
        records = ml.resolved_parameters(self.model_reader, self.model_version, element)
        if not records:
            logger.warning(f"No observatory parameters found for site {self.site}")
            return

        self._export_model_files(records, self.model_version)
        with output_filename.open("w", encoding="utf-8") as file:
            file.write(f"# Observatory Parameters - {self.site} Site\n\n")
            self._write_parameters_table(file, records)
            if ml.ARRAY_LAYOUT in records:
                self._write_array_layouts_section(
                    file, ml.node_value(records[ml.ARRAY_LAYOUT]["value"])
                )
            if ml.ARRAY_TRIGGERS in records:
                self._write_array_triggers_section(
                    file, ml.node_value(records[ml.ARRAY_TRIGGERS]["value"])
                )

    def get_calibration_data(self, records, array_element):
        """Get calibration rows and dictionary tables for a given calibration device."""
        self._export_model_files(records, self.model_version)
        class_grouped_data = {}
        dict_tables = []

        for parameter, record in records.items():
            row, dict_table = self._build_calibration_row(parameter, record, array_element)
            if row is None:
                continue
            if dict_table is not None:
                dict_tables.append(dict_table)
            class_grouped_data.setdefault(row[0], []).append(row)

        data = []
        for class_name in sorted(class_grouped_data, reverse=True):
            data.extend(sorted(class_grouped_data[class_name], key=lambda x: x[1]))
        return data, dict_tables

    def _build_calibration_row(self, parameter, record, array_element):
        """Build one calibration table row and optional dict-table payload."""
        if record["value"] is None:
            return None, None

        raw, unit = _split_unit(record["value"])
        dict_table = (parameter, raw, unit) if _is_list_of_dicts(raw) else None
        value = self._format_parameter_value(
            parameter,
            record["value"],
            parameter_version=record["parameter_version"],
            owner=record["owner"],
        )
        description = ml.parameter_description(parameter)
        return [
            ml.parameter_section(parameter),
            *self._emphasize_specific(
                parameter,
                record["parameter_version"],
                value,
                description,
                record["owner"],
                array_element,
            ),
            record["owner"],
        ], dict_table

    def is_markdown_link(self, value):
        """
        Return True if the string is a Markdown-style link: [text](target).

        Parameters
        ----------
        value : str
            The string to check.

        Returns
        -------
        bool
            True if the string is a Markdown link, False otherwise.
        """
        return bool(re.fullmatch(r"\[[^\]]*\]\([^)]+\)", value.strip()))

    def produce_calibration_reports(self):
        """Write calibration reports."""
        for calibration_device in self._collect_calibration_array_elements():
            device_sites = names.get_site_from_array_element_name(calibration_device)
            self.site = device_sites[0] if isinstance(device_sites, list) else device_sites
            records = ml.resolved_parameters(
                self.model_reader, self.model_version, calibration_device, site=self.site
            )
            output_filename = Path(self.output_path / (f"{calibration_device}.md"))
            output_filename.parent.mkdir(parents=True, exist_ok=True)
            data, dict_tables = self.get_calibration_data(records, calibration_device)
            design_model = ml.design_model(
                self.model_reader, self.model_version, calibration_device
            )
            self._write_single_calibration_report(
                output_filename, calibration_device, data, design_model, dict_tables=dict_tables
            )

    def _collect_calibration_array_elements(self):
        """Return the calibration devices of the model version, including design models."""
        elements = ml.element_names(self.model_reader, self.model_version, "calibration_devices")
        for element in list(elements):
            design = ml.design_model(self.model_reader, self.model_version, element)
            if design and design not in elements:
                elements.append(design)
        return elements

    def _write_single_calibration_report(
        self, output_filename, calibration_device, data, design_model, dict_tables=None
    ):
        """Write a single calibration device markdown report file."""
        with output_filename.open("w", encoding="utf-8") as file:
            file.write(f"# {calibration_device}\n\n\n")
            if not names.is_design_type(calibration_device):
                file.write(
                    f"The design model can be found here: [{design_model}]({design_model}.md).\n\n"
                )

            for class_name, group in groupby(data, key=lambda x: x[0]):
                file.write(f"## {class_name}\n\n")
                self._write_production_table(sorted(group, key=lambda row: row[1]), file)

            for parameter, value_data, unit in dict_tables or []:
                self._write_dict_table(parameter, file, value_data, unit)

    def generate_model_parameter_reports_for_devices(self, array_elements):
        """Create model-parameter comparison reports for calibration devices."""
        for calibration_device in array_elements:
            device_sites = names.get_site_from_array_element_name(calibration_device)
            # Parameters are site independent, so read the first site's value.
            self.site = device_sites[0] if isinstance(device_sites, list) else device_sites
            self.array_element = calibration_device
            self.produce_model_parameter_reports()
