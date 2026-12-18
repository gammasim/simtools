#!/usr/bin/python3

r"""Delta reports: parameters changed between two model versions."""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from simtools.reporting import model_listing as ml


class ParameterDelta(NamedTuple):
    """A changed parameter for delta report rendering."""

    parameter: str
    base_param_version: str
    new_param_version: str
    base_value: str
    new_value: str


# Mixin kept as a class: its helpers are patched by name in the unit tests.
class ParameterDeltaMixin:  # pylint: disable=too-few-public-methods
    """Delta-report methods of ReadParameters (relies on its attributes and helpers)."""

    def _values_equal(self, value1, value2):
        """Compare nested values with tolerance for numerics."""
        if value1 is None or value2 is None:
            return value1 is None and value2 is None
        if isinstance(value1, (int, float)) and isinstance(value2, (int, float)):
            return bool(np.isclose(value1, value2, rtol=1e-12, atol=1e-12, equal_nan=True))
        if isinstance(value1, (list, tuple)) and isinstance(value2, (list, tuple)):
            return len(value1) == len(value2) and all(
                self._values_equal(v1, v2) for v1, v2 in zip(value1, value2)
            )
        if isinstance(value1, dict) and isinstance(value2, dict):
            return value1.keys() == value2.keys() and all(
                self._values_equal(value1[k], value2[k]) for k in value1
            )
        return value1 == value2

    def _parameter_changed(self, base, current):
        """Return True if a parameter's version or value differs between two records."""
        if base is None or current is None:
            return True
        if base.get("parameter_version") != current.get("parameter_version"):
            return True
        return not self._values_equal(base.get("value"), current.get("value"))

    def _format_value_for_delta(self, parameter, record):
        """Format a parameter value for delta reports without generating plots/files."""
        if not record:
            return "-"
        value = record["value"]
        if ml.table_reference(value) is None and isinstance(value, dict):
            value = ml.node_value(value)
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
            return f"{len(value)} rows"
        # For delta reports, never convert referenced files to local markdown.
        return self._format_parameter_value(
            parameter,
            record["value"],
            parameter_version=None,
            owner=record.get("owner"),
        )

    def _write_delta_report_table(self, file, changes):
        """Write markdown table for delta report."""
        file.write(
            "| Parameter | Base parameter version | New parameter version | "
            "Base value | New value |\n"
            "|---|---:|---:|---|---|\n"
        )
        for row in changes:
            file.write(
                f"| {row.parameter} | "
                f"{row.base_param_version} | "
                f"{row.new_param_version} | {row.base_value} | "
                f"{row.new_value} |\n"
            )

    def _build_delta_changes(self, base_parameter_data, current_parameter_data, parameters=None):
        """Build list of changed parameters for delta reports."""
        parameter_names = set(base_parameter_data) | set(current_parameter_data)
        if parameters is not None:
            parameter_names &= set(parameters)

        changes = []
        for parameter in sorted(parameter_names):
            base = base_parameter_data.get(parameter)
            current = current_parameter_data.get(parameter)
            if self._parameter_changed(base, current):
                changes.append(
                    ParameterDelta(
                        self._parameter_reference_link(
                            parameter,
                            (current or {}).get("owner") or (base or {}).get("owner"),
                        ),
                        (base or {}).get("parameter_version", "-"),
                        (current or {}).get("parameter_version", "-"),
                        self._format_value_for_delta(parameter, base),
                        self._format_value_for_delta(parameter, current),
                    )
                )
        return changes

    def _produce_delta_report(self, base_model_version, element, title, parameters=None):
        """Write a delta report of one array element or observatory against a base version."""
        if element not in self.model_reader.production_table_names(base_model_version):
            return False
        base = ml.resolved_parameters(
            self.model_reader, base_model_version, element, site=self.site
        )
        if not base:
            return False
        current = ml.resolved_parameters(
            self.model_reader, self.model_version, element, site=self.site
        )
        if not current:
            return False

        changes = self._build_delta_changes(base, current, parameters=parameters)
        output_filename = Path(self.output_path / f"{element}.md")
        output_filename.parent.mkdir(parents=True, exist_ok=True)
        with output_filename.open("w", encoding="utf-8") as file:
            file.write(
                f"# {title}\n\n"
                f"This report lists changes in model version **{self.model_version}** "
                f"relative to **{base_model_version}**.\n\n"
                f"Full base report: [{base_model_version}](../{base_model_version}/{element}.md)"
                "\n\n"
            )
            if ml.collection_of(element) in ("telescopes", "calibration_devices"):
                design_model = ml.design_model(self.model_reader, self.model_version, element)
                if design_model != element:
                    file.write(
                        "This array element is based on the design model "
                        f"[{design_model}]({design_model}.md).\n\n"
                    )
            if not changes:
                file.write("No parameter changes detected.\n")
            else:
                self._write_delta_report_table(file, changes)
                if ml.collection_of(element) == "sites":
                    self._write_changed_column_tables(file, base, current)
        return True

    def _write_changed_column_tables(self, file, base, current):
        """Write current list-of-dictionary tables whose values changed (observatory reports)."""
        for parameter, record in sorted(current.items()):
            if not self._parameter_changed(base.get(parameter), record):
                continue
            value = ml.node_value(record["value"])
            if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
                self._write_dict_table(parameter, file, value, " ")

    def _produce_array_element_delta_report(self, base_model_version):
        """Produce a compact delta report for patch model versions."""
        return self._produce_delta_report(
            base_model_version,
            self.array_element,
            self.array_element,
        )

    def _produce_observatory_delta_report(self, base_model_version):
        """Produce a compact delta report for observatory parameters."""
        return self._produce_delta_report(
            base_model_version,
            f"OBS-{self.site}",
            f"Observatory Parameters - {self.site} Site (delta report)",
        )
