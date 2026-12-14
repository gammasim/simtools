"""Fixtures of the report tests: an in-memory model repository with several model versions."""

from pathlib import Path

import numpy as np
import pytest

from simtools.model_repository.bundle import Bundle
from simtools.reporting.docs_auto_report_generator import ReportGenerator
from simtools.reporting.docs_read_parameters import ReadParameters
from simtools.utils import names


def quantity(value, unit):
    """Return a model quantity value."""
    return {"value": value, "unit": unit}


def record(owner, value, parameter_version="1.0.0"):
    """Return a model record."""
    return {
        "value": value,
        "parameter_version": parameter_version,
        "owner": owner,
        "schema_version": "1.0.0",
    }


class ReportRepository:
    """In-memory model repository with per-version tables; unknown requests go to the base."""

    def __init__(self, base):
        self._base = base
        self._tables = {}
        self._assets = {}
        self._releases = {}
        self._versions = list(base.model_versions())

    def __getattr__(self, name):
        return getattr(self._base, name)

    def set_record(
        self,
        version,
        name,
        path,
        value,
        parameter_version="1.0.0",
        owner=None,
        assets=None,
        design=None,
    ):
        """Add a record of a production table; the table starts as copy of the base table."""
        if version not in self._versions:
            self._versions.append(version)
        key = (version, name)
        if key not in self._tables:
            base_table = self._base.production_table(self._base.model_versions()[0], name)
            self._tables[key] = {
                "design": base_table["design"],
                "parameters": dict(base_table["parameters"]),
            }
        if design is not None:
            self._tables[key]["design"] = design
        self._tables[key]["parameters"][path] = record(owner or name, value, parameter_version)
        self._assets.setdefault(key, {}).update(assets or {})

    def set_release(self, version, info):
        """Set the release record of a model version."""
        self._releases[version] = info

    def site_of(self, model_version, element):
        return f"OBS-{names.get_site_from_array_element_name(element)}"

    def model_versions(self):
        return sorted(self._versions, key=lambda v: tuple(map(int, v.split("."))))

    def release_info(self, model_version):
        return self._releases.get(model_version)

    def production_table_names(self, model_version):
        names = set(self._base.production_table_names(self._base.model_versions()[0]))
        names -= {"MSTx-FlashCam", "SSTS-design"}
        names |= {name for version, name in self._tables if version == model_version}
        return sorted(names) if model_version in self._versions else []

    def production_table(self, model_version, name):
        bundle = self.bundle(model_version, name)
        return {"design": bundle.design, "parameters": dict(bundle.parameters)}

    def bundle(self, model_version, name):
        key = (model_version, name)
        if key not in self._tables:
            return self._base.bundle(self._base.model_versions()[0], name)
        table = self._tables[key]
        assets = self._assets.get(key, {})
        base_bundle = self._base.bundle(self._base.model_versions()[0], name)

        def read_asset(relative):
            if relative in assets:
                return assets[relative].encode("utf-8")
            return base_bundle.table_bytes(relative)

        return Bundle(
            model_version=model_version,
            instrument=name,
            parameters=table["parameters"],
            read_asset=read_asset,
            design=table["design"],
        )


@pytest.fixture
def report_repository(model_repository):
    """Return the in-memory repository of the report tests."""
    return ReportRepository(model_repository)


@pytest.fixture
def make_reader(report_repository, run_context, tmp_test_directory):
    """Return a factory of report readers writing below ``tmp_test_directory``."""

    def _make(model_repository=None, output="reports", **args):
        arguments = {
            "telescope": "LSTN-01",
            "site": "North",
            "model_version": "8.0.0",
            "simulation_software": "sim_telarray",
        }
        arguments.update(args)
        return ReadParameters(
            arguments,
            Path(tmp_test_directory) / output,
            model_reader=model_repository or report_repository,
            context=run_context,
        )

    return _make


@pytest.fixture
def make_generator(report_repository, run_context, tmp_test_directory):
    """Return a factory of report generators writing below ``tmp_test_directory``."""

    def _make(output="reports", **overrides):
        args = {
            "model_version": "8.0.0",
            "site": "North",
            "telescope": "LSTN-01",
            "simulation_software": "sim_telarray",
        }
        args.update(overrides)
        return ReportGenerator(
            args,
            Path(tmp_test_directory) / output,
            model_reader=report_repository,
            context=run_context,
        )

    return _make


def camera_tables(make_ecsv):
    """Return the ECSV texts of a seven-pixel camera with two trigger groups."""
    count = 7
    angles = [0.0] + [k * 60.0 for k in range(6)]
    radius = [0.0] + [5.0] * 6
    x_cm = [r * np.cos(np.deg2rad(a)) for r, a in zip(radius, angles)]
    y_cm = [r * np.sin(np.deg2rad(a)) for r, a in zip(radius, angles)]
    zeros = [0] * count
    layout = make_ecsv(
        {
            "pixel_id": (None, list(range(count))),
            "type_id": (None, zeros),
            "x_cm": ("cm", x_cm),
            "y_cm": ("cm", y_cm),
            "module": (None, zeros),
            "board": (None, zeros),
            "channel": (None, list(range(count))),
            "module_id": (None, ["m"] * count),
            "enabled": (None, [1] * count),
            "relative_qe": (None, [1.0] * count),
            "relative_gain": (None, [1.0] * count),
            "z_offset_cm": ("cm", [0.0] * count),
            "rotation_deg": ("deg", [0.0] * count),
            "normal_x": (None, [0.0] * count),
            "normal_y": (None, [0.0] * count),
        }
    )
    groups = make_ecsv(
        {
            "group_id": (None, [0, 1]),
            "group_order": (None, [0, 1]),
            "kind": (None, ["majority", "majority"]),
            "use_default_multiplicity": (None, [1, 1]),
            "multiplicity": (None, [2, 2]),
        }
    )
    members = make_ecsv(
        {
            "group_id": (None, [0, 0, 0, 1, 1, 1]),
            "member_order": (None, [0, 1, 2, 0, 1, 2]),
            "pixel_order": (None, [0, 1, 2, 0, 1, 2]),
            "pixel_id": (None, [0, 1, 2, 2, 3, 4]),
            "required": (None, [0] * 6),
        }
    )
    return layout, groups, members


@pytest.fixture
def camera_repository(report_repository, make_ecsv):
    """Repository whose LSTN-design and LSTN-01 have a small camera in version 8.0.0."""
    layout, groups, members = camera_tables(make_ecsv)
    pixel_types = [
        {
            "funnel_shape": {"type": "hexagon", "rotation": {"value": 0.0, "unit": "deg"}},
            "funnel_diameter": {"value": 5.0, "unit": "cm"},
        }
    ]
    records = {
        "telescope.camera.pixels.rotation": ({"value": 0.0, "unit": "deg"}, None),
        "telescope.camera.pixels.types": ({"value": pixel_types}, None),
        "telescope.camera.pixels.layout": ({"table": "layout.ecsv"}, layout),
        "telescope.camera.trigger.group.definition": ({"table": "groups.ecsv"}, groups),
        "telescope.camera.trigger.group.members": ({"table": "members.ecsv"}, members),
    }
    for element in ("LSTN-design", "LSTN-01"):
        for path, (value, table) in records.items():
            report_repository.set_record(
                "8.0.0",
                element,
                path,
                value,
                owner="LSTN-design",
                assets={value["table"]: table} if table else None,
            )
    return report_repository


@pytest.fixture
def place_telescope(report_repository):
    """Return a function that gives a telescope a position and a bounding sphere."""

    def _place(element, x, version="8.0.0", design="LSTN-design"):
        position = {
            "authoritative": "ground",
            "ground": {
                "frame": "ground",
                "x": quantity(x, "m"),
                "y": quantity(2.0, "m"),
                "z": quantity(3.0, "m"),
            },
        }
        report_repository.set_record(
            version, element, "telescope.position", position, design=design
        )
        report_repository.set_record(
            version,
            element,
            "telescope.optics.bounding_sphere",
            quantity(12.5, "m"),
            owner=design,
        )

    return _place
