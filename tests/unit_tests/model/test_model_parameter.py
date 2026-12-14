"""Unit tests for the resolved simulation model of one element (ModelParameter).

The model repository is replaced by an in-memory fake. Its inline values are the inputs of
the tests; no simulation-model data files are read.
"""

import io
from pathlib import Path

import astropy.units as u
import pytest
from astropy.table import Table
from astropy.tests.helper import assert_quantity_allclose

from simtools.model import model_parameter
from simtools.model.model_parameter import InvalidModelParameterError, ModelParameter
from simtools.model_repository import source
from simtools.model_repository.bundle import Bundle
from simtools.model_repository.repository import ModelRepositoryError
from simtools.utils import names

MODEL_VERSION = "8.0.0"
SIGNAL_CHAIN_GAIN = "telescope.camera.signal_chain.gain_channels"
FACETS_REF = "assets/facets.ecsv"
PIXEL_LAYOUT_REF = "assets/LSTN-01/telescope.camera.pixels.layout/camera_pixel_layout-1.0.0.ecsv"
REFLECTIVITY_REF = "assets/reflectivity.ecsv"
PULSE_SHAPE_REF = "assets/LSTN-design/telescope.camera.signal_chain.pulse_shape/pulse-3.0.0.ecsv"
PULSE_SHAPE = "telescope.camera.signal_chain.pulse_shape"


def _ecsv(columns):
    """Return the ECSV text of a small table as bytes."""
    buffer = io.StringIO()
    Table(columns).write(buffer, format="ascii.ecsv")
    return buffer.getvalue().encode("utf-8")


ASSETS = {
    FACETS_REF: _ecsv({"mirror_diameter": [1.2, 1.2] * u.m, "mirror_x": [0.0, 1.0] * u.m}),
    PIXEL_LAYOUT_REF: _ecsv({"pixel_id": [0, 1], "x": [0.0, 1.0] * u.m}),
    PULSE_SHAPE_REF: _ecsv({"time": [0.0, 1.0] * u.ns, "amplitude": [0.0, 1.0]}),
    REFLECTIVITY_REF: _ecsv({"wavelength": [300.0, 400.0] * u.nm, "reflectivity": [0.9, 0.9]}),
}


def _record(value, parameter_version="1.0.0", owner="LSTN-design"):
    return {
        "value": value,
        "parameter_version": parameter_version,
        "owner": owner,
        "schema_version": "1.0.0",
    }


def _bundle(name, records, design=None):
    return Bundle(
        model_version=MODEL_VERSION,
        instrument=name,
        parameters=records,
        read_asset=lambda relative: ASSETS[relative],
        design=design,
    )


class _FakeRepository:
    """In-memory model repository with one bundle per element, site and global records."""

    def __init__(self):
        lst_records = {
            "telescope.optics.bounding_sphere": _record({"unit": "m", "value": 3.48}),
            "telescope.camera.digitiser.sampling_rate": _record({"unit": "GHz", "value": 1.024}),
            "telescope.camera.pixels.layout": _record({"table": PIXEL_LAYOUT_REF}),
            "telescope.camera.signal_chain.pulse_shape": _record(
                {"shape": "gaussian"}, parameter_version="2.0.0"
            ),
            SIGNAL_CHAIN_GAIN: _record({"channels": 2}),
            "telescope.position": _record(
                {
                    "frame": "ground",
                    "ground": {
                        "x": {"unit": "m", "value": -70.91},
                        "y": {"unit": "m", "value": -52.35},
                        "z": {"unit": "m", "value": 45.0},
                    },
                }
            ),
            "telescope.optics.primary.segmented.facets": _record({"table": FACETS_REF}),
            "telescope.optics.primary.reflectivity": _record({"table": REFLECTIVITY_REF}),
            "telescope.camera.trigger.analog_sum": _record(
                {
                    "clipping": {"unit": "mV", "value": 9999.0},
                    "offset": {"unit": "ns", "value": 0.0},
                    "shaping": None,
                    "threshold": {"unit": "mV", "value": 200.0},
                }
            ),
            "telescope.camera.trigger.majority": _record(
                {
                    "fall_time": {"unit": "ns", "value": 1.0},
                    "gate_length": {"unit": "ns", "value": 10.0, "strict": True},
                    "hysteresis": {"unit": "mV", "value": 0.0},
                    "multiplicity_offset": {"value": 0},
                    "output_amplitude": {"unit": "mV", "value": 1.0},
                    "rise_time": {"unit": "ns", "value": 1.0},
                    "signal_integral_threshold": {"unit": "mV ns", "value": 2.0},
                    "threshold": {"unit": "mV", "value": 5.0},
                    "threshold_scaling": {"value": 1.0},
                    "time_over_threshold": {"unit": "ns", "value": 2.0},
                }
            ),
        }
        site_records = {
            "conditions.night_sky.scaling": _record({"value": 1.0}, owner="OBS-North"),
        }
        global_records = {
            "software.corsika.iact_max_bunches": _record({"value": 1000000}, owner="global"),
            "software.sim_telarray.minimum_photons": _record({"value": 120}, owner="global"),
        }
        self._bundles = {
            "LSTN-01": _bundle("LSTN-01", lst_records, design="LSTN-design"),
            "MSTx-FlashCam": _bundle("MSTx-FlashCam", {}),
            "OBS-North": _bundle("OBS-North", site_records),
            "OBS-South": _bundle(
                "OBS-South",
                {"conditions.night_sky.scaling": _record({"value": 1.0}, owner="OBS-South")},
            ),
            "global": _bundle("global", global_records),
        }

    def bundle(self, model_version, name):
        return self._bundles[name]

    def production_table_names(self, model_version):
        return sorted({*self._bundles, "LSTN-design"})

    def resolve_record_version(self, owner, record_path, version):
        if (owner, record_path, version) != (
            "LSTN-design",
            "telescope.camera.signal_chain.pulse_shape",
            "3.0.0",
        ):
            raise ModelRepositoryError(f"missing record {owner}:{record_path}@{version}")
        record = _record({"table": PULSE_SHAPE_REF}, parameter_version=version)
        return record, {PULSE_SHAPE_REF: ASSETS[PULSE_SHAPE_REF]}

    def site_of(self, model_version, element):
        if element == "LSTN-01":
            return "OBS-North"
        raise ModelRepositoryError(f"cannot determine the site of telescope {element}")


@pytest.fixture
def model_version():
    return MODEL_VERSION


@pytest.fixture
def model_repository():
    """In-memory repository replacing the unit-test mock."""
    return _FakeRepository()


@pytest.fixture
def lst_model(model_version, run_context):
    """Model of LSTN-01 (North) resolved from the in-memory repository."""
    return ModelParameter(
        model_version=model_version,
        array_element_name="LSTN-01",
        context=run_context,
        label="lst-model",
    )


@pytest.fixture
def site_model(model_version, run_context):
    """Site model of North."""
    return ModelParameter(model_version=model_version, site="North", context=run_context)


def test_site_is_derived_from_element_position(lst_model):
    assert lst_model.name == "LSTN-01"
    assert lst_model.site == "North"
    assert lst_model.design_model == "LSTN-design"
    assert lst_model.label == "lst-model"


def test_site_model_has_no_instrument_bundle(site_model):
    assert site_model.name is None
    assert site_model.site == "North"
    assert site_model.design_model is None
    assert site_model.bundles["instrument"] is None


def test_site_is_required_without_element(model_version, run_context):
    with pytest.raises(ValueError, match="A site is required for a site model"):
        ModelParameter(model_version=model_version, context=run_context)


def test_element_without_site_position_requires_explicit_site(model_version, run_context):
    with pytest.raises(ModelRepositoryError, match="cannot determine the site of telescope"):
        ModelParameter(
            model_version=model_version,
            array_element_name="MSTx-FlashCam",
            context=run_context,
        )


def test_explicit_site_is_used_for_element_without_site_position(model_version, run_context):
    model = ModelParameter(
        model_version=model_version,
        site="South",
        array_element_name="MSTx-FlashCam",
        context=run_context,
    )

    assert model.site == "South"
    assert model.design_model == "MSTx-FlashCam"


def test_model_requires_a_repository(monkeypatch, model_version, run_context):
    for name in (source.MODELS_PATH, source.MODELS_GIT_PATH, source.MODELS_GIT_REVISION):
        monkeypatch.delenv(name, raising=False)
    context = run_context.replace(model_reader=None)

    with pytest.raises(RuntimeError, match="No simulation model repository is configured"):
        ModelParameter(model_version=model_version, site="North", context=context)


def test_value_of_element_record(lst_model):
    assert lst_model.value("telescope.optics.bounding_sphere") == {"unit": "m", "value": 3.48}


def test_value_of_inherited_design_record(lst_model):
    assert lst_model.value("telescope.camera.digitiser.sampling_rate") == {
        "unit": "GHz",
        "value": 1.024,
    }


def test_value_of_site_record(lst_model):
    assert lst_model.value("conditions.night_sky.scaling") == {"value": 1.0}


def test_value_of_global_record(lst_model):
    assert lst_model.value("software.corsika.iact_max_bunches") == {"value": 1000000}


def test_element_record_takes_precedence_over_design(lst_model):
    assert lst_model.parameter_version("telescope.camera.pixels.layout") == "1.0.0"
    assert lst_model.value("telescope.camera.pixels.layout") == {
        "table": "assets/LSTN-01/telescope.camera.pixels.layout/camera_pixel_layout-1.0.0.ecsv"
    }


def test_value_of_unresolved_path_raises(lst_model):
    with pytest.raises(InvalidModelParameterError, match="is not resolved for LSTN-01"):
        lst_model.value("telescope.optics.focal_surface.x")


def test_has_reports_resolved_paths_of_every_scope(lst_model):
    assert lst_model.has("telescope.optics.bounding_sphere")
    assert lst_model.has("conditions.night_sky.scaling")
    assert lst_model.has("software.corsika.iact_max_bunches")
    assert not lst_model.has("telescope.no.such.path")


def test_has_for_site_model(site_model):
    assert site_model.has("conditions.night_sky.scaling")
    assert not site_model.has("telescope.optics.bounding_sphere")


def test_parameter_version(lst_model):
    assert lst_model.parameter_version("telescope.camera.digitiser.sampling_rate") == "1.0.0"
    assert lst_model.parameter_version("telescope.camera.signal_chain.pulse_shape") == "2.0.0"


def test_parameter_version_of_unresolved_path_raises(lst_model):
    with pytest.raises(InvalidModelParameterError):
        lst_model.parameter_version("telescope.no.such.path")


def test_quantity_with_unit(lst_model):
    quantity = lst_model.quantity("telescope.optics.bounding_sphere")

    assert_quantity_allclose(quantity, 3.48 * u.m)


def test_quantity_of_sub_field(lst_model):
    quantity = lst_model.quantity("telescope.position", "ground.x")

    assert_quantity_allclose(quantity, -70.91 * u.m)


def test_quantity_without_unit_is_dimensionless(lst_model):
    quantity = lst_model.quantity("software.sim_telarray.minimum_photons")

    assert quantity.unit == u.dimensionless_unscaled
    assert quantity.value == 120


def test_quantity_rejects_value_without_quantity_node(lst_model):
    with pytest.raises(InvalidModelParameterError, match="is not a quantity node"):
        lst_model.quantity(SIGNAL_CHAIN_GAIN)


def test_quantity_rejects_unknown_field(lst_model):
    with pytest.raises(KeyError, match="nope"):
        lst_model.quantity("telescope.optics.bounding_sphere", "nope")


def test_table_returns_astropy_table(lst_model):
    table = lst_model.table("telescope.optics.primary.segmented.facets")

    assert isinstance(table, Table)
    assert "mirror_diameter" in table.colnames
    assert len(table) > 0


def test_table_text_is_ecsv(lst_model):
    text = lst_model.table_text("telescope.optics.primary.segmented.facets")

    assert text.startswith("# %ECSV 1.0")


def test_table_of_value_without_table_reference_raises(lst_model):
    with pytest.raises(KeyError, match="does not reference a table in field 'table'"):
        lst_model.table("telescope.optics.bounding_sphere")


def test_paths_include_element_site_and_global_records(lst_model):
    paths = lst_model.paths()

    assert paths == sorted(paths)
    assert "telescope.optics.bounding_sphere" in paths
    assert "conditions.night_sky.scaling" in paths
    assert "software.corsika.iact_max_bunches" in paths


def test_override_replaces_value_in_memory(lst_model):
    lst_model.override("telescope.optics.bounding_sphere", {"value": 3.0, "unit": "m"})

    assert lst_model.value("telescope.optics.bounding_sphere") == {"value": 3.0, "unit": "m"}
    assert_quantity_allclose(lst_model.quantity("telescope.optics.bounding_sphere"), 3.0 * u.m)


def test_override_resets_exported_flag(lst_model):
    lst_model.model_files_exported = True

    lst_model.override("telescope.optics.bounding_sphere", {"value": 3.0, "unit": "m"})

    assert lst_model.model_files_exported is False


def test_override_keeps_parameter_version(lst_model):
    lst_model.override("telescope.camera.digitiser.sampling_rate", {"value": 2.0, "unit": "GHz"})

    assert lst_model.parameter_version("telescope.camera.digitiser.sampling_rate") == "1.0.0"


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ({"value": "x", "unit": "m"}, "is not of type 'number'"),
        ({"value": 1.0, "unit": "m", "bogus": 1}, "Additional properties are not allowed"),
    ],
)
def test_override_rejects_invalid_values(lst_model, value, match):
    with pytest.raises(ValueError, match=match):
        lst_model.override("telescope.optics.bounding_sphere", value)

    assert lst_model.value("telescope.optics.bounding_sphere") == {"unit": "m", "value": 3.48}


def test_override_rejects_unknown_path(lst_model):
    with pytest.raises(InvalidModelParameterError, match="Unknown model parameter path"):
        lst_model.override("telescope.no.such.path", 1)


def test_override_of_path_not_resolved_for_element_raises(lst_model):
    with pytest.raises(InvalidModelParameterError, match="is not resolved"):
        lst_model.override(
            "telescope.camera.trigger.stereo",
            {
                "muon_threshold": {"enabled": False},
                "random_mono_fraction": {"value": 0.0},
            },
        )


def test_override_field_replaces_only_that_field(lst_model, model_repository, model_version):
    record = "telescope.camera.trigger.majority"
    lst_model.override(f"{record}.threshold", {"value": 6.0, "unit": "mV"})

    value = lst_model.value(record)
    assert value["threshold"] == {"value": 6.0, "unit": "mV"}
    assert value["gate_length"] == {"unit": "ns", "value": 10.0, "strict": True}
    assert model_repository.bundle(model_version, "LSTN-01").value(record)["threshold"] == {
        "unit": "mV",
        "value": 5.0,
    }


def test_override_nested_field(lst_model):
    lst_model.override("telescope.camera.trigger.majority.gate_length.value", 12.0)

    assert lst_model.value("telescope.camera.trigger.majority")["gate_length"] == {
        "unit": "ns",
        "value": 12.0,
        "strict": True,
    }


def test_override_null_field(lst_model):
    lst_model.override("telescope.camera.trigger.analog_sum.shaping", None)

    assert lst_model.value("telescope.camera.trigger.analog_sum")["shaping"] is None
    assert lst_model.value("telescope.camera.trigger.analog_sum")["threshold"] == {
        "unit": "mV",
        "value": 200.0,
    }


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("telescope.camera.trigger.majority.threshold", {"value": "x", "unit": "mV"}, "invalid"),
        ("telescope.camera.trigger.majority.bogus", {"value": 1}, "Additional properties"),
        ("telescope.camera.trigger.analog_sum.shaping", {"value": None}, "invalid"),
    ],
)
def test_override_field_rejects_invalid_values(lst_model, path, value, match):
    with pytest.raises(ValueError, match=match):
        lst_model.override(path, value)


def test_override_field_of_record_not_resolved_for_element_raises(lst_model):
    with pytest.raises(InvalidModelParameterError, match="is not resolved"):
        lst_model.override("telescope.camera.trigger.stereo.muon_threshold", {"value": 1.0})


def test_split_record_path():
    assert model_parameter.split_record_path("telescope.camera.trigger.majority") == (
        "telescope.camera.trigger.majority",
        None,
    )
    assert model_parameter.split_record_path("telescope.camera.trigger.majority.threshold") == (
        "telescope.camera.trigger.majority",
        "threshold",
    )
    assert model_parameter.split_record_path(
        "telescope.camera.trigger.majority.gate_length.value"
    ) == ("telescope.camera.trigger.majority", "gate_length.value")
    with pytest.raises(InvalidModelParameterError, match="Unknown model parameter path"):
        model_parameter.split_record_path("telescope.no.such.path")
    with pytest.raises(InvalidModelParameterError, match="must be a string"):
        model_parameter.split_record_path(3)


def test_replace_record_field_creates_missing_intermediate_nodes():
    updated = model_parameter.replace_record_field({"a": {}}, "b.c", 1)

    assert updated == {"a": {}, "b": {"c": 1}}


def test_replace_record_field_rejects_non_dict_intermediate():
    with pytest.raises(InvalidModelParameterError, match="is not a field of the record value"):
        model_parameter.replace_record_field({"a": 1}, "a.b", 2)


def test_overrides_are_isolated_between_models(model_version, run_context):
    first = ModelParameter(model_version, array_element_name="LSTN-01", context=run_context)
    second = ModelParameter(model_version, array_element_name="LSTN-01", context=run_context)

    first.override("telescope.optics.bounding_sphere", {"value": 5.0, "unit": "m"})

    assert first.value("telescope.optics.bounding_sphere") == {"value": 5.0, "unit": "m"}
    assert second.value("telescope.optics.bounding_sphere") == {"unit": "m", "value": 3.48}


def test_override_does_not_change_the_repository(lst_model, model_repository, model_version):
    lst_model.override("telescope.optics.bounding_sphere", {"value": 5.0, "unit": "m"})

    assert model_repository.bundle(model_version, "LSTN-01").value(
        "telescope.optics.bounding_sphere"
    ) == {"unit": "m", "value": 3.48}


def test_overwrite_by_element_name(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "LSTN-01": {"telescope.optics.bounding_sphere": {"value": 4.0, "unit": "m"}}
        },
    )

    assert model.value("telescope.optics.bounding_sphere") == {"value": 4.0, "unit": "m"}


def test_overwrite_selects_stored_record_version(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={"LSTN-01": {PULSE_SHAPE: {"version": "3.0.0"}}},
    )

    assert model.parameter_version(PULSE_SHAPE) == "3.0.0"
    assert model.value(PULSE_SHAPE) == {"table": PULSE_SHAPE_REF}
    assert model.table(PULSE_SHAPE).colnames == ["time", "amplitude"]
    assert model.bundles["instrument"].record(PULSE_SHAPE)["owner"] == "LSTN-01"
    assert model.model_files_exported is False


def test_overwrite_version_selection_survives_bundle_write(model_version, run_context, tmp_path):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={"LSTN-01": {PULSE_SHAPE: {"version": "3.0.0"}}},
    )

    written = Bundle.from_directory(model.bundles["instrument"].write(tmp_path / "bundle"))

    assert written.table(PULSE_SHAPE).colnames == ["time", "amplitude"]


def test_overwrite_version_with_field_override(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "LSTN-01": {PULSE_SHAPE: {"version": "3.0.0", "table": PULSE_SHAPE_REF}}
        },
    )

    assert model.parameter_version(PULSE_SHAPE) == "3.0.0"
    assert model.value(PULSE_SHAPE) == {"table": PULSE_SHAPE_REF}


def test_overwrite_version_with_invalid_field_override_raises(model_version, run_context):
    with pytest.raises(ValueError, match="table"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={
                "LSTN-01": {PULSE_SHAPE: {"version": "3.0.0", "table": 5}}
            },
        )


def test_overwrite_unknown_record_version_raises(model_version, run_context):
    with pytest.raises(ValueError, match=r"Cannot select version 9.9.9 of .*pulse_shape"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={"LSTN-01": {PULSE_SHAPE: {"version": "9.9.9"}}},
        )


def test_overwrite_version_selection_rejects_field_path_and_empty_version(lst_model):
    with pytest.raises(ValueError, match="record path"):
        lst_model.override(f"{PULSE_SHAPE}.table", {"version": "3.0.0"})
    with pytest.raises(ValueError, match="non-empty string"):
        lst_model.override(PULSE_SHAPE, {"version": ""})


def test_overwrite_by_design_name(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "LSTN-design": {"telescope.optics.bounding_sphere": {"value": 4.5, "unit": "m"}}
        },
    )

    assert model.value("telescope.optics.bounding_sphere") == {"value": 4.5, "unit": "m"}


def test_overwrite_by_site_name(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "OBS-North": {"conditions.night_sky.scaling": {"value": 2.0}}
        },
    )

    assert model.value("conditions.night_sky.scaling") == {"value": 2.0}


def test_overwrite_by_global_name(model_version, run_context):
    model = ModelParameter(
        model_version,
        site="North",
        context=run_context,
        overwrite_model_parameter_dict={
            "global": {"software.corsika.iact_max_bunches": {"value": 2000}}
        },
    )

    assert model.value("software.corsika.iact_max_bunches") == {"value": 2000}


def test_overwrite_ignores_other_elements(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "MSTx-FlashCam": {"telescope.optics.bounding_sphere": {"value": 9.0, "unit": "m"}},
            "OBS-South": {"conditions.night_sky.scaling": {"value": 9.0}},
        },
    )

    assert model.value("telescope.optics.bounding_sphere") == {"unit": "m", "value": 3.48}
    assert model.value("conditions.night_sky.scaling") == {"value": 1.0}


def test_overwrite_with_legacy_format_raises(model_version, run_context):
    legacy = {
        "model_version": "6.0.2",
        "model_update": "patch_update",
        "changes": {"LSTN-design": {"camera_transmission": {"version": "2.0.0", "value": 0.1}}},
    }
    with pytest.raises(ValueError, match=r"Overwrite element 'model_version' is not an element"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict=legacy,
        )


def test_overwrite_with_element_not_in_production_raises(model_version, run_context):
    with pytest.raises(ValueError, match=r"Overwrite element 'LSTN-99' is not an element"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={"LSTN-99": {"telescope.optics.bounding_sphere": None}},
        )


def test_overwrite_of_other_element_with_unknown_path_raises(model_version, run_context):
    with pytest.raises(ValueError, match=r"Unknown model parameter path: telescope\.no\.such"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={"MSTx-FlashCam": {"telescope.no.such": 1.0}},
        )


def test_overwrite_of_other_element_with_invalid_value_raises(model_version, run_context):
    with pytest.raises(ValueError, match=r"telescope\.optics\.bounding_sphere"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={
                "MSTx-FlashCam": {"telescope.optics.bounding_sphere": {"value": "x", "unit": "m"}}
            },
        )


def test_overwrite_without_values_is_a_no_op(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={"LSTN-01": None},
    )

    assert model.value("telescope.optics.bounding_sphere") == {"unit": "m", "value": 3.48}


def test_overwrite_with_invalid_value_fails_at_construction(model_version, run_context):
    with pytest.raises(ValueError, match=r"telescope\.optics\.bounding_sphere"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={
                "LSTN-01": {"telescope.optics.bounding_sphere": {"value": "x", "unit": "m"}}
            },
        )


def test_config_file_path_uses_model_directory(lst_model, tmp_test_directory):
    model = ModelParameter(
        "8.0.0",
        array_element_name="LSTN-01",
        context=lst_model.context,
        model_directory=tmp_test_directory,
    )

    assert model.config_file_directory == tmp_test_directory
    assert model.config_file_path == tmp_test_directory / names.sim_telarray_config_file_name(
        site="North", telescope_model_name="LSTN-01"
    )


def test_config_file_directory_is_set_from_io_handler(lst_model):
    directory = lst_model.config_file_directory

    assert directory == lst_model.io_handler.get_model_configuration_directory(
        model_version=lst_model.model_version
    )
    assert lst_model.config_file_path.parent == directory


def test_bundles_are_copies(lst_model):
    bundles = lst_model.bundles
    bundles.clear()

    assert set(lst_model.bundles) == {"instrument", "site", "global"}


def test_override_with_local_table_file(model_repository, run_context, tmp_test_directory):
    model = ModelParameter("8.0.0", array_element_name="LSTN-01", context=run_context)
    path = "telescope.optics.primary.reflectivity"
    table_file = Path(tmp_test_directory) / "reflectivity.ecsv"
    table_file.write_text(model.table_text(path), encoding="utf-8")

    model.override(path, {"table": str(table_file)})

    assert model.value(path)["table"] == str(table_file.resolve())
    assert model.table_text(path) == table_file.read_text(encoding="utf-8")


def test_override_with_missing_table_file_raises(model_repository, run_context):
    model = ModelParameter("8.0.0", array_element_name="LSTN-01", context=run_context)
    with pytest.raises(FileNotFoundError, match="Table file for override not found"):
        model.override("telescope.optics.primary.reflectivity", {"table": "missing.ecsv"})


def test_read_model_table_requires_model_version(model_repository, run_context):
    table_config = {
        "parameter": "telescope.camera.pixels.layout",
        "site": "North",
        "telescope": "LSTN-01",
    }

    with pytest.raises(ValueError, match="A model version is required"):
        model_parameter.read_model_table(table_config, model_repository, context=run_context)


BOUNDING_SPHERE = "telescope.optics.bounding_sphere"


def test_design_override_applies_to_record_owned_by_design(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "LSTN-design": {BOUNDING_SPHERE: {"value": 4.5, "unit": "m"}}
        },
    )

    assert model.value(BOUNDING_SPHERE) == {"value": 4.5, "unit": "m"}


@pytest.mark.parametrize("order", ["design_first", "individual_first"])
def test_individual_override_wins_over_design_override_in_any_order(
    model_version, run_context, order
):
    overrides = {
        "LSTN-design": {BOUNDING_SPHERE: {"value": 4.5, "unit": "m"}},
        "LSTN-01": {BOUNDING_SPHERE: {"value": 6.0, "unit": "m"}},
    }
    if order == "individual_first":
        overrides = dict(reversed(overrides.items()))
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict=overrides,
    )

    assert model.value(BOUNDING_SPHERE) == {"value": 6.0, "unit": "m"}


def test_design_override_ignored_for_record_owned_by_individual(
    model_version, run_context, model_repository
):
    individual = model_repository._bundles["LSTN-01"]
    individual.parameters[BOUNDING_SPHERE] = _record({"unit": "m", "value": 3.48}, owner="LSTN-01")
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "LSTN-design": {BOUNDING_SPHERE: {"value": 4.5, "unit": "m"}}
        },
    )

    assert model.value(BOUNDING_SPHERE) == {"unit": "m", "value": 3.48}


def test_individual_override_takes_ownership_of_record(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={"LSTN-01": {BOUNDING_SPHERE: {"value": 6.0, "unit": "m"}}},
    )

    assert model.bundles["instrument"].record(BOUNDING_SPHERE)["owner"] == "LSTN-01"


def test_site_override_changes_only_site_bundle(model_version, run_context):
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "OBS-North": {"conditions.night_sky.scaling": {"value": 2.0}}
        },
    )

    assert model.bundles["site"].value("conditions.night_sky.scaling") == {"value": 2.0}
    assert model.bundles["global"].has("conditions.night_sky.scaling") is False


@pytest.mark.parametrize(
    ("element", "path", "match"),
    [
        ("OBS-North", BOUNDING_SPHERE, "Overwrite element 'OBS-North' cannot hold parameter"),
        ("global", "conditions.night_sky.scaling", "Overwrite element 'global' cannot hold"),
        ("LSTN-01", "conditions.night_sky.scaling", "Overwrite element 'LSTN-01' cannot hold"),
    ],
)
def test_override_of_path_the_named_element_cannot_hold_raises(
    model_version, run_context, element, path, match
):
    with pytest.raises(ValueError, match=match):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={element: {path: {"value": 1.0}}},
        )


def test_site_of_telescope_must_match_given_site(model_version, run_context):
    with pytest.raises(ValueError, match="is a telescope at site North, not at site South"):
        ModelParameter(
            model_version,
            site="South",
            array_element_name="LSTN-01",
            context=run_context,
        )


def test_site_of_telescope_matching_given_site(model_version, run_context):
    model = ModelParameter(
        model_version, site="North", array_element_name="LSTN-01", context=run_context
    )

    assert model.site == "North"


def test_given_site_is_kept_for_element_without_derivable_site(model_version, run_context):
    model = ModelParameter(
        model_version, site="South", array_element_name="MSTx-FlashCam", context=run_context
    )

    assert model.site == "South"


def test_override_of_table_checks_columns_against_descriptor(lst_model, tmp_test_directory):
    table_file = Path(tmp_test_directory) / "facets.ecsv"
    Table({"mirror_x": [0.0, 1.0] * u.m}).write(table_file, format="ascii.ecsv")

    with pytest.raises(ValueError, match=r"invalid: .*missing column 'mirror_diameter'"):
        lst_model.override("telescope.optics.primary.segmented.facets", {"table": str(table_file)})

    assert lst_model.value("telescope.optics.primary.segmented.facets") == {"table": FACETS_REF}


def test_override_of_other_element_field_is_validated(model_version, run_context, model_repository):
    majority = model_repository._bundles["LSTN-01"].parameters["telescope.camera.trigger.majority"]
    model_repository._bundles["MSTx-FlashCam"].parameters["telescope.camera.trigger.majority"] = (
        majority
    )
    with pytest.raises(ValueError, match="invalid"):
        ModelParameter(
            model_version,
            array_element_name="LSTN-01",
            context=run_context,
            overwrite_model_parameter_dict={
                "MSTx-FlashCam": {
                    "telescope.camera.trigger.majority.threshold": {"value": "x", "unit": "mV"}
                }
            },
        )


def test_override_of_other_element_with_valid_field_is_accepted(
    model_version, run_context, model_repository
):
    majority = model_repository._bundles["LSTN-01"].parameters["telescope.camera.trigger.majority"]
    model_repository._bundles["MSTx-FlashCam"].parameters["telescope.camera.trigger.majority"] = (
        majority
    )
    model = ModelParameter(
        model_version,
        array_element_name="LSTN-01",
        context=run_context,
        overwrite_model_parameter_dict={
            "MSTx-FlashCam": {
                "telescope.camera.trigger.majority.threshold": {"value": 6.0, "unit": "mV"}
            }
        },
    )

    assert model.value("telescope.camera.trigger.majority")["threshold"] == {
        "unit": "mV",
        "value": 5.0,
    }


def test_mutating_value_of_one_model_does_not_affect_another(model_version, run_context):
    first = ModelParameter(model_version, array_element_name="LSTN-01", context=run_context)
    second = ModelParameter(model_version, array_element_name="LSTN-01", context=run_context)

    first.value(BOUNDING_SPHERE)["value"] = 99.0

    assert second.value(BOUNDING_SPHERE) == {"unit": "m", "value": 3.48}
