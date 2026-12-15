"""Repository-level validation of the simulation-model parameter assets."""

from pathlib import Path

import pytest
from astropy.table import Table

from simtools.application.model_reader import create_model_reader_from_configuration
from simtools.data_model import model_schema
from simtools.model.model_parameter import ModelParameter
from simtools.model_repository.bundle import field_value
from simtools.simtel.simtel_config_writer import SimtelConfigWriter
from simtools.testing import options

PULSE_SHAPE_PATH = "telescope.camera.signal_chain.pulse_shape"


def _model_source_configuration(request, simtools_root_path):
    """Return the configured filesystem or Git model source."""
    configured = options.get_mirrored_option(request.config, "simulation_models_path")
    if configured:
        path = Path(configured)
        path = path if path.is_absolute() else Path(simtools_root_path) / path
        return {"simulation_models_path": path} if path.is_dir() else None

    git_path = options.get_mirrored_option(request.config, "simulation_models_git_path")
    if git_path:
        git_path = Path(git_path)
        git_path = git_path if git_path.is_absolute() else Path(simtools_root_path) / git_path
        return {
            "simulation_models_git_path": git_path,
            "simulation_models_git_revision": options.get_mirrored_option(
                request.config, "simulation_models_git_revision"
            )
            or "HEAD",
        }

    path = Path(simtools_root_path).parent / "simulation-models"
    return {"simulation_models_path": path} if path.is_dir() else None


def _selected_versions(reader, selection):
    """Return the requested model versions, or all versions of the repository."""
    if selection:
        return selection.split(",")
    return reader.model_versions()


def _write_deterministic_fadc_templates(table, destination, output_name):
    """Compare all three sim_telarray FADC files after permuting the input table."""
    permuted = Table(table[table.colnames[::-1]][::-1], copy=True)
    written = set()
    for suffix, gain in (("reference", None), ("HG", "HG"), ("LG", "LG")):
        first = destination / f"first-{suffix}-{output_name}"
        second = destination / f"second-{suffix}-{output_name}"
        if gain is None:
            SimtelConfigWriter._write_fadc_reference_template(table, first)
            SimtelConfigWriter._write_fadc_reference_template(permuted, second)
        else:
            SimtelConfigWriter._write_fadc_gain_response(table, gain, first)
            SimtelConfigWriter._write_fadc_gain_response(permuted, gain, second)
        assert first.read_bytes() == second.read_bytes()
        written.update((first.name, second.name))
    return written


def test_production_model_parameters_are_valid(request, simtools_root_path):
    """Validate the resolved parameters of every production table of the selected versions."""
    source_configuration = _model_source_configuration(request, simtools_root_path)
    if source_configuration is None:
        pytest.skip("No simulation-model repository is configured")

    reader = create_model_reader_from_configuration(source_configuration)
    checked_tables = set()
    for model_version in _selected_versions(reader, request.config.getoption("model_version")):
        for table_name in reader.production_table_names(model_version):
            bundle = reader.bundle(model_version, table_name)
            resolved = {path: record["value"] for path, record in bundle.parameters.items()}
            model_schema.validate_resolved_model(resolved)
            _validate_bundle_tables(bundle, resolved, checked_tables, model_version)


def _validate_bundle_tables(bundle, resolved, checked_tables, model_version):
    for path, value in resolved.items():
        descriptor = model_schema.get_descriptor(path)
        fields = set(descriptor.get("tables", {}))
        if isinstance(value, dict) and "table" in value:
            fields.add("table")
        for field in fields:
            reference = field_value(value, field)
            if (
                reference is None
                or (model_version, bundle.instrument, path, field, reference) in checked_tables
            ):
                continue
            table = bundle.table(path, field)
            assert len(table) > 0, f"{bundle.instrument} {path} {field} has no rows"
            model_schema.validate_table(path, table, field)
            checked_tables.add((model_version, bundle.instrument, path, field, reference))


def test_fadc_template_assets_are_deterministic(request, simtools_root_path, tmp_test_directory):
    """Write all simulator files for the LST pulse-shape asset deterministically."""
    source_configuration = _model_source_configuration(request, simtools_root_path)
    if source_configuration is None:
        pytest.skip("No simulation-model repository is configured")
    reader = create_model_reader_from_configuration(source_configuration)
    if "8.0.0" not in reader.model_versions():
        pytest.skip("The selected model repository does not contain model 8.0.0")
    model = ModelParameter("8.0.0", site="North", array_element_name="LSTN-01", model_reader=reader)
    table = model.table(PULSE_SHAPE_PATH)
    if "template_kind" not in table.colnames:
        pytest.skip("The selected model does not provide unified FADC templates")
    destination = Path(tmp_test_directory) / "fadc-assets"
    destination.mkdir()
    written = _write_deterministic_fadc_templates(table, destination, "lst")
    assert len(written) == 6
    assert all((destination / name).stat().st_size > 0 for name in written)
