"""sim_telarray telescope configurations written by simtools versus stored references.

Requires the simulation model (``SIMTOOLS_SIMULATION_MODELS_PATH``) and reference outputs
(``SIMTOOLS_SIM_TELARRAY_REFERENCE_PATH``): ``report.json`` and, per reference case,
``<version>/<telescope>/sim_telarray/`` with ``CTAO-<telescope>.cfg`` and the exported ECSV
tables. Every case of ``report.json`` that has a sim_telarray configuration is compared.

Numbers are compared with a relative tolerance of 1e-9, tables column by column. A
difference is accepted only when ``export_common.KNOWN_DIFFERENCES`` lists the parameter for
a class of the telescope (``export_common.instrument_classes``). Reference low-gain values of
-1 mean "inherit the high-gain value" and are resolved before the comparison. Reference
``use_default_multiplicity`` groups are resolved with the model's trigger multiplicity.
"""

import json
import os
from pathlib import Path

import pytest
from astropy.table import Table
from integration_tests.simtel.reference_helpers import (
    TABLE_COLUMNS_NOT_COMPARED,
    close_number,
    resolve_default_multiplicity,
)

from simtools.model import export_common
from simtools.model.telescope_model import TelescopeModel
from simtools.simtel.model_writer import get_model_writer

MODEL_PATH = os.getenv("SIMTOOLS_SIMULATION_MODELS_PATH")
REFERENCE_PATH = os.getenv("SIMTOOLS_SIM_TELARRAY_REFERENCE_PATH")

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH and REFERENCE_PATH),
    reason="SIMTOOLS_SIMULATION_MODELS_PATH and SIMTOOLS_SIM_TELARRAY_REFERENCE_PATH are required",
)

_SITE_BY_LETTER = {"N": "North", "S": "South"}


def _has_production_entry(model_version, telescope):
    """Return whether the model has a production table of the telescope (SCT is absent in 5.0.0)."""
    productions = Path(MODEL_PATH) / "simulation-models" / "productions" / model_version
    return (productions / f"{telescope}.json").is_file()


def _reference_cases():
    """Return (model_version, site, telescope) of every reference case with a configuration."""
    if not REFERENCE_PATH:
        return []
    report = json.loads((Path(REFERENCE_PATH) / "report.json").read_text(encoding="utf-8"))
    cases = []
    for key, entry in sorted(report.items()):
        if "sim_telarray" not in entry:
            continue
        model_version, telescope = key.split("/")
        if not _has_production_entry(model_version, telescope):
            continue
        cases.append((model_version, _SITE_BY_LETTER[telescope[3]], telescope))
    return cases


# Lines that describe the file rather than the telescope model.
_METADATA_PREFIXES = ("%", "config_release")


def _is_explained(name, classes):
    """Return whether the adapter lists a reference name as a known difference of an instrument class.

    sim_telarray configuration keys and metaparam lines name file parameters with a ``_file``
    suffix (for example ``asum_shaping_file`` for ``asum_shaping``).
    """
    parameter = name.removesuffix("_file")
    return any(
        parameter in difference["names"] and bool(set(difference["classes"]) & classes)
        for difference in export_common.KNOWN_DIFFERENCES
    )


def _parse_cfg(path):
    """Return (key -> value, metaparam lines, other lines) of a sim_telarray configuration."""
    values, metaparams, others = {}, [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(_METADATA_PREFIXES):
            continue
        if stripped.startswith("metaparam"):
            metaparams.append(stripped)
        elif "=" in stripped:
            key, value = stripped.split("=", 1)
            values[key.strip()] = value.strip()
        else:
            others.append(stripped)
    return values, metaparams, others


def _parse_value(text):
    """Return a sim_telarray configuration value as a number, a list of numbers or a string."""
    try:
        numbers = [float(token) for token in text.split()]
    except ValueError:
        return text
    return numbers[0] if len(numbers) == 1 else numbers


def _agree(name, reference, generated):
    """Return whether two configuration values agree (see ``export_common.values_equivalent``)."""
    return export_common.values_equivalent(name, _parse_value(reference), _parse_value(generated))


def _is_inherited_low_gain(key, reference, generated, generated_values):
    """Return whether reference -1 (inherit high gain) equals the generated high-gain value."""
    high_gain_key = "fadc_" + key[len("fadc_lg_") :]
    return (
        key.startswith("fadc_lg_")
        and _agree(key, reference, "-1.0")
        and high_gain_key in generated_values
        and _agree(high_gain_key, generated_values[high_gain_key], generated)
    )


def _compare_values(reference_values, generated_values, classes):
    """Return the unexplained value differences of two sim_telarray configuration dictionaries."""
    problems = []
    for key in sorted(set(reference_values) | set(generated_values)):
        if key not in generated_values:
            if not _is_explained(key, classes):
                problems.append(f"only in reference: {key} = {reference_values[key]}")
        elif key not in reference_values:
            problems.append(f"only in generated: {key} = {generated_values[key]}")
        elif not _values_agree(key, reference_values, generated_values, classes):
            problems.append(
                f"{key}: reference {reference_values[key]!r} generated {generated_values[key]!r}"
            )
    return problems


def _values_agree(key, reference_values, generated_values, classes):
    """Return whether a key agrees, or its difference is explained by the adapter."""
    reference, generated = reference_values[key], generated_values[key]
    if _agree(key.removesuffix("_file"), reference, generated):
        return True
    if _is_inherited_low_gain(key, reference, generated, generated_values):
        return True
    return _is_explained(key, classes)


def _compare_metaparams(reference_meta, generated_meta, classes):
    """Return the unexplained metaparam lines of two sim_telarray configuration files."""
    problems = [
        f"only in reference: {line}"
        for line in sorted(set(reference_meta) - set(generated_meta))
        if not _is_explained(line.split()[-1], classes)
    ]
    problems += [
        f"only in generated: {line}" for line in sorted(set(generated_meta) - set(reference_meta))
    ]
    return problems


def _compare_cfg(reference_path, generated_path, classes):
    """Return the unexplained differences of two sim_telarray configuration files."""
    reference_values, reference_meta, _ = _parse_cfg(reference_path)
    generated_values, generated_meta, _ = _parse_cfg(generated_path)
    return _compare_values(reference_values, generated_values, classes) + _compare_metaparams(
        reference_meta, generated_meta, classes
    )


def _compare_columns(reference_table, generated_table, name):
    """Return the column differences of two tables with the same columns and rows."""
    problems = []
    for column in reference_table.colnames:
        if column in TABLE_COLUMNS_NOT_COMPARED:
            continue
        reference_values, generated_values = reference_table[column], generated_table[column]
        if reference_values.dtype.kind in "fi":
            equal = all(
                close_number(float(a), float(b))
                for a, b in zip(reference_values, generated_values, strict=True)
            )
        else:
            equal = [str(v) for v in reference_values] == [str(v) for v in generated_values]
        if not equal:
            problems.append(f"{name}: column {column} differs")
    return problems


def _compare_table(reference_file, generated_file, default_multiplicity):
    """Return the differences of one exported ECSV table pair."""
    reference_table = Table.read(reference_file, format="ascii.ecsv")
    if reference_file.name.startswith("camera_trigger_groups-"):
        reference_table = resolve_default_multiplicity(reference_table, default_multiplicity)
    generated_table = Table.read(generated_file, format="ascii.ecsv")
    if reference_table.colnames != generated_table.colnames:
        return [
            f"{reference_file.name}: columns {reference_table.colnames} vs {generated_table.colnames}"
        ]
    if len(reference_table) != len(generated_table):
        return [f"{reference_file.name}: row count differs"]
    return _compare_columns(reference_table, generated_table, reference_file.name)


def _generated_table(generated_dir, name):
    """Return the exported table of a reference name; model assets may carry a content prefix."""
    exact = Path(generated_dir) / name
    if exact.exists():
        return exact
    prefixed = sorted(Path(generated_dir).glob(f"*-{name}"))
    return prefixed[0] if len(prefixed) == 1 else None


def _compare_tables(reference_dir, generated_dir, classes, default_multiplicity):
    """Return column-wise differences of the ECSV tables exported by both sources."""
    problems = []
    for reference_file in sorted(Path(reference_dir).glob("*.ecsv")):
        if _is_explained(reference_file.name.split("-")[0], classes):
            continue
        generated_file = _generated_table(generated_dir, reference_file.name)
        if generated_file is None:
            problems.append(f"table missing in generated output: {reference_file.name}")
            continue
        problems += _compare_table(reference_file, generated_file, default_multiplicity)
    return problems


def _default_multiplicity(telescope_model):
    """Return the trigger-pixel multiplicity that reference default groups refer to."""
    path = "telescope.camera.trigger.default_multiplicity"
    return telescope_model.value(path)["value"] if telescope_model.has(path) else None


@pytest.mark.parametrize(("model_version", "site", "telescope"), _reference_cases())
def test_sim_telarray_configuration_matches_reference(tmp_path, model_version, site, telescope):
    reference_dir = Path(REFERENCE_PATH) / model_version / telescope / "sim_telarray"
    model_directory = tmp_path / "sim_telarray"
    telescope_model = TelescopeModel(
        site=site,
        telescope_name=telescope,
        model_version=model_version,
        label="reference",
        model_directory=model_directory,
    )
    classes = export_common.instrument_classes(telescope_model.bundles["instrument"])
    cfg_path = get_model_writer(telescope_model).write_sim_telarray_config_file()

    problems = _compare_cfg(reference_dir / f"CTAO-{telescope}.cfg", cfg_path, classes)
    problems += _compare_tables(
        reference_dir, model_directory, classes, _default_multiplicity(telescope_model)
    )

    assert not problems, "\n".join(problems)
