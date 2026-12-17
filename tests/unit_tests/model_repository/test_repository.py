"""Unit tests for the model repository (resolution and bundle writing)."""

import json
from pathlib import Path

import pytest

from simtools.model_repository.repository import ModelRepository, ModelRepositoryError
from simtools.model_repository.storage import DirectoryStorage

MODEL_VERSION = "1.0.0"
ECSV_BYTES = b"# %ECSV 1.0\n"


def _from_files(path):
    """Open synthetic test data (records are not complete descriptor values)."""
    return ModelRepository.from_files(path, validate=False)


def _from_git(root, commit):
    return ModelRepository.from_git(root, commit, validate=False)


def _json_bytes(data):
    return json.dumps(data, indent=2).encode("utf-8")


def _add_table(files, name, parameters, design=None):
    data = {
        "production_table_name": name,
        "model_version": MODEL_VERSION,
        "parameters": parameters,
    }
    if design is not None:
        data["design"] = design
    files[f"simulation-models/productions/{MODEL_VERSION}/{name}.json"] = _json_bytes(data)


def _add_record(files, owner, dotted, version, value):
    parts = dotted.split(".")
    relative = "/".join(["simulation-models", "model_parameters", owner, *parts])
    files[f"{relative}/{parts[-1]}-{version}.json"] = _json_bytes(
        {
            "parameter": dotted,
            "instrument": owner,
            "parameter_version": version,
            "schema_version": "1.0.0",
            "value": value,
        }
    )


def _synthetic_model_files():
    """Return repository-relative file contents of a small model with a design and a site."""
    files = {}
    _add_table(
        files,
        "LSTN-design",
        {
            "telescope": {
                "camera": {
                    "signal_chain": {"sampling_rate": "1.0.0"},
                    "pixel": {"layout": "1.0.0"},
                    "window": {"global_transmission": "1.0.0"},
                },
            },
            "software": {"telescope_simulation": {"photon_threshold": "1.0.0"}},
        },
    )
    _add_table(
        files,
        "LSTN-01",
        {
            "telescope": {
                "camera": {
                    "signal_chain": {"sampling_rate": "2.0.0"},
                    "window": {"global_transmission": None},
                },
                "position": "1.0.0",
            }
        },
        design="LSTN-design",
    )
    _add_table(files, "OBS-North", {"environment": {"atmosphere": {"profile": "1.0.0"}}})
    _add_table(files, "global", {"physics": {"starting_grammage": "1.0.0"}})
    _add_record(
        files,
        "LSTN-design",
        "telescope.camera.signal_chain.sampling_rate",
        "1.0.0",
        {"value": 1.024, "unit": "GHz"},
    )
    _add_record(
        files,
        "LSTN-01",
        "telescope.camera.signal_chain.sampling_rate",
        "2.0.0",
        {"value": 2.0, "unit": "GHz"},
    )
    _add_record(
        files, "LSTN-design", "telescope.camera.window.global_transmission", "1.0.0", {"value": 0.9}
    )
    _add_record(
        files, "LSTN-design", "telescope.camera.pixel.layout", "1.0.0", {"table": "layout.ecsv"}
    )
    files[
        "simulation-models/model_parameters/LSTN-design/telescope/camera/pixel/layout/layout.ecsv"
    ] = ECSV_BYTES
    _add_record(
        files,
        "LSTN-design",
        "software.telescope_simulation.photon_threshold",
        "1.0.0",
        {"value": 300},
    )
    _add_record(
        files,
        "LSTN-01",
        "telescope.position",
        "1.0.0",
        {"ground": {"site": "North", "x": {"unit": "m", "value": -70.9}}},
    )
    _add_record(files, "OBS-North", "environment.atmosphere.profile", "1.0.0", {"value": 1})
    _add_record(files, "global", "physics.starting_grammage", "1.0.0", {"value": 0.0})
    return files


def _write_tree(root, files):
    """Write repository-relative files below root and return root."""
    for relative, content in files.items():
        path = Path(root) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return Path(root)


@pytest.fixture
def model_root(tmp_test_directory):
    """Return a checkout directory containing the synthetic model."""
    return _write_tree(Path(tmp_test_directory) / "checkout", _synthetic_model_files())


@pytest.fixture
def repository(model_root):
    """Return a repository read from the synthetic checkout directory."""
    return _from_files(model_root)


def test_model_versions_and_table_names(repository):
    assert repository.model_versions() == [MODEL_VERSION]
    assert repository.production_table_names(MODEL_VERSION) == [
        "LSTN-01",
        "LSTN-design",
        "OBS-North",
        "global",
    ]


def test_production_table_returns_stored_table(repository):
    table = repository.production_table(MODEL_VERSION, "LSTN-01")
    assert table["design"] == "LSTN-design"
    assert table["production_table_name"] == "LSTN-01"
    table["design"] = "changed"
    assert repository.production_table(MODEL_VERSION, "LSTN-01")["design"] == "LSTN-design"


def test_production_table_identity_mismatch_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "WrongName", {})
    key = f"simulation-models/productions/{MODEL_VERSION}/WrongName.json"
    files[key] = _json_bytes(
        {"production_table_name": "Other", "model_version": MODEL_VERSION, "parameters": {}}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "identity", files))
    with pytest.raises(ModelRepositoryError, match="identity/version mismatch"):
        repository.production_table(MODEL_VERSION, "WrongName")


def test_resolve_inherits_design_and_attributes_owner(repository):
    resolved = repository.resolve(MODEL_VERSION, "LSTN-01")

    assert resolved.model_version == MODEL_VERSION
    assert resolved.instrument == "LSTN-01"
    assert resolved.design == "LSTN-design"
    sampling = resolved.parameters["telescope.camera.signal_chain.sampling_rate"]
    assert sampling == {
        "value": {"value": 2.0, "unit": "GHz"},
        "parameter_version": "2.0.0",
        "owner": "LSTN-01",
        "schema_version": "1.0.0",
    }
    tailcut = resolved.parameters["software.telescope_simulation.photon_threshold"]
    assert tailcut["owner"] == "LSTN-design"
    assert tailcut["parameter_version"] == "1.0.0"


def test_resolve_null_clears_inherited_path_and_lists_it_as_absent(repository):
    resolved = repository.resolve(MODEL_VERSION, "LSTN-01")

    assert resolved.absent == ["telescope.camera.window.global_transmission"]
    assert "telescope.camera.window.global_transmission" not in resolved.parameters


def test_resolve_rewrites_table_references_to_owner_assets(repository):
    resolved = repository.resolve(MODEL_VERSION, "LSTN-01")

    layout = resolved.parameters["telescope.camera.pixel.layout"]
    assert layout["owner"] == "LSTN-design"
    assert layout["value"] == {
        "table": "assets/LSTN-design/telescope.camera.pixel.layout/layout.ecsv"
    }
    assert resolved.assets == {
        "assets/LSTN-design/telescope.camera.pixel.layout/layout.ecsv": (
            "simulation-models/model_parameters/LSTN-design/telescope/camera/pixel/layout/"
            "layout.ecsv"
        )
    }


def test_resolve_record_version_returns_stored_record_and_assets(repository):
    record, assets = repository.resolve_record_version(
        "LSTN-design", "telescope.camera.pixel.layout", "1.0.0"
    )

    assert record == {
        "value": {"table": "assets/LSTN-design/telescope.camera.pixel.layout/layout.ecsv"},
        "parameter_version": "1.0.0",
        "owner": "LSTN-design",
        "schema_version": "1.0.0",
    }
    assert assets == {"assets/LSTN-design/telescope.camera.pixel.layout/layout.ecsv": ECSV_BYTES}


def test_resolve_record_version_of_unknown_version_raises(repository):
    with pytest.raises(ModelRepositoryError, match="missing record"):
        repository.resolve_record_version(
            "LSTN-design", "telescope.camera.signal_chain.sampling_rate", "9.9.9"
        )


def test_resolve_rewrites_nested_table_references_to_owner_assets(tmp_test_directory):
    dsum = "telescope.camera.trigger.logic"
    files = {}
    _add_table(files, "LSTN-01", {"telescope": {"camera": {"trigger": {"logic": "1.0.0"}}}})
    _add_record(
        files,
        "LSTN-01",
        dsum,
        "1.0.0",
        {"threshold": {"value": 62, "unit": "count"}, "shaping": {"table": "shaping.ecsv"}},
    )
    files[f"simulation-models/model_parameters/LSTN-01/{dsum.replace('.', '/')}/shaping.ecsv"] = (
        ECSV_BYTES
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "nested", files))

    resolved = repository.resolve(MODEL_VERSION, "LSTN-01")

    assert resolved.parameters[dsum]["value"]["shaping"] == {
        "table": f"assets/LSTN-01/{dsum}/shaping.ecsv"
    }
    assert resolved.assets == {
        f"assets/LSTN-01/{dsum}/shaping.ecsv": (
            f"simulation-models/model_parameters/LSTN-01/{dsum.replace('.', '/')}/shaping.ecsv"
        )
    }


def test_write_bundle_uses_reference_encoding_and_copies_assets(repository, tmp_test_directory):
    output = Path(tmp_test_directory) / "bundles" / "LSTN-01"
    assert repository.write_bundle(MODEL_VERSION, "LSTN-01", output) == output

    expected_document = {
        "absent": ["telescope.camera.window.global_transmission"],
        "design": "LSTN-design",
        "format": "simulation-model.resolved",
        "format_version": "1.0.0",
        "instrument": "LSTN-01",
        "model_version": MODEL_VERSION,
        "parameters": repository.resolve(MODEL_VERSION, "LSTN-01").parameters,
    }
    expected = (
        json.dumps(expected_document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    assert (output / "model.json").read_bytes() == expected
    copied = output / "assets" / "LSTN-design" / "telescope.camera.pixel.layout" / "layout.ecsv"
    assert copied.read_bytes() == ECSV_BYTES


def test_write_bundle_refuses_existing_output(repository, tmp_test_directory):
    output = Path(tmp_test_directory) / "existing"
    output.mkdir()
    with pytest.raises(ModelRepositoryError, match="must be a new directory"):
        repository.write_bundle(MODEL_VERSION, "LSTN-01", output)


def test_write_telescope_bundles_writes_telescope_site_and_global(repository, tmp_test_directory):
    output = Path(tmp_test_directory) / "telescope-bundles"

    targets = repository.write_telescope_bundles(MODEL_VERSION, "LSTN-01", output)

    assert targets == {
        "telescope": output / "LSTN-01",
        "site": output / "OBS-North",
        "global": output / "global",
    }
    for target in targets.values():
        assert (target / "model.json").is_file()


def test_write_telescope_bundles_rejects_site_mismatch(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "LSTS-01", {"telescope": {"position": "1.0.0"}})
    _add_record(files, "LSTS-01", "telescope.position", "1.0.0", {"ground": {"site": "North"}})
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "mismatch", files))
    with pytest.raises(
        ModelRepositoryError, match=r"sites disagree between telescope\.position and the name"
    ):
        repository.write_telescope_bundles(
            MODEL_VERSION, "LSTS-01", Path(tmp_test_directory) / "mismatch-out"
        )


def test_design_cycle_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "CycleA", {}, design="CycleB")
    _add_table(files, "CycleB", {}, design="CycleA")
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "cycle", files))
    with pytest.raises(ModelRepositoryError, match="design inheritance cycle"):
        repository.resolve(MODEL_VERSION, "CycleA")


def test_leaf_conflicting_with_inherited_namespace_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "ConflictTel", {"telescope": {"camera": "1.0.0"}}, design="LSTN-design")
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "conflict", files))
    with pytest.raises(ModelRepositoryError, match="parameter path conflicts"):
        repository.resolve(MODEL_VERSION, "ConflictTel")


def test_missing_record_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files, "MissingTel", {"telescope": {"camera": {"signal_chain": {"sampling_rate": "9.9.9"}}}}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "missing", files))
    with pytest.raises(ModelRepositoryError, match="missing record"):
        repository.resolve(MODEL_VERSION, "MissingTel")


def test_unsafe_asset_name_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "UnsafeTel", {"telescope": {"camera": {"pixel": {"layout": "1.0.0"}}}})
    _add_record(
        files, "UnsafeTel", "telescope.camera.pixel.layout", "1.0.0", {"table": "../x.ecsv"}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "unsafe", files))
    with pytest.raises(ModelRepositoryError, match="unsafe asset name"):
        repository.resolve(MODEL_VERSION, "UnsafeTel")


def test_from_files_accepts_checkout_and_models_directory(model_root):
    from_checkout = _from_files(model_root)
    from_models = _from_files(model_root / "simulation-models")

    assert from_models.model_versions() == from_checkout.model_versions()
    assert from_models.resolve(MODEL_VERSION, "LSTN-01") == from_checkout.resolve(
        MODEL_VERSION, "LSTN-01"
    )


def test_from_files_rejects_missing_model(tmp_test_directory):
    empty = Path(tmp_test_directory) / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No simulation model found"):
        _from_files(empty)


def test_git_source_resolves_like_directory(tmp_test_directory, make_git_repository):
    files = _synthetic_model_files()
    root, commit = make_git_repository(Path(tmp_test_directory) / "git-model", files)

    from_git = _from_git(root, commit)
    from_directory = _from_files(_write_tree(Path(tmp_test_directory) / "same-directory", files))

    assert from_git.model_versions() == [MODEL_VERSION]
    assert from_git.resolve(MODEL_VERSION, "LSTN-01") == from_directory.resolve(
        MODEL_VERSION, "LSTN-01"
    )


def test_storage_constructor_accepts_directory_storage(model_root, tmp_test_directory):
    repository = ModelRepository(DirectoryStorage(model_root), validate=False)
    output = Path(tmp_test_directory) / "from-storage"
    repository.write_bundle(MODEL_VERSION, "global", output)
    assert (output / "model.json").is_file()


def _write_release(model_root, model_version, content):
    path = Path(model_root) / "simulation-models" / "releases" / f"{model_version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_release_info_reads_the_release_record(model_root):
    record = {
        "model_version": MODEL_VERSION,
        "model_update": "full_update",
        "model_version_history": ["0.9.0"],
        "model_status": "production",
        "description": "Synthetic release.\n",
    }
    _write_release(model_root, MODEL_VERSION, json.dumps(record))
    repository = _from_files(model_root)

    assert repository.release_info(MODEL_VERSION) == record
    assert repository.release_info("2.0.0") is None


def test_release_info_without_release_directory_is_absent(repository):
    assert repository.release_info(MODEL_VERSION) is None


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("[]", "must contain a JSON object"),
        ("{not json", "cannot read"),
    ],
)
def test_release_info_rejects_invalid_records(model_root, content, match):
    _write_release(model_root, MODEL_VERSION, content)
    repository = _from_files(model_root)

    with pytest.raises(ModelRepositoryError, match=match):
        repository.release_info(MODEL_VERSION)


@pytest.mark.parametrize("model_version", ["../1.0.0", "a/b", ""])
def test_release_info_rejects_unsafe_versions(repository, model_version):
    with pytest.raises(ModelRepositoryError, match="unsafe production model version"):
        repository.release_info(model_version)


def test_source_name_identifies_the_storage(repository):
    assert repository.source_name
    assert repository.source_config["path"].endswith("checkout")


def test_unknown_model_version_has_no_production_tables(repository):
    assert repository.production_table_names("9.9.9") == []


def test_invalid_parameter_path_component_raises(repository, model_root):
    files = _synthetic_model_files()
    _add_table(files, "BadPathTel", {"telescope": {"camera/x": "1.0.0"}})
    repository = _from_files(_write_tree(model_root.parent / "bad-path", files))

    with pytest.raises(ModelRepositoryError, match="invalid path component below telescope"):
        repository.resolve(MODEL_VERSION, "BadPathTel")


def test_selection_must_be_version_null_or_namespace(model_root, tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "BadLeafTel", {"telescope": {"camera": 1}})
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "bad", files))

    with pytest.raises(ModelRepositoryError, match="must be a version string, null, or namespace"):
        repository.resolve(MODEL_VERSION, "BadLeafTel")


def test_record_without_value_or_schema_version_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files, "NoValueTel", {"telescope": {"camera": {"signal_chain": {"gain_channels": "1.0.0"}}}}
    )
    record_folder = "simulation-models/model_parameters/NoValueTel/telescope/camera/signal_chain"
    files[f"{record_folder}/gain_channels/gain_channels-1.0.0.json"] = _json_bytes(
        {"parameter": "telescope.camera.signal_chain.gain_channels"}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "novalue", files))

    with pytest.raises(ModelRepositoryError, match="record is missing schema_version or value"):
        repository.resolve(MODEL_VERSION, "NoValueTel")


def test_write_bundle_detects_missing_asset(tmp_test_directory):
    files = _synthetic_model_files()
    root = _write_tree(Path(tmp_test_directory) / "missing-asset", files)
    repository = _from_files(root)
    asset = "simulation-models/model_parameters/LSTN-design/telescope/camera/pixel/layout"
    (root / asset / "layout.ecsv").unlink()

    with pytest.raises(ModelRepositoryError, match="missing asset"):
        repository.write_bundle(MODEL_VERSION, "LSTN-01", Path(tmp_test_directory) / "out")


def test_write_telescope_bundles_refuses_existing_target(repository, tmp_test_directory):
    output = Path(tmp_test_directory) / "existing-target"
    (output / "OBS-North").mkdir(parents=True)

    with pytest.raises(ModelRepositoryError, match="output must be a new directory"):
        repository.write_telescope_bundles(MODEL_VERSION, "LSTN-01", output)


def test_unknown_ground_site_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "LSTX-01", {"telescope": {"position": "1.0.0"}})
    _add_record(files, "LSTX-01", "telescope.position", "1.0.0", {"ground": {"site": "Mars"}})
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "mars", files))

    with pytest.raises(ModelRepositoryError, match=r"unknown telescope\.position ground site"):
        repository.write_telescope_bundles(MODEL_VERSION, "LSTX-01", Path(tmp_test_directory) / "o")


def test_site_is_taken_from_name_without_position(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "LSTS-02", {})
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "name", files))

    assert repository.site_of(MODEL_VERSION, "LSTS-02") == "OBS-South"


def test_site_is_undetermined_without_position_or_name(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "PlainName", {})
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "plain", files))

    with pytest.raises(ModelRepositoryError, match="cannot determine the site"):
        repository.site_of(MODEL_VERSION, "PlainName")


@pytest.mark.parametrize(
    ("table_name", "match"),
    [("../escape", "unsafe production table name"), ("", "unsafe production table name")],
)
def test_unsafe_table_name_is_rejected(repository, table_name, match):
    with pytest.raises(ModelRepositoryError, match=match):
        repository.production_table(MODEL_VERSION, table_name)


def test_unsafe_model_version_is_rejected(repository):
    with pytest.raises(ModelRepositoryError, match="unsafe production model version"):
        repository.production_table_names("../1.0.0")


def test_table_parameters_must_be_an_object(tmp_test_directory):
    files = _synthetic_model_files()
    files[f"simulation-models/productions/{MODEL_VERSION}/BrokenTel.json"] = _json_bytes(
        {"production_table_name": "BrokenTel", "model_version": MODEL_VERSION, "parameters": []}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "broken", files))

    with pytest.raises(ModelRepositoryError, match="parameters must be an object"):
        repository.production_table(MODEL_VERSION, "BrokenTel")


def test_unsafe_design_name_is_rejected(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "UnsafeDesignTel", {}, design="../LSTN-design")
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "design", files))

    with pytest.raises(ModelRepositoryError, match="design must name one production table"):
        repository.resolve(MODEL_VERSION, "UnsafeDesignTel")


def test_unsafe_record_version_is_rejected(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files,
        "UnsafeVersionTel",
        {"telescope": {"camera": {"signal_chain": {"sampling_rate": "../1"}}}},
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "version", files))

    with pytest.raises(ModelRepositoryError, match="unsafe record"):
        repository.resolve(MODEL_VERSION, "UnsafeVersionTel")


def test_record_file_must_be_named_after_its_leaf_and_version(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files, "AltNameTel", {"telescope": {"camera": {"signal_chain": {"sampling_rate": "3.0.0"}}}}
    )
    folder = (
        "simulation-models/model_parameters/AltNameTel/telescope/camera/signal_chain/sampling_rate"
    )
    files[f"{folder}/rate-3.0.0.json"] = _json_bytes(
        {"schema_version": "1.0.0", "value": {"value": 3}}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "altname", files))

    with pytest.raises(ModelRepositoryError, match=r"missing record AltNameTel:.*@3\.0\.0"):
        repository.resolve(MODEL_VERSION, "AltNameTel")


def test_record_with_leaf_and_version_file_name_is_found(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files,
        "LeafNameTel",
        {"telescope": {"camera": {"signal_chain": {"sampling_rate": "3.0.0"}}}},
    )
    folder = (
        "simulation-models/model_parameters/LeafNameTel/telescope/camera/signal_chain/sampling_rate"
    )
    files[f"{folder}/sampling_rate-3.0.0.json"] = _json_bytes(
        {"schema_version": "1.0.0", "value": {"value": 3}}
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "leafname", files))

    assert repository.resolve(MODEL_VERSION, "LeafNameTel").parameters[
        "telescope.camera.signal_chain.sampling_rate"
    ]["value"] == {"value": 3}


def test_unreadable_record_json_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files, "BadJsonTel", {"telescope": {"camera": {"signal_chain": {"sampling_rate": "4.0.0"}}}}
    )
    folder = (
        "simulation-models/model_parameters/BadJsonTel/telescope/camera/signal_chain/sampling_rate"
    )
    files[f"{folder}/sampling_rate-4.0.0.json"] = b"not json"
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "badjson", files))

    with pytest.raises(ModelRepositoryError, match="cannot read"):
        repository.resolve(MODEL_VERSION, "BadJsonTel")


def test_record_that_is_not_an_object_raises(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(
        files, "ListTel", {"telescope": {"camera": {"signal_chain": {"sampling_rate": "5.0.0"}}}}
    )
    folder = (
        "simulation-models/model_parameters/ListTel/telescope/camera/signal_chain/sampling_rate"
    )
    files[f"{folder}/sampling_rate-5.0.0.json"] = b"[1, 2]"
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "list", files))

    with pytest.raises(ModelRepositoryError, match="must contain a JSON object"):
        repository.resolve(MODEL_VERSION, "ListTel")


@pytest.mark.parametrize(
    ("telescope", "position", "site"),
    [
        ("LSTN-07", {"ground": {"site": "North"}, "utm": {"site": "North"}}, "OBS-North"),
        ("LSTS-07", {"utm": {"site": "South"}}, "OBS-South"),
    ],
)
def test_site_from_position_sites_agreeing_with_name(tmp_test_directory, telescope, position, site):
    files = _synthetic_model_files()
    _add_table(files, telescope, {"telescope": {"position": "1.0.0"}})
    _add_record(files, telescope, "telescope.position", "1.0.0", position)
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "agree", files))

    assert repository.site_of(MODEL_VERSION, telescope) == site


def test_ground_and_utm_sites_must_agree(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "LSTN-07", {"telescope": {"position": "1.0.0"}})
    _add_record(
        files,
        "LSTN-07",
        "telescope.position",
        "1.0.0",
        {"ground": {"site": "North"}, "utm": {"site": "South"}},
    )
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "ground-utm", files))

    with pytest.raises(ModelRepositoryError, match=r"sites disagree between telescope\.position"):
        repository.site_of(MODEL_VERSION, "LSTN-07")


def test_utm_site_must_agree_with_name(tmp_test_directory):
    files = _synthetic_model_files()
    _add_table(files, "LSTN-07", {"telescope": {"position": "1.0.0"}})
    _add_record(files, "LSTN-07", "telescope.position", "1.0.0", {"utm": {"site": "South"}})
    repository = _from_files(_write_tree(Path(tmp_test_directory) / "utm", files))

    with pytest.raises(ModelRepositoryError, match=r"sites disagree between telescope\.position"):
        repository.site_of(MODEL_VERSION, "LSTN-07")


def test_resolve_enforces_descriptors_by_default(tmp_test_directory):
    files = _synthetic_model_files()
    table_key = f"simulation-models/productions/{MODEL_VERSION}/LSTN-design.json"
    table = json.loads(files[table_key])
    table["parameters"]["telescope"]["camera"]["unknown_parameter"] = "1.0.0"
    files[table_key] = _json_bytes(table)
    _add_record(files, "LSTN-design", "telescope.camera.unknown_parameter", "1.0.0", {"value": 1})
    repository = ModelRepository.from_files(_write_tree(Path(tmp_test_directory) / "enf", files))
    with pytest.raises(ValueError, match="Unknown model parameter path"):
        repository.resolve(MODEL_VERSION, "LSTN-design")


def test_required_inherited_parameter_cannot_be_cleared(tmp_test_directory):
    files = {}
    _add_record(
        files, "LSTN-design", "telescope.camera.number_of_pixels", MODEL_VERSION, {"value": 1}
    )
    _add_table(files, "LSTN-design", {"telescope": {"camera": {"number_of_pixels": "1.0.0"}}})
    _add_table(
        files,
        "LSTN-01",
        {"telescope": {"camera": {"number_of_pixels": None}}},
        design="LSTN-design",
    )
    repo = ModelRepository.from_files(_write_tree(tmp_test_directory, files))
    with pytest.raises(
        ValueError, match=r"telescope\.camera\.number_of_pixels: null is not permitted"
    ):
        repo.resolve(MODEL_VERSION, "LSTN-01")


def test_optional_clear_is_retained_in_resolved_absences(tmp_test_directory):
    files = {}
    _add_record(files, "OBS-North", "environment.nsb.scaling", MODEL_VERSION, {"value": 1})
    _add_table(files, "OBS-North", {"array": {"trigger": {"configuration": None}}})
    repo = ModelRepository.from_files(_write_tree(tmp_test_directory, files))
    assert repo.resolve(MODEL_VERSION, "OBS-North").absent == ["array.trigger.configuration"]


def test_write_bundle_validates_bundle_schema(tmp_test_directory):
    repository = ModelRepository(storage=None, validate=False)
    resolved = type(
        "Resolved",
        (),
        {
            "assets": {},
            "model_version": "8.0.0",
            "instrument": "",
            "design": None,
            "parameters": {},
            "absent": [],
        },
    )
    with pytest.raises(ValueError, match="instrument"):
        repository._write(resolved, Path(tmp_test_directory) / "bundle")
