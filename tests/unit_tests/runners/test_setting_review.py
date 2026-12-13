"""Tests for summarizing executed parameter-setting workflows for review."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from simtools.io import ascii_handler
from simtools.runners import setting_review

REVIEW_BRANCH = "review-branch"
REMOTE = "git@gitlab.example.org:group/simulation-model.git"
WEB_BASE = "https://gitlab.example.org/group/simulation-model"
INSTRUMENT = "LSTN-design"
DERIVED_ACTIVITY = "5d1e7c52-6b7a-4c1e-9d55-7a1f0c2b9e01"
SCALAR_ACTIVITY = "9a8b7c6d-1e2f-4a3b-8c4d-5e6f7a8b9c02"
LATER_ACTIVITY = "0c1d2e3f-4a5b-4c6d-8e7f-9a0b1c2d3e03"
ECSV_BYTES = b"# %ECSV 1.0\n# ---\n"
PNG_BYTES = b"\x89PNG\r\n\x1a\nfake"
SCALAR = "software.sim_telarray.minimum_photons"
TABLE_PARAMETER = "telescope.camera.night_sky.pixel_rate"
TABLE_FILE = "nsb_pixel_rate-4.0.0.ecsv"


def _dotted(parameter):
    """Return the nested directory of a dotted record path."""
    return Path(*parameter.split("."))


def _write_scalar(root, activity_id, version, value):
    directory = root / "output" / INSTRUMENT / _dotted(SCALAR) / activity_id / _dotted(SCALAR)
    directory.mkdir(parents=True)
    ascii_handler.write_data_to_file(
        {
            "instrument": INSTRUMENT,
            "parameter": SCALAR,
            "parameter_version": version,
            "schema_version": "1.0.0",
            "value": {"value": value},
        },
        directory / f"{SCALAR}-{version}.json",
    )


@pytest.fixture
def repo_root(tmp_test_directory):
    root = Path(tmp_test_directory) / "parameter-setting"
    root.mkdir()
    subprocess.run(["git", "init", "-b", REVIEW_BRANCH, str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "remote", "add", "origin", REMOTE], check=True)
    derived = root / "output" / INSTRUMENT / _dotted(TABLE_PARAMETER) / DERIVED_ACTIVITY
    parameter_dir = derived / _dotted(TABLE_PARAMETER)
    parameter_dir.mkdir(parents=True)
    (parameter_dir / TABLE_FILE).write_bytes(ECSV_BYTES)
    ascii_handler.write_data_to_file(
        {
            "instrument": INSTRUMENT,
            "parameter": TABLE_PARAMETER,
            "parameter_version": "4.0.0",
            "schema_version": "1.0.0",
            "value": {"table": TABLE_FILE},
        },
        parameter_dir / f"{TABLE_PARAMETER}-4.0.0.json",
    )
    (derived / "nsb_plot.png").write_bytes(PNG_BYTES)
    config_dir = root / "input" / INSTRUMENT / _dotted(TABLE_PARAMETER) / DERIVED_ACTIVITY
    config_dir.mkdir(parents=True)
    ascii_handler.write_data_to_file(
        {
            "applications": [
                {"application": "simtools-submit-model-parameter-from-external"},
                {"application": "simtools-derive-nsb-rate"},
            ]
        },
        config_dir / "config.yml",
    )
    _write_scalar(root, SCALAR_ACTIVITY, "2.0.1", 120)
    return root


def test_collect_setting_results_scalar(repo_root):
    results = setting_review.collect_setting_results(repo_root, [SCALAR_ACTIVITY])
    assert len(results) == 1
    result = results[0]
    assert result["instrument"] == INSTRUMENT
    assert result["parameter"] == SCALAR
    assert result["version"] == "2.0.1"
    assert result["value"] == {"value": 120}
    assert result["data_files"] == []
    assert result["activity_id"] == SCALAR_ACTIVITY
    assert result["plots"] == []
    assert result["derived"] is False


def test_collect_setting_results_file_parameter(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])
    assert len(results) == 1
    result = results[0]
    assert result["value"] == {"table": TABLE_FILE}
    assert [path.name for path in result["data_files"]] == [TABLE_FILE]
    assert "file_size" not in result


def test_collect_setting_results_finds_plots(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])
    plots = results[0]["plots"]
    assert plots == [
        repo_root
        / "output"
        / INSTRUMENT
        / _dotted(TABLE_PARAMETER)
        / DERIVED_ACTIVITY
        / "nsb_plot.png"
    ]


def test_collect_setting_results_derived_flag(repo_root):
    derived = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])[0]
    assert derived["derived"] is True
    assert derived["applications"] == [
        "simtools-submit-model-parameter-from-external",
        "simtools-derive-nsb-rate",
    ]


def test_collect_setting_results_unknown_activity(repo_root):
    with pytest.raises(FileNotFoundError, match="No output found for activity"):
        setting_review.collect_setting_results(repo_root, ["00000000-0000-4000-8000-000000000000"])


def test_production_changes_shape(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY, SCALAR_ACTIVITY])
    assert setting_review.production_changes(results) == {
        INSTRUMENT: {
            SCALAR: {"version": "2.0.1", "activity_id": SCALAR_ACTIVITY},
            TABLE_PARAMETER: {"version": "4.0.0", "activity_id": DERIVED_ACTIVITY},
        }
    }


def test_collect_setting_results_activity_path_of_multi_record_activity(repo_root):
    activity_directory = repo_root / "output" / INSTRUMENT / "telescope" / LATER_ACTIVITY
    for parameter, version in (("telescope.position", "2.0.0"), ("telescope.optics", "1.0.0")):
        parameter_directory = activity_directory / _dotted(parameter)
        parameter_directory.mkdir(parents=True)
        ascii_handler.write_data_to_file(
            {
                "instrument": INSTRUMENT,
                "parameter": parameter,
                "parameter_version": version,
                "schema_version": "1.0.0",
                "value": {"value": 1},
            },
            parameter_directory / f"{parameter.split('.')[-1]}-{version}.json",
        )

    results = setting_review.collect_setting_results(repo_root, [LATER_ACTIVITY])

    assert sorted(result["parameter"] for result in results) == [
        "telescope.optics",
        "telescope.position",
    ]
    assert {result["activity_path"] for result in results} == {"telescope"}
    changes = setting_review.production_changes(results)
    assert changes[INSTRUMENT]["telescope.position"] == {
        "version": "2.0.0",
        "activity_id": LATER_ACTIVITY,
        "activity_path": "telescope",
    }
    assert changes[INSTRUMENT]["telescope.optics"]["activity_path"] == "telescope"


def test_production_changes_omit_activity_path_at_record_path(repo_root):
    results = setting_review.collect_setting_results(repo_root, [SCALAR_ACTIVITY])
    assert setting_review.production_changes(results)[INSTRUMENT][SCALAR] == {
        "version": "2.0.1",
        "activity_id": SCALAR_ACTIVITY,
    }


def test_production_changes_two_versions_raise(repo_root):
    _write_scalar(repo_root, LATER_ACTIVITY, "2.0.2", 121)
    results = setting_review.collect_setting_results(repo_root, [SCALAR_ACTIVITY, LATER_ACTIVITY])
    with pytest.raises(ValueError, match="Ambiguous setting"):
        setting_review.production_changes(results)


def test_review_markdown_table_row(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY, SCALAR_ACTIVITY])
    markdown = setting_review.review_markdown(results)
    assert f'| LSTN-design | {SCALAR} | 2.0.1 | `{{"value": 120}}` |  |  | set |' in markdown
    assert f"| LSTN-design | {TABLE_PARAMETER} | 4.0.0 |" in markdown
    assert "| derived |" in markdown
    assert "Derivation: simtools-submit-model-parameter-from-external -> " in markdown


def test_review_markdown_image_link(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])
    markdown = setting_review.review_markdown(results)
    assert (
        f"![nsb_plot]({WEB_BASE}/-/blob/{REVIEW_BRANCH}/output/{INSTRUMENT}/telescope/camera/night_sky/pixel_rate/"
        f"{DERIVED_ACTIVITY}/nsb_plot.png?ref_type=heads)"
    ) in markdown


def test_review_markdown_links_use_review_branch(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])
    markdown = setting_review.review_markdown(results)
    assert f"]({WEB_BASE}/-/blob/{REVIEW_BRANCH}/output/" in markdown
    assert "?ref_type=heads)" in markdown
    assert "](/output/" not in markdown


@pytest.mark.parametrize(
    ("remote", "expected"),
    [
        ("git@gitlab.example.org:group/repo.git", "https://gitlab.example.org/group/repo"),
        ("https://gitlab.example.org/group/repo.git", "https://gitlab.example.org/group/repo"),
        ("https://user@gitlab.example.org/group/repo/", "https://gitlab.example.org/group/repo"),
        ("ssh://git@gitlab.example.org/group/repo", "https://gitlab.example.org/group/repo"),
        (
            "ssh://git@gitlab.example.org:2222/group/repo.git",
            "https://gitlab.example.org/group/repo",
        ),
        ("https://gitlab.example.org:8443/group/repo.git", "https://gitlab.example.org/group/repo"),
        ("git@gitlab.example.org:group/sub/repo", "https://gitlab.example.org/group/sub/repo"),
    ],
)
def test_web_base_from_remote(remote, expected):
    assert setting_review._web_base_from_remote(remote) == expected


def test_web_base_from_remote_invalid():
    with pytest.raises(ValueError, match="Cannot convert git remote"):
        setting_review._web_base_from_remote("not-a-remote")


def test_collect_setting_results_detached_head(repo_root):
    git = ["git", "-C", str(repo_root)]
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.org"]
    subprocess.run([*git, *identity, "commit", "--allow-empty", "-m", "initial"], check=True)
    subprocess.run([*git, "checkout", "--detach"], check=True, capture_output=True)
    with pytest.raises(ValueError, match="Cannot determine the review branch"):
        setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])


def test_review_markdown_production_changes(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY, SCALAR_ACTIVITY])
    markdown = setting_review.review_markdown(results)
    block = "```yaml\n" + setting_review.production_changes_yaml(results).rstrip() + "\n```"
    assert "## Production changes" in markdown
    assert block in markdown


def test_write_review_files(repo_root, tmp_test_directory):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY, SCALAR_ACTIVITY])
    output_path = Path(tmp_test_directory) / "review"
    written = setting_review.write_review(results, output_path)

    assert written["summary"] == output_path / "REVIEW.md"
    assert written["summary"].is_file()
    assert written["changes"] == output_path / "production_changes.yml"
    assert written["changes"].is_file()
    assert set(written) == {"summary", "changes"}
    for result in results:
        assert not (result["directory"] / "REVIEW.md").exists()


def test_write_review_changes_file_loads(repo_root, tmp_test_directory):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY, SCALAR_ACTIVITY])
    written = setting_review.write_review(results, Path(tmp_test_directory) / "review")
    loaded = ascii_handler.collect_data_from_file(written["changes"])
    assert loaded == {"changes": setting_review.production_changes(results)}
    assert Path(written["changes"]).name == "production_changes.yml"


INFO_YML = """---
# header comment
model_version: "8.0.0"
changes:
  LSTN-design:
    asum_threshold:
      version: "3.0.0"
      value: 319.1
      unit: mV
    fadc_pulse_shape:
      version: "3.0.0"
      activity_id: old-id
      model_parameter_schema_version: "0.4.0"
  # comment between instruments
  LSTN-01:
    nsb_pixel_rate:
      version: "3.0.0"
      value: 1.17
      unit: GHz
"""


def _info_file(tmp_test_directory, text=INFO_YML):
    info_file = Path(tmp_test_directory) / "info.yml"
    info_file.write_text(text, encoding="utf-8")
    return info_file


def test_update_production_info(tmp_test_directory):
    info_file = _info_file(tmp_test_directory)
    changes = {
        "LSTN-design": {
            "asum_threshold": {"version": "4.0.0", "activity_id": "new-1"},
            "fadc_pulse_shape": {"version": "3.0.0", "activity_id": "old-id"},
            "min_photons": {"version": "2.0.1", "activity_id": "new-2"},
        },
        "MSTx-FlashCam": {"telescope_structure": {"version": "1.0.0", "activity_id": "new-3"}},
    }
    actions = setting_review.update_production_info(info_file, changes)

    assert actions == [
        "LSTN-design asum_threshold: updated",
        "LSTN-design fadc_pulse_shape: updated",
        "LSTN-design min_photons: added",
        "MSTx-FlashCam telescope_structure: added",
    ]
    text = info_file.read_text(encoding="utf-8")
    assert text.startswith("---\n# header comment\n")
    assert "  # comment between instruments\n" in text
    assert text.endswith("\n")
    data = yaml.safe_load(text)["changes"]
    assert data["LSTN-design"]["asum_threshold"] == {"version": "4.0.0", "activity_id": "new-1"}
    assert data["LSTN-design"]["fadc_pulse_shape"] == {"version": "3.0.0", "activity_id": "old-id"}
    assert data["LSTN-design"]["min_photons"]["activity_id"] == "new-2"
    assert "value" in data["LSTN-01"]["nsb_pixel_rate"]
    assert data["MSTx-FlashCam"]["telescope_structure"]["version"] == "1.0.0"


def test_update_production_info_idempotent(tmp_test_directory):
    info_file = _info_file(tmp_test_directory)
    changes = {"LSTN-01": {"nsb_pixel_rate": {"version": "4.0.0", "activity_id": "new-1"}}}
    setting_review.update_production_info(info_file, changes)
    first = info_file.read_text(encoding="utf-8")
    assert setting_review.update_production_info(info_file, changes) == [
        "LSTN-01 nsb_pixel_rate: unchanged"
    ]
    assert info_file.read_text(encoding="utf-8") == first


def test_update_production_info_without_changes_block(tmp_test_directory):
    info_file = _info_file(tmp_test_directory, 'model_version: "8.0.0"\n')
    with pytest.raises(ValueError, match="no block-style"):
        setting_review.update_production_info(info_file, {})
    assert info_file.read_text(encoding="utf-8") == 'model_version: "8.0.0"\n'


def test_review_markdown_data_file_is_link(repo_root):
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY])
    markdown = setting_review.review_markdown(results)
    assert (
        f"[{TABLE_FILE}]({WEB_BASE}/-/blob/{REVIEW_BRANCH}/output/{INSTRUMENT}/"
        f"telescope/camera/night_sky/pixel_rate/{DERIVED_ACTIVITY}/telescope/camera/night_sky/pixel_rate/{TABLE_FILE}"
        "?ref_type=heads)"
    ) in markdown
    assert "bytes" not in markdown
    assert "sha256" not in markdown


def _models_repo(base_directory):
    root = Path(base_directory) / "models"
    for version, used in (("6.0.0", "2.0.0"), ("7.0.0", "3.0.0"), ("7.0.1", "3.0.0")):
        table = root / "simulation-models/productions" / version / f"{INSTRUMENT}.json"
        table.parent.mkdir(parents=True)
        selection = {"telescope": {"camera": {"night_sky": {"pixel_rate": used}}}}
        table.write_text(
            json.dumps({"model_version": version, "parameters": selection}), encoding="utf-8"
        )
    (root / "simulation-models/productions/8.0.0").mkdir(parents=True)
    for version in ("2.0.0", "3.0.0"):
        file = (
            root
            / "simulation-models/model_parameters"
            / INSTRUMENT
            / "telescope/camera/night_sky/pixel_rate"
            / f"pixel_rate-{version}.json"
        )
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(
            json.dumps({"value": {"table": f"nsb_pixel_rate-{version}.ecsv"}}), encoding="utf-8"
        )
    return root


def test_add_previous_values(repo_root, tmp_test_directory):
    models = _models_repo(tmp_test_directory)
    results = setting_review.collect_setting_results(repo_root, [DERIVED_ACTIVITY, SCALAR_ACTIVITY])
    setting_review.add_previous_values(results, models, "8.0.0")

    by_parameter = {r["parameter"]: r for r in results}
    previous = by_parameter[TABLE_PARAMETER]["previous"]
    assert previous["version"] == "3.0.0"
    assert previous["model_version"] == "7.0.1"
    assert previous["value"] == {"table": "nsb_pixel_rate-3.0.0.ecsv"}
    assert by_parameter[SCALAR]["previous"] is None

    markdown = setting_review.review_markdown(results)
    assert '| `{"table": "nsb_pixel_rate-3.0.0.ecsv"}` (3.0.0) | 7.0.1 |' in markdown
    assert '| `{"value": 120}` |  |  | set |' in markdown


def test_add_previous_values_accepts_the_simulation_models_directory(tmp_test_directory):
    models = _models_repo(tmp_test_directory)
    results = [{"instrument": INSTRUMENT, "parameter": TABLE_PARAMETER, "version": "4.0.0"}]

    setting_review.add_previous_values(results, models / "simulation-models", "7.0.1")

    assert results[0]["previous"] == {
        "version": "3.0.0",
        "value": {"table": "nsb_pixel_rate-3.0.0.ecsv"},
        "model_version": "7.0.0",
    }


def test_add_previous_values_without_record_file(tmp_test_directory):
    models = _models_repo(tmp_test_directory)
    for record in (models / "simulation-models/model_parameters").rglob("*.json"):
        record.unlink()
    results = [{"instrument": INSTRUMENT, "parameter": TABLE_PARAMETER, "version": "4.0.0"}]

    setting_review.add_previous_values(results, models, "8.0.0")

    assert results[0]["previous"] is None


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ({"a": {"b": "1.0.0"}}, "1.0.0"),
        ({"a": {"b": None}}, None),
        ({"a": "1.0.0"}, None),
        ({}, None),
    ],
)
def test_selected_version(selection, expected):
    assert setting_review._selected_version(selection, "a.b") == expected


def test_table_references_of_nested_values():
    value = {"table": "a.ecsv", "shaping": {"table": "b.ecsv"}, "list": [{"table": "c.ecsv"}]}
    assert setting_review._table_references(value) == ["a.ecsv", "b.ecsv", "c.ecsv"]


INFO_KEY_WITH_COMMENT = {
    "LSTN-design": {"asum_threshold": {"version": "4.0.0", "activity_id": "n1"}}
}


def test_update_production_info_instrument_key_with_inline_comment(tmp_test_directory):
    text = INFO_YML.replace("  LSTN-design:\n", "  LSTN-design: # keep this section\n")
    info_file = _info_file(tmp_test_directory, text)

    actions = setting_review.update_production_info(info_file, INFO_KEY_WITH_COMMENT)

    assert actions == ["LSTN-design asum_threshold: updated"]
    updated = info_file.read_text(encoding="utf-8")
    assert updated.count("  LSTN-design:") == 1
    data = yaml.safe_load(updated)["changes"]["LSTN-design"]["asum_threshold"]
    assert data == {"version": "4.0.0", "activity_id": "n1"}


def test_update_production_info_flow_style_parameter(tmp_test_directory):
    text = INFO_YML.replace(
        '    asum_threshold:\n      version: "3.0.0"\n      value: 319.1\n      unit: mV\n',
        '    asum_threshold: {version: "3.0.0", value: 319.1, unit: mV}\n',
    )
    info_file = _info_file(tmp_test_directory, text)

    actions = setting_review.update_production_info(info_file, INFO_KEY_WITH_COMMENT)

    assert actions == ["LSTN-design asum_threshold: updated"]
    updated = info_file.read_text(encoding="utf-8")
    assert updated.count("asum_threshold:") == 1
    data = yaml.safe_load(updated)["changes"]["LSTN-design"]["asum_threshold"]
    assert data == {"version": "4.0.0", "activity_id": "n1"}


def test_update_production_info_writes_activity_path(tmp_test_directory):
    info_file = _info_file(tmp_test_directory)
    changes = {
        "LSTN-01": {
            "telescope.position": {
                "version": "2.0.0",
                "activity_id": "new-4",
                "activity_path": "telescope",
            }
        }
    }

    actions = setting_review.update_production_info(info_file, changes)

    assert actions == ["LSTN-01 telescope.position: added"]
    entry = yaml.safe_load(info_file.read_text(encoding="utf-8"))["changes"]["LSTN-01"]
    assert entry["telescope.position"] == {
        "version": "2.0.0",
        "activity_id": "new-4",
        "activity_path": "telescope",
    }


def test_update_production_info_replaces_activity_path(tmp_test_directory):
    info_file = _info_file(tmp_test_directory)
    setting_review.update_production_info(
        info_file,
        {
            "LSTN-01": {
                "telescope.position": {
                    "version": "2.0.0",
                    "activity_id": "new-4",
                    "activity_path": "telescope",
                }
            }
        },
    )

    actions = setting_review.update_production_info(
        info_file,
        {"LSTN-01": {"telescope.position": {"version": "2.0.1", "activity_id": "new-5"}}},
    )

    assert actions == ["LSTN-01 telescope.position: updated"]
    entry = yaml.safe_load(info_file.read_text(encoding="utf-8"))["changes"]["LSTN-01"]
    assert entry["telescope.position"] == {"version": "2.0.1", "activity_id": "new-5"}
