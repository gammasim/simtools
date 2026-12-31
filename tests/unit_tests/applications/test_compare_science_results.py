import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.table import Table

from simtools.applications import compare_science_results as application
from simtools.data_model import product_checksum
from simtools.runtime.context import Activity

CANNOT_COMPARE_EFFICIENCY_COMPONENTS_REF = "Cannot compare efficiency components: 'ref'"
CAM_EFF = "cam_eff"
COMPARE = "compare"
EQUIVALENCE = "equivalence"
FLASHER = "flasher_response"
LSTN_NORTH = "LSTN-01"
INCOMPLETE = "incomplete"
SHOWER = "shower"
UTF_8 = "utf-8"

TELESCOPE = "LSTN-01"
SUMMARY_NAME = "telescope_throughput_summary_North_za0.0deg.yml"
RESULT_FILE = "science-comparison.json"
STATUS = "status"
DIAGNOSTICS = "diagnostics"
COMPARISONS = "comparisons"


def write_result(directory, cam_eff=0.5, channels=(SHOWER, "nsb")):
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"meta": {"tel": directory.name}, CAM_EFF: {"value": cam_eff}}
    (directory / SUMMARY_NAME).write_text(yaml.safe_dump(summary), encoding=UTF_8)
    for channel in channels:
        table = Table({"wl": [300.0, 400.0], "cherenkov_detected": [1.0, 2.0]})
        table["nsb_detected"] = [1.0, 1.0]
        table.write(directory / f"x_{channel}.ecsv", format="ascii.ecsv")
    return directory


def run_main(mocker, output, **overrides):
    args = {
        "baseline_path": None,
        "candidate_path": None,
        "baseline_label": "v1",
        "candidate_label": "v2",
        "comparison_type": "telescope_throughput",
        "telescopes": [],
        "compare_by": [],
        "tolerance": [["cam_eff=0.1"]],
        "require_wavelength_tables": False,
        "saturation_fraction": 0.95,
    } | overrides
    context = mocker.Mock(args=args, activity=Activity.from_arguments(args))
    context.paths.get_output_directory.return_value = output
    mocker.patch(
        "simtools.application.definition.ApplicationDefinition.start", return_value=context
    )
    application.main()
    return json.loads((output / RESULT_FILE).read_text(encoding=UTF_8))


def test_main_compares_all_telescopes(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / COMPARE
    write_result(root / "a" / TELESCOPE)
    write_result(root / "b" / TELESCOPE, cam_eff=0.6)

    result = run_main(mocker, root, baseline_path=root / "a", candidate_path=root / "b")

    assert result[STATUS] == "complete"
    assert result[COMPARISONS][TELESCOPE]["changes"][CAM_EFF]["advisory"] is True
    sidecar = yaml.safe_load((root / "science-comparison.meta.yml").read_text(encoding=UTF_8))
    assert product_checksum.verify_sha256(
        root / RESULT_FILE, expected=sidecar["ctao"]["product"]["sha256"]
    )
    assert result[COMPARISONS][TELESCOPE]["table_diagnostics"] == [
        CANNOT_COMPARE_EFFICIENCY_COMPONENTS_REF,
        CANNOT_COMPARE_EFFICIENCY_COMPONENTS_REF,
    ]
    assert (root / "report.pdf").stat().st_size > 0


def test_main_requires_tables_when_requested(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / COMPARE
    write_result(root / "a" / TELESCOPE, channels=(SHOWER,))
    write_result(root / "b" / TELESCOPE, channels=("nsb",))

    result = run_main(
        mocker,
        root,
        baseline_path=root / "a",
        candidate_path=root / "b",
        require_wavelength_tables=True,
    )

    assert result[STATUS] == INCOMPLETE
    assert any("nsb is missing" in item for item in result[DIAGNOSTICS])


def test_main_reports_missing_telescopes_and_input_errors(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / COMPARE
    write_result(root / "a" / TELESCOPE, channels=())
    write_result(root / "b" / "MSTN-01", channels=())

    result = run_main(mocker, root, baseline_path=root / "a", candidate_path=root / "b")
    assert result[STATUS] == INCOMPLETE
    assert result[COMPARISONS][TELESCOPE][DIAGNOSTICS] == ["Missing baseline or candidate."]

    selected = run_main(
        mocker,
        root,
        baseline_path=root / "a",
        candidate_path=root / "a",
        telescopes=[TELESCOPE],
        require_wavelength_tables=True,
    )
    assert selected[DIAGNOSTICS] == [f"{TELESCOPE}: No wavelength tables found."]

    failed = run_main(mocker, root, baseline_path=root / "missing", candidate_path=root / "b")
    assert failed[STATUS] == INCOMPLETE
    assert failed[COMPARISONS] == {}
    assert np.size(failed[DIAGNOSTICS]) == 1


def test_main_compares_bias_curves(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / "bias-curves"
    curve = {
        "threshold": [10, 20, 30],
        "NSB rate (Hz)": [100.0, 50.0, 20.0],
        "NSB error (Hz)": [1.0, 1.0, 1.0],
        "Proton rate (Hz)": [10.0, 5.0, 2.0],
        "Proton error (Hz)": [1.0, 1.0, 1.0],
    }
    candidate_curve = {
        **curve,
        "NSB rate (Hz)": [90.0, 45.0, 18.0],
        "Proton rate (Hz)": [9.0, 4.5, 1.8],
    }
    for release, values in (("baseline", curve), ("candidate", candidate_curve)):
        path = root / release / TELESCOPE / "bias_curve.ecsv"
        path.parent.mkdir(parents=True)
        Table(values).write(path, format="ascii.ecsv")

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "baseline",
        candidate_path=root / "candidate",
        comparison_type="bias_curves",
        tolerance=[["NSB rate (Hz)=0.05", "Proton rate (Hz)=0.05"]],
    )

    comparison = result[COMPARISONS][TELESCOPE]
    assert result[STATUS] == "complete"
    assert comparison["changes"]["NSB rate (Hz)"]["max_relative_deviation"] == pytest.approx(0.1)
    assert comparison["changes"]["NSB rate (Hz)"]["advisory"] is True
    assert (root / "comparison" / "report.pdf").stat().st_size > 0


def test_main_reports_selected_bias_curve_missing_from_both_inputs(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / "selected-bias-curves"
    curve = Table(
        {
            "threshold": [10, 20],
            "NSB rate (Hz)": [100.0, 50.0],
            "NSB error (Hz)": [1.0, 1.0],
            "Proton rate (Hz)": [10.0, 5.0],
            "Proton error (Hz)": [1.0, 1.0],
        }
    )
    for release in ("baseline", "candidate"):
        path = root / release / TELESCOPE / "bias_curve.ecsv"
        path.parent.mkdir(parents=True)
        curve.write(path, format="ascii.ecsv")

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "baseline",
        candidate_path=root / "candidate",
        comparison_type="bias_curves",
        telescopes=[TELESCOPE, "MSTN-01"],
    )

    assert result[STATUS] == INCOMPLETE
    assert result[COMPARISONS]["MSTN-01"][DIAGNOSTICS] == [
        "Missing baseline or candidate bias curve."
    ]
    assert any(item.startswith("MSTN-01:") for item in result[DIAGNOSTICS])


def _flasher_summary(scale=1.0):
    levels = [1.0e4, 1.0e5, 1.0e6, 1.0e7]
    rows = []
    for level in levels:
        charge = level * 1.0e-2 * scale
        rows.append(
            {
                "illumination": level,
                "gain": "HG",
                "adc_sum": charge,
                "adc_sum_std": 0.1 * charge,
                "peak_adc": charge / 4.0,
                "peak_adc_std": 0.01 * charge,
                "adc_sum_noise": 1.0,
                "event_count": 50,
            }
        )
    return Table(rows=rows)


def write_flasher(root, telescope, scale=1.0):
    path = root / telescope
    path.mkdir(parents=True, exist_ok=True)
    _flasher_summary(scale).write(path / "flasher_response_summary.ecsv", format="ascii.ecsv")
    return root


def test_main_compares_flasher_response(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / FLASHER
    baseline = write_flasher(root / "baseline", LSTN_NORTH)
    candidate = write_flasher(root / "candidate", LSTN_NORTH, scale=1.02)
    write_flasher(candidate, "LSTN-02")

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=baseline,
        candidate_path=candidate,
        comparison_type=FLASHER,
    )

    assert result[STATUS] == "complete"
    assert result[DIAGNOSTICS] == []
    telescope = result[COMPARISONS][LSTN_NORTH]
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.02)
    assert result["summary"]["n_telescopes"] == 1
    assert result["summary"]["max_mean_charge_relative_difference"] == pytest.approx(0.02)
    assert result["unpaired_telescopes"] == [{"telescope": "LSTN-02", "present_in": "candidate"}]
    assert (root / "comparison" / "report.pdf").stat().st_size > 0
    sidecar = yaml.safe_load(
        (root / "comparison" / "science-comparison.meta.yml").read_text(encoding=UTF_8)
    )
    assert product_checksum.verify_sha256(
        root / "comparison" / RESULT_FILE, expected=sidecar["ctao"]["product"]["sha256"]
    )


def test_main_flasher_response_telescope_selection_and_errors(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / FLASHER
    baseline = write_flasher(root / "baseline", LSTN_NORTH)
    candidate = write_flasher(root / "candidate", LSTN_NORTH)
    write_flasher(candidate, "LSTN-02")

    selected = run_main(
        mocker,
        root / "selected",
        baseline_path=baseline,
        candidate_path=candidate,
        comparison_type=FLASHER,
        telescopes=[LSTN_NORTH],
    )
    assert selected[STATUS] == "complete"
    assert list(selected[COMPARISONS]) == [LSTN_NORTH]
    assert selected["unpaired_telescopes"] == []

    missing = run_main(
        mocker,
        root / "missing",
        baseline_path=root / "does-not-exist",
        candidate_path=candidate,
        comparison_type=FLASHER,
    )
    assert missing[STATUS] == INCOMPLETE
    assert missing[COMPARISONS] == {}
    assert any("does not exist" in item for item in missing[DIAGNOSTICS])


def test_main_compares_equivalence_samples(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / EQUIVALENCE
    root.mkdir(parents=True)
    reference = {
        "North": {"pass_test": [1.0, 1.0, 1.0, 1.0], "missing_test": [1.0, 1.0]},
        "South": {"no_margin": [1.0, 1.0, 1.0], "mismatch": [1.0, 1.0]},
    }
    candidate = {
        "North": {"pass_test": [1.001, 1.0, 0.999, 1.0], "missing_test": []},
        "South": {"no_margin": [1.5, 1.5, 1.5], "mismatch": [1.0, 1.0, 1.0]},
    }
    (root / "reference.yml").write_text(yaml.safe_dump(reference), encoding=UTF_8)
    (root / "candidate.yml").write_text(yaml.safe_dump(candidate), encoding=UTF_8)

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "reference.yml",
        candidate_path=root / "candidate.yml",
        comparison_type=EQUIVALENCE,
        tolerance=[["pass_test=0.05", "missing_test=0.05", "mismatch=0.05"]],
    )

    assert result[STATUS] == "complete"
    north = result[COMPARISONS]["North"]
    assert north["pass_test"]["verdict"] == "PASS"
    assert north["pass_test"]["margin"] == pytest.approx(0.05)
    assert north["missing_test"]["verdict"] == "MISSING"
    assert result[COMPARISONS]["South"]["no_margin"]["verdict"] == "MISSING"
    assert result[COMPARISONS]["South"]["mismatch"]["verdict"] == "MISSING"
    assert "South no_margin: no equivalence margin given." in result[DIAGNOSTICS]
    assert result["summary"]["non_pass_count"] == 6
    assert result["summary"]["sites"] == {
        "North": {"non_pass_count": 2},
        "South": {"non_pass_count": 4},
    }
    assert (root / "comparison" / "report.pdf").stat().st_size > 0


@pytest.mark.parametrize(
    ("samples", "tolerance", "diagnostic"),
    [
        ("- just a list", "test=0.05", "must map site names"),
        ("North: {test: 1.0}", "test=0.05", "must map site names"),
        ("North: {test: 0}", "test=0.05", "must map site names"),
        ("North: {}", "absent=0", "Equivalence margin for absent must be finite and positive"),
        ("{}", "absent=0", "Equivalence margin for absent must be finite and positive"),
    ],
)
def test_main_equivalence_reports_invalid_inputs(
    tmp_test_directory, mocker, samples, tolerance, diagnostic
):
    root = Path(tmp_test_directory) / EQUIVALENCE
    root.mkdir(parents=True)
    (root / "reference.yml").write_text(samples, encoding=UTF_8)
    (root / "candidate.yml").write_text(samples, encoding=UTF_8)

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "reference.yml",
        candidate_path=root / "candidate.yml",
        comparison_type=EQUIVALENCE,
        tolerance=[[tolerance]],
    )

    assert result[STATUS] == INCOMPLETE
    assert result[COMPARISONS] == {}
    assert any(diagnostic in item for item in result[DIAGNOSTICS])


def test_main_equivalence_configured_margin_absent_from_samples_is_missing(
    tmp_test_directory, mocker
):
    root = Path(tmp_test_directory) / EQUIVALENCE
    root.mkdir(parents=True)
    samples = {"North": {"pass_test": [1.0, 1.0, 1.0, 1.0]}}
    (root / "reference.yml").write_text(yaml.safe_dump(samples), encoding=UTF_8)
    (root / "candidate.yml").write_text(yaml.safe_dump(samples), encoding=UTF_8)

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "reference.yml",
        candidate_path=root / "candidate.yml",
        comparison_type=EQUIVALENCE,
        tolerance=[["pass_test=0.05", "absent_test=0.05"]],
    )

    assert result[STATUS] == "complete"
    assert result[COMPARISONS]["North"]["pass_test"]["verdict"] == "PASS"
    assert result[COMPARISONS]["North"]["absent_test"]["verdict"] == "MISSING"
    assert result["summary"]["non_pass_count"] == 1
    assert result["summary"]["sites"] == {"North": {"non_pass_count": 1}}
    assert "North absent_test: candidate or reference samples are missing." in result[DIAGNOSTICS]


def test_main_equivalence_margins_without_sites_is_incomplete(tmp_test_directory, mocker):
    root = Path(tmp_test_directory) / EQUIVALENCE
    root.mkdir(parents=True)
    (root / "reference.yml").write_text("{}\n", encoding=UTF_8)
    (root / "candidate.yml").write_text("{}\n", encoding=UTF_8)

    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "reference.yml",
        candidate_path=root / "candidate.yml",
        comparison_type=EQUIVALENCE,
        tolerance=[["pass_test=0.05"]],
    )

    assert result[STATUS] == INCOMPLETE
    assert result[COMPARISONS] == {}
    assert any("No sites" in item for item in result[DIAGNOSTICS])


@pytest.mark.parametrize("samples", ["North: {rate: 1.0}\n", "North: {rate: [null]}\n"])
def test_main_reports_malformed_sample_values(tmp_test_directory, mocker, samples):
    root = Path(tmp_test_directory) / "malformed-samples"
    root.mkdir(parents=True)
    (root / "reference.yml").write_text(samples, encoding=UTF_8)
    (root / "candidate.yml").write_text("North: {rate: [1]}\n", encoding=UTF_8)
    result = run_main(
        mocker,
        root / "comparison",
        baseline_path=root / "reference.yml",
        candidate_path=root / "candidate.yml",
        comparison_type=EQUIVALENCE,
    )
    assert result[STATUS] == INCOMPLETE
    assert "reference.yml" in result[DIAGNOSTICS][0]
    assert "North rate" in result[DIAGNOSTICS][0]


@pytest.mark.parametrize("has_baseline", [True, False])
def test_main_optics(tmp_test_directory, mocker, has_baseline):
    root = Path(tmp_test_directory) / f"optics_{has_baseline}"
    for side in ("a", "b") if has_baseline else ("b",):
        results = root / side / TELESCOPE / "results"
        results.mkdir(parents=True)
        table = Table({"off_x": [0.0], "off_y": [1.0], "psf_cm": [3.0], "eff_area": [360.0]})
        table["eff_flen"] = [2930.0]
        for column, unit in (("off_x", "deg"), ("off_y", "deg"), ("psf_cm", "cm")):
            table[column].unit = unit
        table["eff_area"].unit = "m2"
        table.write(results / "ray_tracing_x.ecsv", format="ascii.ecsv")

    result = run_main(
        mocker,
        root,
        baseline_path=root / "a",
        candidate_path=root / "b",
        comparison_type="optics",
        tolerance=[],
    )

    assert result[STATUS] == ("complete" if has_baseline else "no_reference")
    assert (root / "report.pdf").is_file()
