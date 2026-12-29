"""Tests for scoped gamma and equivalence review rendering."""

import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from simtools.visualization.review_gamma import render
from simtools.visualization.review_records import ReviewSection, ReviewSide


def _section(path, kind="site", name="North", layout=None):
    return ReviewSection(
        entity_kind=kind,
        entity_name=name,
        site="North",
        test_id="gamma",
        candidate=ReviewSide("candidate", True, (path,)),
        reference=ReviewSide("reference", True),
        mode="equivalence",
        qualification_role="required",
        runner_status="underpowered",
        layout=layout,
    )


def test_equivalence_keeps_site_and_telescope_scopes_separate(tmp_test_directory):
    root = Path(tmp_test_directory)
    path = root / "science-comparison.json"
    result = {
        "value": 0.01,
        "lower": -0.01,
        "upper": 0.03,
        "margin": 0.04,
        "verdict": "UNDERPOWERED",
        "method": "unpaired_difference",
    }
    path.write_text(
        json.dumps(
            {
                "comparisons": {
                    "North": {
                        "trigger_probability/0.1TeV/1TeV/20deg/31deg/100x1": result,
                        "nsb_bias_rate/MSTN-01/22": result,
                        "nsb_bias_rate/MSTN-02/22": result,
                    },
                    "South": {"trigger_probability/other": result},
                },
                "diagnostics": [],
            }
        )
    )
    site_section = _section(path)

    site = render(replace(site_section, site="north"), root / "site")
    telescope = render(_section(path, "telescope", "MSTN-01"), root / "telescope")
    assert len(site.figures) == len(telescope.figures) == 1
    assert site.figures[0].path.is_file()
    assert site.values[0].name.startswith("trigger_probability/")
    assert len(telescope.values) == 1
    assert telescope.values[0].name.startswith("nsb_bias_rate/MSTN-01/")
    assert "underpowered" in site.finding
    assert not render(_section(path, "layout", "Alpha", "Alpha"), root / "layout").figures


def test_scalar_metrics_require_exact_layout_and_whole_array(tmp_test_directory):
    root = Path(tmp_test_directory)
    path = root / "comparison_metrics.csv"
    path.write_text(
        "pair,array_layout,plot,scope,population,metric,value,valid,reason\n"
        "p,Alpha,core,whole_array,triggered,ks,0.2,True,\n"
        "p,Beta,core,whole_array,triggered,ks,0.3,True,\n"
        "p,Alpha,core_MSTN,telescope_type,triggered,ks,0.4,True,\n"
        "p,Alpha,energy,whole_array,triggered,ks,,False,empty\n"
    )
    rendered = render(_section(path, "layout", "Alpha", "Alpha"), root / "out")
    assert len(rendered.values) == 1
    assert rendered.values[0].value == pytest.approx(0.2)
    assert any("empty" in note for note in rendered.source_notes)
    assert len(rendered.figures) == 1
    assert rendered.figures[0].path.is_file()


def test_missing_comparison_is_reported(tmp_test_directory):
    root = Path(tmp_test_directory)
    rendered = render(_section(root / "science-comparison.json"), root / "out")
    assert not rendered.figures
    assert any("Cannot read" in note for note in rendered.source_notes)


def test_distribution_pages_use_indexed_layout(tmp_test_directory):
    import shutil

    from simtools.visualization.matplotlib_backend import pyplot as plt

    root = Path(tmp_test_directory)
    pdf = root / "trigger-report.pdf"
    fig, axis = plt.subplots()
    axis.plot([1, 2], [3, 4])
    buffer = BytesIO()
    fig.savefig(buffer, format="pdf")
    pdf.write_bytes(buffer.getvalue())
    assert pdf.is_file()
    plt.close(fig)
    path = root / "comparison_metrics.csv"
    path.write_text(
        "pair,array_layout,plot,scope,report_page,metric,value,valid\n"
        "A,Alpha,core,whole_array,1,ks,0.2,True\n"
        "B,Beta,other,whole_array,2,ks,0.3,True\n"
    )

    section = _section(path, "layout", "Alpha", "Alpha")
    section = replace(section, candidate=ReviewSide("candidate", True, (path, pdf)))
    result = render(section, root / "figures")
    if shutil.which("pdftoppm"):
        assert result.figures[0].path.name == "trigger-page-1.png", result.source_notes
        assert result.figures[0].path.is_file()
        assert len(result.figures) == 2
    else:
        assert "Poppler" in result.source_notes[0]


def test_atmosphere_discloses_candidate_only(tmp_test_directory):
    from simtools.visualization.review_gamma import render_atmosphere

    root = Path(tmp_test_directory)
    summary = root / "atmosphere_summary.json"
    summary.write_text('{"fallback_to_candidate": 1}')
    result = render_atmosphere(_section(summary), root / "plots")
    assert "Only the candidate" in result.source_notes[0]


def test_normalized_trigger_distance_is_separate(tmp_test_directory):
    root = Path(tmp_test_directory)
    path = root / "comparison_metrics.csv"
    path.write_text(
        "pair,array_layout,plot,scope,metric,value,normalized_value,valid\n"
        "A,Alpha,core_distance,whole_array,wasserstein,10,0.2,True\n"
    )
    result = render(_section(path, "layout", "Alpha", "Alpha"), root / "plots")
    assert len(result.figures) == 2
    assert result.values[0].value == pytest.approx(0.2)
    assert result.values[1].unit == "m"
