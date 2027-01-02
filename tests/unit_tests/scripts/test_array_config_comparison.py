"""Check the comparison of generated sim_telarray configuration files."""

from pathlib import Path

import pytest
from integration_tests.array_config_comparison import compare_configs

ARRAY = (
    "% ARRAY CONFIGURATION FILE\n"
    "   site_config_variant = {variant}\n"
    "{meta}"
    "# include <CTAO-LSTN-01.cfg>\n"
    "#endif{trailing}\n\n"
)
TELESCOPE = "% TELESCOPE CONFIGURATION FILE\nvalue = {value}\n"


def _write_case(root, meta, variant="", trailing="", value="1"):
    root.mkdir(parents=True)
    (root / "array.cfg").write_text(
        ARRAY.format(variant=variant, meta=meta, trailing=trailing), encoding="utf-8"
    )
    (root / "CTAO-LSTN-01.cfg").write_text(TELESCOPE.format(value=value), encoding="utf-8")


def test_compare_configs_ignores_whitespace_and_metaparameter_order(tmp_test_directory):
    base = Path(tmp_test_directory) / "base"
    head = Path(tmp_test_directory) / "head"
    _write_case(
        base,
        "   metaparam global set b = 2\n   metaparam global set a = 1\n",
        variant=" ",
        trailing=" ",
    )
    _write_case(head, "   metaparam global set a = 1\n   metaparam global set b = 2\n")

    assert compare_configs(base, head) == []


def test_compare_configs_reports_changed_metaparameter_value(tmp_test_directory):
    base = Path(tmp_test_directory) / "base"
    head = Path(tmp_test_directory) / "head"
    _write_case(base, "   metaparam global set a = 1\n")
    _write_case(head, "   metaparam global set a = 2\n")

    report = "\n".join(compare_configs(base, head))
    assert "-   metaparam global set a = 1" in report
    assert "+   metaparam global set a = 2" in report


def test_compare_configs_reports_changed_telescope_file(tmp_test_directory):
    base = Path(tmp_test_directory) / "base"
    head = Path(tmp_test_directory) / "head"
    _write_case(base, "", value="1")
    _write_case(head, "", value="2")

    assert "CTAO-LSTN-01.cfg" in "\n".join(compare_configs(base, head))


def test_compare_configs_requires_array_configuration(tmp_test_directory):
    base = Path(tmp_test_directory) / "base"
    base.mkdir()
    with pytest.raises(ValueError, match="Expected one array configuration"):
        compare_configs(base, base)
