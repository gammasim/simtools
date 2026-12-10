import pytest

from simtools.reporting.docs_production_summary import (
    collect_production_descriptions,
    write_production_summary_markdown,
)


class _ReleaseInfoSource:
    """Model source with release records (stands in for the repository manifest)."""

    def __init__(self, releases):
        self._releases = releases

    def model_versions(self):
        return sorted(self._releases, key=lambda version: tuple(map(int, version.split("."))))

    def release_info(self, model_version):
        description = self._releases[model_version]
        return None if description is None else {"description": description}


def test_collect_production_descriptions_orders_versions_and_reads_descriptions():
    source = _ReleaseInfoSource({"7.0.0": "Prod7", "6.0.0": "Prod6 | dark", "8.0.0": None})

    assert collect_production_descriptions(source) == [
        ("6.0.0", "Prod6 | dark"),
        ("7.0.0", "Prod7"),
        ("8.0.0", ""),
    ]


def test_write_production_summary_markdown_writes_table(tmp_test_directory):
    output_file = tmp_test_directory / "productions.md"
    source = _ReleaseInfoSource({"6.0.0": "Prod6 | dark", "7.0.0": "Prod7"})

    write_production_summary_markdown(output_file=output_file, model_reader=source)

    text = output_file.read_text(encoding="utf-8")
    assert "| [7.0.0](7.0.0/index.md) | Prod7 |" in text
    assert "| [6.0.0](6.0.0/index.md) | Prod6 \\| dark |" in text
    assert text.index("7.0.0/index") < text.index("6.0.0/index")


def test_write_production_summary_sorts_semantic_versions(tmp_test_directory):
    output_file = tmp_test_directory / "productions.md"
    source = _ReleaseInfoSource({"6.10.0": "a", "6.2.0": "b"})

    write_production_summary_markdown(output_file=output_file, model_reader=source)

    lines = output_file.read_text(encoding="utf-8").splitlines()
    toctree = [line for line in lines if line.endswith("/index")]
    assert toctree == ["6.10.0/index", "6.2.0/index"]


def test_write_production_summary_requires_output_file(model_repository):
    with pytest.raises(ValueError, match="An output file is required"):
        write_production_summary_markdown(model_reader=model_repository)
