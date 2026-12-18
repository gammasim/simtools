"""Generate markdown summaries for production descriptions."""

from pathlib import Path

from packaging.version import Version

from simtools.reporting import model_listing as ml


def collect_production_descriptions(model_reader):
    """Collect production versions and descriptions from the model repository.

    Parameters
    ----------
    model_reader : ModelRepository
        Model repository providing the production versions and their release records.

    Returns
    -------
    list[tuple]
        List with ``(model_version, description)`` pairs, oldest version first.
    """
    return [
        (
            version,
            str(ml.model_update_info(model_reader, version).get("description", "")).strip(),
        )
        for version in model_reader.model_versions()
    ]


def write_production_summary_markdown(output_file=None, model_reader=None):
    """Write a markdown table with production versions and short descriptions.

    Parameters
    ----------
    output_file : str or Path
        Markdown file to write.
    model_reader : ModelRepository
        Model repository providing the production versions and their release records.
    """
    if output_file is None:
        raise ValueError("An output file is required.")

    descriptions = sorted(
        collect_production_descriptions(model_reader),
        key=lambda item: Version(item[0]),
        reverse=True,
    )
    lines = [
        "<!-- simtools: keep-index -->",
        "# Productions",
        "",
        "Production versions define sets of model parameters used in simulations.",
        "Select a version to browse its array and simulation reports.",
        "",
        "| Production version | Description |",
        "| --- | --- |",
    ]

    for model_version, description in descriptions:
        escaped_description = description.replace("|", "\\|")
        lines.append(f"| [{model_version}]({model_version}/index.md) | {escaped_description} |")

    lines.extend(["", "```{toctree}", ":hidden:", ":maxdepth: 1", ""])
    lines.extend(f"{model_version}/index" for model_version, _ in descriptions)
    lines.extend(["```", ""])

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
