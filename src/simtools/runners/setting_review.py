"""Collect parameter-setting results into a review summary and a production-info snippet."""

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from packaging.version import InvalidVersion, Version

from simtools.io import ascii_handler
from simtools.model_repository.bundle import TABLE_KEY
from simtools.model_repository.git_backend import run_git
from simtools.model_repository.repository import MODEL_ROOT

REVIEW_FILE = "REVIEW.md"
_PLOT_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg", ".gif")
_LINK_SUFFIXES = (".pdf",)
_SUBMIT_APPLICATION = "simtools-submit-model-parameter-from-external"


def collect_setting_results(repository_root, activity_ids):
    """Collect the submitted parameters of the given workflow activities.

    Parameters
    ----------
    repository_root : str or pathlib.Path
        Root of the parameter-setting repository.
    activity_ids : list of str
        Workflow activity IDs (directory names below ``output/<instrument>/<parameter>/``).

    Returns
    -------
    list of dict
        One entry per submitted parameter version, sorted by instrument and parameter.

    Raises
    ------
    FileNotFoundError
        If an activity ID has no output directory or no parameter JSON file.
    """
    root = Path(repository_root).resolve()
    web_base, ref = _repository_web_location(root)
    results = []
    for activity_id in activity_ids:
        directories = sorted((root / "output").glob(f"*/*/{activity_id}"))
        if not directories:
            raise FileNotFoundError(f"No output found for activity {activity_id} in {root}.")
        for directory in directories:
            results.extend(_collect_activity(root, directory, web_base, ref))
    return sorted(results, key=lambda r: (r["instrument"], r["parameter"], r["activity_id"]))


def _repository_web_location(root):
    """Return the web URL of the repository and the checked-out branch name.

    Links in the review point to this branch, so they work in a merge request description.

    Raises
    ------
    ValueError
        If the repository has no origin remote with a web URL or HEAD is detached.
    """
    try:
        remote = run_git(root, "remote", "get-url", "origin").decode("utf-8").strip()
        branch = run_git(root, "symbolic-ref", "--short", "HEAD").decode("utf-8").strip()
    except (subprocess.CalledProcessError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Cannot determine the review branch of {root}: check out the branch "
            "and make sure it has an 'origin' remote."
        ) from exc
    return _web_base_from_remote(remote), branch


def _web_base_from_remote(remote):
    """Convert a git remote (SSH or HTTP(S) URL) to the repository's web base URL.

    Raises
    ------
    ValueError
        If the remote URL cannot be converted.
    """
    if "://" in remote:
        parts = urlsplit(remote)
        host, path = parts.hostname, parts.path
    else:
        match = re.fullmatch(r"(?:[^@/]+@)?([^/:]+):(.+)", remote)
        host, path = match.groups() if match else (None, "")
    path = path.strip("/").removesuffix(".git")
    if not host or not path:
        raise ValueError(f"Cannot convert git remote '{remote}' to a web URL.")
    return f"https://{host}/{path}"


def _collect_activity(root, directory, web_base, ref):
    """Return the parameter entries of one activity output directory."""
    parameter = directory.parent.name
    files = sorted((directory / parameter).glob(f"{parameter}-*.json"))
    if not files:
        raise FileNotFoundError(f"No parameter JSON file in {directory / parameter}.")
    plots = sorted(p for p in directory.iterdir() if p.suffix.lower() in _PLOT_SUFFIXES)
    links = sorted(p for p in directory.iterdir() if p.suffix.lower() in _LINK_SUFFIXES)
    applications = _workflow_applications(root, directory)
    metadata = sorted((directory / parameter).glob("*.meta.yml")) + sorted(
        directory.glob("*.meta.yml")
    )
    return [
        {
            **_parameter_summary(json_file),
            "activity_id": directory.name,
            "directory": directory,
            "root": root,
            "web_base": web_base,
            "ref": ref,
            "plots": plots,
            "documents": links,
            "metadata": metadata,
            "derived": any(app != _SUBMIT_APPLICATION for app in applications),
            "applications": applications,
        }
        for json_file in files
    ]


def _workflow_applications(root, directory):
    """Return the application names of the workflow configuration (empty if not found)."""
    config_file = (
        root / "input" / directory.parent.parent.name / directory.parent.name / directory.name
    ) / "config.yml"
    if not config_file.is_file():
        return []
    config = ascii_handler.collect_data_from_file(config_file)
    return [step.get("application") for step in config.get("applications", [])]


def _parameter_summary(json_file):
    """Read the reviewable content of a model record JSON file.

    Tables referenced by the record value (``"table"`` fields) are data files next to the
    record.
    """
    data = ascii_handler.collect_data_from_file(json_file)
    return {
        "instrument": data["instrument"],
        "parameter": data["parameter"],
        "version": data["parameter_version"],
        "value": data["value"],
        "json_file": json_file,
        "data_files": [json_file.parent / name for name in _table_references(data["value"])],
    }


def _table_references(node):
    """Return the table file names referenced by a record value."""
    if isinstance(node, dict):
        return [
            item
            for key, value in node.items()
            for item in (
                [value] if key == TABLE_KEY and isinstance(value, str) else _table_references(value)
            )
        ]
    if isinstance(node, list):
        return [item for value in node for item in _table_references(value)]
    return []


def production_changes(results):
    """Build the ``changes`` entries for the production ``info.yml``.

    Parameters
    ----------
    results : list of dict
        Output of :func:`collect_setting_results`.

    Returns
    -------
    dict
        ``{instrument: {parameter: {"version": ..., "activity_id": ...}}}``

    Raises
    ------
    ValueError
        If one instrument parameter is set by more than one activity or version.
    """
    changes = {}
    for result in results:
        entry = {"version": result["version"], "activity_id": result["activity_id"]}
        previous = changes.setdefault(result["instrument"], {}).setdefault(
            result["parameter"], entry
        )
        if previous != entry:
            raise ValueError(
                f"Ambiguous setting for {result['instrument']} {result['parameter']}: "
                f"{previous} and {entry}. Select a single activity."
            )
    return changes


def production_changes_yaml(results):
    """Return the production changes as YAML text to merge into ``info.yml`` ``changes:``."""
    return yaml.safe_dump({"changes": production_changes(results)}, sort_keys=True)


def _format_value(result):
    """Return the record value; referenced tables are links to the files in the repository."""
    links = [f"[{path.name}]({_link(path, result)})" for path in result["data_files"]]
    return " ".join([f"`{_compact(result['value'])}`", *links])


def _format_previous(result):
    """Return the previous value (with its parameter version) and the previous model version."""
    previous = result.get("previous")
    if not previous:
        return "", ""
    value = f"`{_compact(previous['value'])}` ({previous['version']})"
    return value, previous["model_version"]


def _compact(value):
    """Return a record value as compact single-line JSON-like text for a table cell."""
    return json.dumps(value, sort_keys=True, separators=(", ", ": ")).replace("|", "\\|")


def _link(path, result):
    """Return an absolute GitLab link to a repository file on the review branch.

    Relative links in a merge request description resolve against the default branch,
    so the link names the review branch explicitly.
    """
    relative = Path(path).relative_to(result["root"]).as_posix()
    return f"{result['web_base']}/-/blob/{result['ref']}/{relative}?ref_type=heads"


def review_markdown(results):
    """Render values and plots for reviewers, without metadata.

    Parameters
    ----------
    results : list of dict
        Output of :func:`collect_setting_results`.

    Returns
    -------
    str
        Markdown text.
    """
    lines = [
        "# Parameter-setting review",
        "",
        (
            "| Instrument | Parameter | Version | Value | Previous value | "
            "Previous model version | Kind |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        kind = "derived" if r["derived"] else "set"
        previous_value, previous_model_version = _format_previous(r)
        lines.append(
            f"| {r['instrument']} | {r['parameter']} | {r['version']} | "
            f"{_format_value(r)} | {previous_value} | {previous_model_version} | {kind} |"
        )
    for r in results:
        lines += ["", f"## {r['instrument']} / {r['parameter']} {r['version']}", ""]
        if r["derived"]:
            chain = " -> ".join(a for a in r["applications"] if a)
            lines += [f"Derivation: {chain}", ""]
        for plot in r["plots"]:
            lines += [f"![{plot.stem}]({_link(plot, r)})", ""]
        lines += [
            "- Model parameter:",
            f"  - [{r['json_file'].name}]({_link(r['json_file'], r)})",
        ]
        lines += [f"  - [{path.name}]({_link(path, r)})" for path in r["data_files"]]
        if r["metadata"]:
            lines += ["- Metadata:"]
            lines += [f"  - [{m.name}]({_link(m, r)})" for m in r["metadata"]]
        if r["plots"] or r["documents"]:
            lines += ["- Plots and documents:"]
            lines += [f"  - [{f.name}]({_link(f, r)})" for f in r["plots"] + r["documents"]]
    lines += [
        "",
        "## Production changes",
        "",
        "```yaml",
        production_changes_yaml(results).rstrip(),
        "```",
    ]
    lines.append("")
    return "\n".join(lines)


def write_review(results, output_path):
    """Write the combined ``REVIEW.md`` summary and the production-info snippet.

    Parameters
    ----------
    results : list of dict
        Output of :func:`collect_setting_results`.
    output_path : pathlib.Path
        Directory for the combined ``REVIEW.md`` and ``production_changes.yml``.

    Returns
    -------
    dict
        Paths of the written files: ``summary`` and ``changes``.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    summary = output_path / REVIEW_FILE
    summary.write_text(review_markdown(results), encoding="utf-8")
    changes = output_path / "production_changes.yml"
    changes.write_text(production_changes_yaml(results), encoding="utf-8")
    return {"summary": summary, "changes": changes}


def _indent(line):
    """Return the indentation of a non-blank line, or None for blank lines."""
    return None if not line.strip() else len(line) - len(line.lstrip(" "))


def _block_end(lines, start, indent):
    """Return the index after the last content line of the block starting at ``start``.

    The block contains all following lines indented deeper than ``indent``; blank and
    comment-only lines directly before the next sibling are not part of it.
    """
    end = start + 1
    for i in range(start + 1, len(lines)):
        depth = _indent(lines[i])
        if depth is None or lines[i].lstrip().startswith("#"):
            continue
        if depth <= indent:
            break
        end = i + 1
    return end


def _find_key(lines, start, stop, indent, key):
    """Return the index of the ``key:`` line at the given indentation within lines[start:stop].

    The key matches regardless of what follows the colon (block mapping, flow mapping,
    scalar value or trailing comment), so existing keys are never duplicated.
    """
    prefix = " " * indent + f"{key}:"
    return next((i for i in range(start, stop) if lines[i].startswith(prefix)), None)


def _is_flow_style(line, indent, key):
    """Return True if the value of the ``key:`` line is a flow-style collection (``{...}``)."""
    value = line[len(" " * indent + f"{key}:") :].strip()
    return value.startswith(("{", "["))


def _flow_parameter_lines(line, parameter, entry):
    """Return block-style lines for a flow-style parameter entry, updated to ``entry``.

    ``value`` and ``unit`` are dropped (as for block-style entries); other keys are kept.
    """
    data = yaml.safe_load(line.strip())[parameter]
    if not isinstance(data, dict):
        raise ValueError(f"Parameter '{parameter}' in info.yml is not a mapping: {line.strip()}")
    data = {k: v for k, v in data.items() if k not in ("value", "unit")}
    data["version"] = entry["version"]
    data["activity_id"] = entry["activity_id"]
    block = yaml.safe_dump({parameter: data}, sort_keys=False, default_flow_style=False)
    return [f"    {text}" for text in block.splitlines()]


def _merge_parameter(lines, start, entry):
    """Set version and activity_id of a parameter entry; drop ``value``/``unit``."""
    end = _block_end(lines, start, 4)
    new_lines = {"version": f'      version: "{entry["version"]}"', "activity_id": None}
    new_lines["activity_id"] = f"      activity_id: {entry['activity_id']}"
    kept = []
    seen = set()
    for line in lines[start + 1 : end]:
        key = line.strip().split(":", 1)[0] if _indent(line) == 6 else None
        if key in new_lines:
            kept.append(new_lines[key])
            seen.add(key)
        elif key in ("value", "unit"):
            continue
        else:
            kept.append(line)
    kept[0:0] = [new_lines[k] for k in ("version", "activity_id") if k not in seen]
    lines[start + 1 : end] = kept


def _parameter_lines(parameter, entry):
    """Return the text lines of a new parameter entry."""
    return [
        f"    {parameter}:",
        f'      version: "{entry["version"]}"',
        f"      activity_id: {entry['activity_id']}",
    ]


def update_production_info(info_file, changes):
    """Merge production changes into the ``changes:`` block of an ``info.yml`` file.

    Only the ``changes:`` block is edited as text; comments, ordering and quoting elsewhere
    are preserved. Existing parameter entries get the new ``version`` and ``activity_id``
    (a ``value`` and ``unit`` are removed, as a source must be unique); other keys are kept.
    The result is re-read and checked before the file is written.

    Parameters
    ----------
    info_file : str or pathlib.Path
        Production ``info.yml`` file.
    changes : dict
        Output of :func:`production_changes`.

    Returns
    -------
    list of str
        One line per instrument parameter: ``added``, ``updated`` or ``unchanged``.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file has no block-style ``changes:`` entry or the edit cannot be verified.
    """
    info_file = Path(info_file)
    original = info_file.read_text(encoding="utf-8")
    before = yaml.safe_load(original).get("changes") or {}
    lines = original.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.rstrip() == "changes:")
    except StopIteration as exc:
        raise ValueError(f"{info_file} has no block-style 'changes:' entry.") from exc
    actions = [
        _update_parameter_lines(lines, start, instrument, parameter, entry, before)
        for instrument, parameters in changes.items()
        for parameter, entry in parameters.items()
    ]
    updated = "\n".join(lines) + ("\n" if original.endswith("\n") else "")
    _check_production_changes(yaml.safe_load(updated).get("changes") or {}, changes, info_file)
    if updated != original:
        info_file.write_text(updated, encoding="utf-8")
    return actions


def _update_parameter_lines(lines, start, instrument, parameter, entry, before):
    """Add or update one instrument parameter in the ``changes:`` block (edits ``lines``).

    Returns the action text: ``added``, ``updated`` or ``unchanged``.
    """
    end = _block_end(lines, start, 0)
    instrument_line = _find_key(lines, start + 1, end, 2, instrument)
    if instrument_line is None:
        lines[end:end] = [f"  {instrument}:", *_parameter_lines(parameter, entry)]
        return f"{instrument} {parameter}: added"
    if _is_flow_style(lines[instrument_line], 2, instrument):
        raise ValueError(f"Instrument '{instrument}' in info.yml must use block style.")
    instrument_end = _block_end(lines, instrument_line, 2)
    parameter_line = _find_key(lines, instrument_line + 1, instrument_end, 4, parameter)
    if parameter_line is None:
        lines[instrument_end:instrument_end] = _parameter_lines(parameter, entry)
        return f"{instrument} {parameter}: added"
    current = before.get(instrument, {}).get(parameter, {})
    if (
        str(current.get("version")) == entry["version"]
        and str(current.get("activity_id")) == entry["activity_id"]
        and "value" not in current
    ):
        return f"{instrument} {parameter}: unchanged"
    if _is_flow_style(lines[parameter_line], 4, parameter):
        lines[parameter_line : parameter_line + 1] = _flow_parameter_lines(
            lines[parameter_line], parameter, entry
        )
    else:
        _merge_parameter(lines, parameter_line, entry)
    return f"{instrument} {parameter}: updated"


def _check_production_changes(written, changes, info_file):
    """Raise ValueError if the re-read ``changes`` do not match the requested entries."""
    for instrument, parameters in changes.items():
        for parameter, entry in parameters.items():
            written_entry = written.get(instrument, {}).get(parameter, {})
            if (
                str(written_entry.get("version")) != entry["version"]
                or str(written_entry.get("activity_id")) != entry["activity_id"]
                or "value" in written_entry
            ):
                raise ValueError(
                    f"Could not update {instrument} {parameter} in {info_file}; file unchanged."
                )


def add_previous_values(results, simulation_models_path, model_version):
    """Add the value of the previous parameter version and its model version to the results.

    The previous entry is taken from the newest production older than ``model_version`` whose
    production table of the instrument selects a different version of the parameter path.
    Results without such a production (first submission) get ``previous`` set to None.

    Parameters
    ----------
    results : list of dict
        Output of :func:`collect_setting_results`; modified in place.
    simulation_models_path : str or pathlib.Path
        Path to the simulation models repository (containing ``simulation-models/``).
    model_version : str
        Model version of the production that is being prepared.
    """
    productions = _model_directory(simulation_models_path) / "productions"
    older = sorted(
        (d.name for d in productions.iterdir() if d.is_dir() and _is_older(d.name, model_version)),
        key=Version,
        reverse=True,
    )
    for result in results:
        result["previous"] = None
        for version in older:
            table = productions / version / f"{result['instrument']}.json"
            if not table.is_file():
                continue
            used = _selected_version(
                ascii_handler.collect_data_from_file(table).get("parameters", {}),
                result["parameter"],
            )
            if used is None or used == result["version"]:
                continue
            result["previous"] = _previous_entry(
                simulation_models_path, result, used, model_version=version
            )
            break


def _selected_version(selection, parameter):
    """Return the version a production-table selection gives a dotted parameter path."""
    node = selection
    for segment in parameter.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(segment)
    return node if isinstance(node, str) else None


def _model_directory(simulation_models_path):
    """Return the ``simulation-models`` directory of a model repository checkout."""
    path = Path(simulation_models_path)
    return path if path.name == MODEL_ROOT else path / MODEL_ROOT


def _is_older(version, model_version):
    """Return True for a valid semantic version older than model_version."""
    try:
        return Version(version) < Version(model_version)
    except InvalidVersion:
        return False


def _previous_entry(simulation_models_path, result, parameter_version, model_version):
    """Read the previous parameter version from the model parameter repository."""
    segments = result["parameter"].split(".")
    file = (
        _model_directory(simulation_models_path).joinpath(
            "model_parameters", result["instrument"], *segments
        )
        / f"{segments[-1]}-{parameter_version}.json"
    )
    if not file.is_file():
        return None
    data = ascii_handler.collect_data_from_file(file)
    return {
        "version": parameter_version,
        "value": data["value"],
        "model_version": model_version,
    }
