"""Compare generated sim_telarray array and telescope configurations."""

import re
from difflib import unified_diff
from pathlib import Path

_MAX_DIFF_LINES = 80


def _configuration_files(output_root):
    """Return array and telescope configuration files below an output root."""
    files = {path.relative_to(output_root): path for path in output_root.rglob("*.cfg")}
    arrays = []
    telescopes = set()
    for path in files.values():
        lines = path.read_text(encoding="utf-8").splitlines()
        if "% ARRAY CONFIGURATION FILE" in lines:
            arrays.append(path)
        elif path.name != "InvalidTelescope.cfg" and "% TELESCOPE CONFIGURATION FILE" in lines:
            telescopes.add(path)

    if len(arrays) != 1:
        raise ValueError(
            f"Expected one array configuration below {output_root}, found {len(arrays)}"
        )
    if not telescopes:
        raise ValueError(f"No telescope configurations found below {output_root}")

    array = arrays[0]
    includes = re.findall(
        r"^\s*#\s*include\s+<([^>]+\.cfg)>", array.read_text(encoding="utf-8"), re.M
    )
    for name in includes:
        if array.parent / name not in files.values():
            raise ValueError(f"Missing telescope configuration {name} referenced by {array}")
    return files


def _diff_file(relative_path, base_path, head_path):
    """Return a bounded markdown diff for one changed configuration."""
    base_lines = base_path.read_text(encoding="utf-8").splitlines() if base_path else []
    head_lines = head_path.read_text(encoding="utf-8").splitlines() if head_path else []
    diff_lines = list(
        unified_diff(
            base_lines,
            head_lines,
            fromfile=f"base/{relative_path}",
            tofile=f"head/{relative_path}",
            lineterm="",
        )
    )
    truncated = len(diff_lines) > _MAX_DIFF_LINES
    diff_lines = diff_lines[:_MAX_DIFF_LINES]
    if truncated:
        diff_lines.append(f"... diff truncated after {_MAX_DIFF_LINES} lines ...")
    if not diff_lines:
        return [f"### `{relative_path}`", "", "File presence or line endings differ.", ""]
    return [f"### `{relative_path}`", "", "```diff", *diff_lines, "```", ""]


def compare_configs(base, head):
    """Compare array and telescope configuration files for one generated case.

    Parameters
    ----------
    base : Path
        Output root containing the baseline case.
    head : Path
        Output root containing the candidate case.

    Returns
    -------
    list[str]
        Markdown lines describing changed, added, or removed configurations.
        The list is empty when all configuration paths and contents match.

    Raises
    ------
    ValueError
        If either output root does not contain one array configuration and at least
        one telescope configuration.
    """
    base = Path(base)
    head = Path(head)
    base_files = _configuration_files(base)
    head_files = _configuration_files(head)
    markdown = []

    for relative_path in sorted(base_files.keys() | head_files.keys()):
        base_path = base_files.get(relative_path)
        head_path = head_files.get(relative_path)
        if base_path is not None and head_path is not None:
            if base_path.read_bytes() == head_path.read_bytes():
                continue
        markdown.extend(_diff_file(relative_path, base_path, head_path))

    return markdown
