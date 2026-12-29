"""Load and resolve a private science-test review selection."""

from pathlib import Path

from simtools.science_tests.definitions import VALID_NAME, load_yaml, validate_config

_SELECTION_KEYS = ("telescopes", "calibration_devices", "sites", "layouts")
_COMPUTING_FOLDER = "computing"


def _load_review_selection(path, release_sites, entities, layouts_by_site):
    """Load selection YAML and resolve labels against release-provided mappings.

    ``release_sites`` maps release site keys to definitions with a ``site_label``.
    ``entities`` maps ``telescopes`` and ``calibration_devices`` to exact names;
    ``layouts_by_site`` maps site labels to exact layout names. Missing files mean
    that the release has no review selection and return ``None``.
    """
    path = Path(path)
    if not path.is_file():
        return None
    selection = load_yaml(path)
    validate_config(selection, "review.schema.yml")
    return _resolve_selection(selection, release_sites, entities, layouts_by_site)


def _resolve_selection(selection, release_sites, entities, layouts_by_site):
    _validate_path_components(selection)
    _validate_element_folders(selection)

    site_keys = {
        definition.get("site_label", key): key for key, definition in release_sites.items()
    }
    selected_sites = selection["sites"]
    unknown_sites = [site for site in selected_sites if site not in site_keys]
    if unknown_sites:
        raise ValueError(f"Unknown review sites {unknown_sites}; available: {sorted(site_keys)}")

    resolved = dict(selection)
    resolved["site_keys"] = [site_keys[site] for site in selected_sites]
    for key in ("telescopes", "calibration_devices"):
        resolved[key] = _resolve_exact(selection[key], entities.get(key, ()), key)

    resolved_layouts = []
    for layout in selection["layouts"]:
        site, name = layout["site"], layout["name"]
        if site not in selected_sites:
            raise ValueError(f"Layout {name!r} belongs to unselected site {site!r}.")
        available = layouts_by_site.get(site, ())
        if name not in available:
            raise ValueError(
                f"Unknown layout {name!r} for site {site!r}; available: {list(available)}"
            )
        resolved_layouts.append({"site": site, "site_key": site_keys[site], "name": name})
    resolved["layouts"] = resolved_layouts
    return resolved


def _resolve_exact(requested, available, kind):
    available = list(available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(f"Unknown {kind} {unknown}; available: {available}")
    return list(requested)


def _validate_path_components(selection):
    for key in _SELECTION_KEYS:
        values = selection[key]
        if key == "layouts":
            values = [part for item in values for part in (item["site"], item["name"])]
        for value in values:
            if not VALID_NAME.fullmatch(value):
                raise ValueError(f"Unsafe path component in review selection {key}: {value!r}")


def _validate_element_folders(selection):
    """Element folders share the output root with site folders and the computing page."""
    reserved = {*selection["sites"], _COMPUTING_FOLDER}
    for name in selection["telescopes"] + selection["calibration_devices"]:
        if name in reserved:
            raise ValueError(
                f"Element name {name!r} clashes with a review site or computing folder; "
                "rename the element or the site label in the review selection."
            )
    both = sorted(set(selection["telescopes"]) & set(selection["calibration_devices"]))
    if both:
        raise ValueError(
            f"Names {both} are listed in both telescopes and calibration_devices; "
            "each element folder must appear once. Keep each name in one list."
        )


def load_selection(bundle, path):
    """Match explicitly grouped instruments without pooling their measurements."""
    suites = bundle.suites
    names = {name for suite in suites.values() for name in suite.get("camera_telescopes", [])}
    layouts = {
        suite.get("site_label", key): [suite["array_layout_name"]] for key, suite in suites.items()
    }
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing science review selection: {path}")
    config = load_yaml(path)
    validate_config(config, "review.schema.yml")
    associations = config.get("associations", {})
    selected = set(config["telescopes"]) | set(config["calibration_devices"])
    for name, members in associations.items():
        if name not in selected or not set(members) <= names or name in members:
            raise ValueError(f"Invalid review association for {name}: {members}")
    entities = {
        "telescopes": names | associations.keys(),
        "calibration_devices": config["calibration_devices"],
    }
    return _resolve_selection(config, suites, entities, layouts)
