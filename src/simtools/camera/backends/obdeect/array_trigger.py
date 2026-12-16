"""Export telescope layouts to obdeect array trigger configurations."""

import math

import astropy.units as u
from obdeect.camera import cli as camera_cli

from simtools.atmosphere.atmosphere import air_light_speed
from simtools.utils import names


def telescope_delay_ns(focal_length_cm, focus_offset_cm, mirror_offset_cm, light_speed_m_per_ns):
    """Return the fixed telescope delay in ns (sim_telarray telescope_delay).

    Parameters
    ----------
    focal_length_cm: float
        Nominal focal length (model parameter focal_length, cm).
    focus_offset_cm: float
        Distance of the focus from the camera (model parameter focus_offset, first element, cm).
    mirror_offset_cm: float
        Offset of the mirror backplane (model parameter mirror_offset, cm).
    light_speed_m_per_ns: float
        Speed of the light front at the observation level (m/ns).

    Returns
    -------
    float
        -(focal_length + focus_offset + mirror_offset) / c_air in ns.
    """
    path_m = (float(focal_length_cm) + float(focus_offset_cm) + float(mirror_offset_cm)) * u.cm.to(
        u.m
    )
    return -path_m / light_speed_m_per_ns


def _telescope_types(telescope_names):
    """Map telescope type (for example LSTN) to the 1-based ids of its telescopes in order."""
    types = {}
    for number, name in enumerate(telescope_names, start=1):
        types.setdefault(names.get_array_element_type_from_name(name), []).append(number)
    return types


def _array_trigger(array_triggers, telescope_type, count):
    """Return the array trigger definition of a telescope type (sim_telarray writer suffixes)."""
    suffix = "_single_telescope" if count == 1 else "_array"
    wanted = telescope_type + suffix
    for trigger in array_triggers:
        if trigger["name"] == wanted:
            return trigger
    raise ValueError(f"no array trigger named '{wanted}' for telescope type '{telescope_type}'")


def _width_ns(trigger):
    """Coincidence window of an array trigger in ns."""
    width = trigger["width"]
    return float(width["value"]) * u.Unit(width["unit"]).to("ns")


def _min_separation_m(trigger):
    """Minimum separation of an array trigger in m, or None when not set."""
    separation = trigger["min_separation"]
    if separation.get("value") is None or separation.get("unit") is None:
        return None
    return float(separation["value"]) * u.Unit(separation["unit"]).to("m")


def _is_hard_stereo(trigger):
    return bool(trigger.get("hard_stereo", {}).get("value"))


def _group(telescopes, multiplicity, window, hard_stereo, min_separation):
    return {
        "telescopes": list(telescopes),
        "multiplicity": multiplicity,
        "window": window,
        "hard_stereo": hard_stereo,
        "min_separation": 0.0 if min_separation is None else min_separation,
    }


def trigger_groups(array_triggers, telescope_names):
    """Translate layout coincidences to groups using the sim_telarray reference convention.

    The common multiplicity restriction applies to this translation of the simulation model,
    rather than defining a restriction on obdeect's native array trigger configuration.

    Parameters
    ----------
    array_triggers: list of dict
        Value of the array_triggers model parameter (entries with name, multiplicity, width,
        min_separation and hard_stereo).
    telescope_names: list of str
        Telescope names of the layout in layout order (ids 1, 2, ... in this order).

    Returns
    -------
    list of dict
        Groups with telescopes (ids), multiplicity, window (ns), hard_stereo and
        min_separation (m, 0 when not set).

    Raises
    ------
    ValueError
        If the telescope types use different multiplicities, or a type has no array trigger.
    """
    types = _telescope_types(telescope_names)
    definitions = []
    for telescope_type, ids in types.items():
        trigger = _array_trigger(array_triggers, telescope_type, len(ids))
        definitions.append((telescope_type, ids, trigger))
    multiplicities = {trigger["multiplicity"]["value"] for _, _, trigger in definitions}
    if len(multiplicities) > 1:
        raise ValueError(
            f"array trigger multiplicities differ between telescope types "
            f"({sorted(multiplicities)}); sim_telarray's array_triggers.dat uses one "
            "multiplicity for all trigger lines"
        )
    multiplicity = multiplicities.pop() if multiplicities else 1

    groups = []
    plain = {}  # (window, min separation) -> ids of the non-hard-stereo telescopes
    plain_ids = []
    for _, ids, trigger in definitions:
        width = _width_ns(trigger)
        separation = _min_separation_m(trigger)
        if _is_hard_stereo(trigger):
            groups.append(_group(ids, multiplicity, width, True, separation))
        else:
            plain.setdefault((width, separation), []).extend(ids)
            plain_ids.extend(ids)
    if len(plain) > 1:
        groups.extend(
            _group(ids, multiplicity, width, False, separation)
            for (width, separation), ids in plain.items()
        )
    if plain_ids:
        separations = [separation for (_, separation), _ in plain.items() if separation is not None]
        groups.append(
            _group(
                sorted(plain_ids),
                multiplicity,
                min(width for (width, _), _ in plain.items()),
                False,
                min(separations) if separations else None,
            )
        )
    return groups


def _check_focus_offset(focus_offset):
    """Return the focus offset (first element) and reject zenith-dependent bending terms."""
    values = list(focus_offset)
    if len(values) > 2 and any(not math.isclose(float(v), 0.0, abs_tol=1e-12) for v in values[2:4]):
        raise ValueError(
            "focus_offset has zenith-dependent bending terms (elements 2 and 3); the fixed "
            "telescope delay would depend on the pointing, which the export does not support"
        )
    return float(values[0])


def export_obdeect_array_trigger(
    array_triggers,
    telescopes,
    observation_height_m,
    atmosphere_profile,
    name=None,
    provenance=None,
):
    """Return the obdeect array trigger configuration of a telescope layout.

    Parameters
    ----------
    array_triggers: list of dict
        Value of the array_triggers model parameter of the site.
    telescopes: list of dict
        Telescopes of the layout in layout order. Each entry has name, x_m, y_m, z_m (ground
        frame, m), focal_length_cm (focal_length, cm), focus_offset_cm (focus_offset, first
        element, cm) and mirror_offset_cm (mirror_offset, cm). A zero-bending focus offset is
        required (see ``_check_focus_offset``).
    observation_height_m: float
        Observation level in m (corsika_observation_level).
    atmosphere_profile : AtmosphereProfile
        Atmospheric profile used to calculate the wavefront speed.
    name: str, optional
        Name of the layout.
    provenance: dict, optional
        Free-form provenance written to the configuration.

    Returns
    -------
    dict
        Configuration with schema, schema_version, wavefront_speed (m/ns), telescopes (ids,
        positions, names and delays), and groups.

    Raises
    ------
    ValueError
        If telescope names are duplicated, trigger definitions are missing, multiplicities
        differ between telescope types, or focus offsets have zenith-dependent bending.
    """
    telescope_names = [telescope["name"] for telescope in telescopes]
    if len(set(telescope_names)) != len(telescope_names):
        raise ValueError("telescope names of the layout must be unique")
    light_speed = air_light_speed(observation_height_m, atmosphere_profile)
    entries = []
    for number, telescope in enumerate(telescopes, start=1):
        delay = telescope_delay_ns(
            telescope["focal_length_cm"],
            _check_focus_offset(telescope["focus_offset_cm"]),
            telescope["mirror_offset_cm"],
            light_speed,
        )
        entries.append(
            {
                "telescope": number,
                "name": telescope["name"],
                "x": float(telescope["x_m"]),
                "y": float(telescope["y_m"]),
                "z": float(telescope["z_m"]),
                "delay": delay,
            }
        )
    schema_version = getattr(camera_cli, "ARRAY_SCHEMA_VERSION", None)
    if schema_version is None:
        raise RuntimeError(
            "The installed obdeect camera package does not expose its array schema version"
        )
    config = {
        "schema": camera_cli.ARRAY_SCHEMA,
        "schema_version": schema_version,
        "wavefront_speed": light_speed,
        "telescopes": entries,
        "groups": trigger_groups(array_triggers, telescope_names),
    }
    if name is not None:
        config["name"] = name
    if provenance is not None:
        config["provenance"] = provenance
    return config
