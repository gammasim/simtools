"""Export telescope layouts to obdeect array trigger configurations.

The layout is read from the model bundles of its telescopes and of their site (see
``simtools.model_repository.obdeect_bundles``): telescope positions, focal length, focus and
mirror offsets, and the array triggers, observation level and atmosphere of the site.
"""

import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.constants import c as speed_of_light  # pylint: disable=no-name-in-module
from astropy.table import Table
from obdeect.camera import cli as camera_cli  # pylint: disable=no-name-in-module

from simtools.utils import names

SITE_LOCATION = "array.location"
SITE_PROFILE = "conditions.atmosphere.profile"
SITE_ARRAY_TRIGGERS = "array.trigger.configuration"
TELESCOPE_POSITION = "telescope.position"
FOCAL_SURFACE = "telescope.optics.focal_surface"
PRIMARY_TYPE = "telescope.optics.primary.type"
DISH = "telescope.optics.primary.segmented.dish"
ASPHERIC_VERTEX_OFFSET = "telescope.optics.primary.aspheric.vertex_offset"
# Refractive index minus one, as a column of the atmospheric profile table.
REFRACTIVE_INDEX_COLUMN = "refractive_index"


def telescope_delay_ns(focal_length_cm, focus_offset_cm, mirror_offset_cm, light_speed_m_per_ns):
    """Return the fixed telescope delay in ns (sim_telarray telescope_delay).

    Parameters
    ----------
    focal_length_cm: float
        Nominal focal length (cm).
    focus_offset_cm: float
        Axial focus offset (cm).
    mirror_offset_cm: float
        Offset of the mirror backplane (cm).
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


def _read_bundle(bundle_dir):
    """Return the ``model.json`` document of a resolved bundle."""
    return json.loads((Path(bundle_dir) / "model.json").read_text(encoding="utf-8"))


def _value(parameters, path):
    """Return the stored value of a parameter of a bundle (``value`` of the record)."""
    return parameters[path]["value"]


def _length_in(quantity, unit):
    """Return a quantity ``{"value", "unit"}`` converted to ``unit``."""
    return float(u.Quantity(quantity["value"], quantity["unit"]).to_value(unit))


def wavefront_speed_m_per_ns(site_bundle, observation_height_m):
    """Return the speed of the light front at the observation level in m/ns.

    The refractive index (n - 1) of the site atmospheric profile is interpolated linearly in
    altitude, as ``simtools.atmosphere.atmosphere.AtmosphereProfile`` does.

    Parameters
    ----------
    site_bundle : str or Path
        Resolved site bundle (OBS-North or OBS-South).
    observation_height_m : float
        Observation level above sea level (m).

    Raises
    ------
    ValueError
        If the observation level is outside the atmospheric profile.
    """
    parameters = _read_bundle(site_bundle)["parameters"]
    table = Table.read(
        Path(site_bundle) / _value(parameters, SITE_PROFILE)["table"], format="ascii.ecsv"
    )
    altitude_km = u.Quantity(table["altitude"]).to_value(u.km)
    height_km = float(u.Quantity(observation_height_m, u.m).to_value(u.km))
    if height_km < altitude_km.min() or height_km > altitude_km.max():
        raise ValueError("Altitude out of bounds")
    n_minus_1 = np.interp(height_km, altitude_km, np.asarray(table[REFRACTIVE_INDEX_COLUMN]))
    return float(speed_of_light.to_value(u.m / u.ns) / (1.0 + n_minus_1))


def telescope_from_bundle(telescope_bundle):
    """
    Return the layout entry of a telescope read from its resolved telescope bundle.

    Parameters
    ----------
    telescope_bundle : str or Path
        Resolved telescope bundle.

    Returns
    -------
    dict
        name, x_m, y_m, z_m (ground frame, m), focal_length_cm, focus_offset_cm (axial offset,
        cm) and mirror_offset_cm (dish vertex offset, or aspheric vertex offset of dual mirrors).

    Raises
    ------
    ValueError
        If the focus offset has zenith-dependent bending terms: the fixed telescope delay would
        depend on the pointing, which the export does not support.
    """
    document = _read_bundle(telescope_bundle)
    parameters = document["parameters"]
    focus = _value(parameters, FOCAL_SURFACE)["focus_offset"]
    if not (
        math.isclose(_length_in(focus["cosine_scale"], "m"), 0.0, abs_tol=1e-12)
        and math.isclose(_length_in(focus["sine_scale"], "m"), 0.0, abs_tol=1e-12)
    ):
        raise ValueError(
            "focus_offset has zenith-dependent bending terms (cosine_scale, sine_scale); the fixed "
            "telescope delay would depend on the pointing, which the export does not support"
        )
    ground = _value(parameters, TELESCOPE_POSITION).get("ground")
    if ground is None:
        raise ValueError(f"{document['instrument']}: telescope.position has no ground coordinates")
    if _value(parameters, PRIMARY_TYPE)["selected"] == "segmented":
        mirror_offset = _value(parameters, DISH)["vertex_offset"]
    else:
        mirror_offset = _value(parameters, ASPHERIC_VERTEX_OFFSET)
    return {
        "name": document["instrument"],
        "x_m": _length_in(ground["x"], "m"),
        "y_m": _length_in(ground["y"], "m"),
        "z_m": _length_in(ground["z"], "m"),
        "focal_length_cm": _length_in(_value(parameters, FOCAL_SURFACE)["focal_length"], "cm"),
        "focus_offset_cm": _length_in(focus["axial_offset"], "cm"),
        "mirror_offset_cm": _length_in(mirror_offset, "cm"),
    }


def array_config_from_bundles(telescope_bundles, name=None):
    """
    Return the obdeect array trigger configuration of a layout read from resolved bundles.

    Parameters
    ----------
    telescope_bundles : list of tuple
        ``(telescope bundle, site bundle)`` of each telescope, in layout order. All telescopes
        must share one site.
    name : str, optional
        Name of the layout.

    Returns
    -------
    dict
        See ``export_obdeect_array_trigger``.
    """
    site_bundles = {Path(site).name: Path(site) for _, site in telescope_bundles}
    if len(site_bundles) != 1:
        raise ValueError(f"The telescopes of a layout must share one site: {sorted(site_bundles)}")
    site_bundle = next(iter(site_bundles.values()))
    site_parameters = _read_bundle(site_bundle)["parameters"]
    observation_height_m = _length_in(
        _value(site_parameters, SITE_LOCATION)["observation_level"], "m"
    )
    return export_obdeect_array_trigger(
        _value(site_parameters, SITE_ARRAY_TRIGGERS)["value"],
        [telescope_from_bundle(telescope) for telescope, _ in telescope_bundles],
        wavefront_speed_m_per_ns(site_bundle, observation_height_m),
        name=name,
    )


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
        Array trigger configuration of the site (entries with name, multiplicity, width,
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


def export_obdeect_array_trigger(
    array_triggers,
    telescopes,
    light_speed_m_per_ns,
    name=None,
    provenance=None,
):
    """Return the obdeect array trigger configuration of a telescope layout.

    Parameters
    ----------
    array_triggers: list of dict
        Array trigger configuration of the site (``array.trigger.configuration``).
    telescopes: list of dict
        Telescopes of the layout in layout order (see ``telescope_from_bundle``): name, x_m,
        y_m, z_m (ground frame, m), focal_length_cm, focus_offset_cm and mirror_offset_cm.
    light_speed_m_per_ns: float
        Speed of the light front at the observation level (m/ns).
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
        If telescope names are duplicated, trigger definitions are missing, or multiplicities
        differ between telescope types.
    """
    telescope_names = [telescope["name"] for telescope in telescopes]
    if len(set(telescope_names)) != len(telescope_names):
        raise ValueError("telescope names of the layout must be unique")
    entries = []
    for number, telescope in enumerate(telescopes, start=1):
        delay = telescope_delay_ns(
            telescope["focal_length_cm"],
            telescope["focus_offset_cm"],
            telescope["mirror_offset_cm"],
            light_speed_m_per_ns,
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
        "wavefront_speed": light_speed_m_per_ns,
        "telescopes": entries,
        "groups": trigger_groups(array_triggers, telescope_names),
    }
    if name is not None:
        config["name"] = name
    if provenance is not None:
        config["provenance"] = provenance
    return config
