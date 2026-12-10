"""Nominal optical geometry derived from telescope model data."""

import math
from dataclasses import dataclass, field

import astropy.units as u
import numpy as np

from simtools.model.mirrors import is_dual_mirror, shape_code

SHAPES = {0: "circle", 1: "hexagon_flat_x", 2: "square", 3: "hexagon_flat_y"}

STRUCTURE_FRAME = "primary_mirror_frame"

CIRCLE_CORNERS = 48

#: Number of polynomial coefficients of an aspheric or focal surface.
POLYNOMIAL_COEFFICIENTS = 20

DISH_PATH = "telescope.optics.primary.segmented.dish"
PRIMARY_VERTEX_OFFSET_PATH = "telescope.optics.primary.aspheric.vertex_offset"
PRIMARY_SURFACE_PATH = "telescope.optics.primary.aspheric.surface"
PRIMARY_DIAMETER_PATH = "telescope.optics.primary.aspheric.diameter"
PRIMARY_HOLE_DIAMETER_PATH = "telescope.optics.primary.aspheric.hole_diameter"
SECONDARY_SURFACE_PATH = "telescope.optics.secondary.surface"
SECONDARY_DIAMETER_PATH = "telescope.optics.secondary.diameter"
SECONDARY_HOLE_DIAMETER_PATH = "telescope.optics.secondary.hole_diameter"
SECONDARY_BAFFLE_PATH = "telescope.optics.secondary.baffle"
SECONDARY_SHADOW_PATH = "telescope.optics.secondary.shadow"
FOCAL_SURFACE_PATH = "telescope.optics.focal_surface"
CAMERA_BODY_DIAMETER_PATH = "telescope.camera.body.diameter"
CAMERA_BODY_DEPTH_PATH = "telescope.camera.body.depth"
CAMERA_BODY_SHAPE_PATH = "telescope.camera.body.shape"
STRUCTURE_PATH = "telescope.optics.obscuration.structure.geometry"

#: Placement corrections of the segmented dish (none in the model: zero).
NO_PLACEMENT_CORRECTION = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Element:
    """Element of the telescope in its frame, with positions in metres.

    A cylinder has two points (the end points of its axis) and a diameter. A polygon is
    given by its corners (a mirror aperture, a camera plate, or the corners of a
    structure element whose convex hull is drawn). A wire is drawn as its polylines.
    """

    name: str
    group: str
    points: np.ndarray
    diameter: float = 0.0
    kind: str = "polygon"  # "polygon", or "wire": polylines, separated by rows of nan.
    side_only: bool = False  # Drawn in the side view only (e.g. a profile).
    top_only: bool = False  # Drawn in the sky view only (e.g. an axisymmetric ring).

    @property
    def is_cylinder(self):
        """Whether the element is a cylinder."""
        return self.diameter > 0.0 and len(self.points) == 2


@dataclass
class TelescopeGeometry:
    """Elements to draw: mirrors, camera housing and telescope structure."""

    name: str
    mirrors: list = field(default_factory=list)
    camera: list = field(default_factory=list)
    structure: list = field(default_factory=list)


def _in_metres(value, unit):
    """Return a length (or a list of lengths with one unit per value) in metres."""
    if isinstance(unit, list):
        return np.array(
            [u.Quantity(v, un).to_value(u.m) for v, un in zip(value, unit, strict=True)]
        )
    return u.Quantity(value, unit).to_value(u.m)


def _metres(column):
    """Column (of a table with units) as an array in metres."""
    return u.Quantity(column).to_value(u.m)


def length(model, path, field_name=None, default=None):
    """Return a length of a model parameter in metres, or ``default`` if the path is absent."""
    if not model.has(path):
        return default
    return model.quantity(path, field_name).to_value(u.m)


def overall_offset(model):
    """Return the overall optics offset of a telescope in metres (zero if not defined)."""
    if model.has(DISH_PATH):
        return model.quantity(DISH_PATH, "vertex_offset").to_value(u.m)
    return length(model, PRIMARY_VERTEX_OFFSET_PATH, default=0.0)


def _aperture_corners(shape, half_width):
    """Corners (n, 2) of an aperture in its (u, v) frame; hexagon flats at +-half_width."""
    h = half_width
    if shape == "circle":
        angles = np.linspace(0.0, 2 * np.pi, CIRCLE_CORNERS, endpoint=False)
        return h * np.column_stack([np.cos(angles), np.sin(angles)])
    if shape == "square":
        return np.array([(h, h), (-h, h), (-h, -h), (h, -h)])
    r = 2 * h / math.sqrt(3)  # Distance of a hexagon corner from its centre.
    if shape == "hexagon_flat_x":
        return np.array([(0, r), (h, r / 2), (h, -r / 2), (0, -r), (-h, -r / 2), (-h, r / 2)])
    if shape == "hexagon_flat_y":
        return np.array([(r, 0), (r / 2, h), (-r / 2, h), (-r, 0), (-r / 2, -h), (r / 2, -h)])
    raise ValueError(f"unsupported aperture shape {shape}")


def _plane_corners(centre, normal, tangent, shape, half_width):
    """Corners (n, 3) of an aperture in the plane through centre (frame as in obdeect)."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    u_axis = np.asarray(tangent, dtype=float)
    u_axis = u_axis - np.dot(u_axis, n) * n
    u_axis = u_axis / np.linalg.norm(u_axis)
    v_axis = np.cross(n, u_axis)
    local = _aperture_corners(shape, half_width)
    return np.asarray(centre, dtype=float) + local[:, :1] * u_axis + local[:, 1:] * v_axis


def _nominal_placement(x, y, z_file, focal, dish, parabolic, opt):
    """Nominal height and inclination of a mirror on the dish (sim_telarray's placement)."""
    radius = math.hypot(x, y)
    if z_file:
        height = abs(z_file)
    elif parabolic:
        height = radius**2 / (4 * dish)
    else:
        if radius > dish:
            raise ValueError("a mirror lies outside the dish sphere")
        height = dish - math.sqrt(dish * dish - radius * radius)
    distance = math.hypot(focal - height, radius) * (1 + opt[2] + opt[1] * radius**2 / focal**2)
    z = z_file if z_file > 0 else focal - math.sqrt(distance * distance - radius * radius)
    inclination = 0.5 * math.asin(radius / distance) * (1 + opt[0] * radius**2 / focal**2)
    return z, inclination


def _mirror_facets(model, mirror_table, focal, overall):
    """Facets of a segmented dish: the mirror list at its nominal positions."""
    dish = length(model, DISH_PATH, "shape_length", 0.0) or focal
    parabolic = model.value(DISH_PATH)["shape"] == "parabolic"
    opt = NO_PLACEMENT_CORRECTION
    x_all = _metres(mirror_table["mirror_x"])
    y_all = _metres(mirror_table["mirror_y"])
    z_all = _metres(mirror_table["mirror_z"]) if "mirror_z" in mirror_table.colnames else 0.0
    z_all = np.broadcast_to(z_all, x_all.shape)
    diameter_all = _metres(mirror_table["mirror_diameter"])
    facets = []
    for i, (x, y, z_file, diameter, code) in enumerate(
        zip(x_all, y_all, z_all, diameter_all, mirror_table["shape_code"], strict=True)
    ):
        shape = SHAPES[int(code)]
        z, inclination = _nominal_placement(x, y, z_file, focal, dish, parabolic, opt)
        phi = math.atan2(y, x)
        c, s = math.cos(phi), math.sin(phi)
        ci, si = math.cos(inclination), math.sin(inclination)
        normal = [-c * si, -s * si, ci]
        tangent = [c * c * ci + s * s, c * s * ci - c * s, c * si]
        facets.append(
            Element(
                name=f"mirror-{i:03d}",
                group="mirror",
                points=_plane_corners([x, y, z - overall], normal, tangent, shape, 0.5 * diameter),
            )
        )
    return facets


def asphere_coefficients(surface):
    """Coefficients (m) and radial scale (m) of a normalised even polynomial surface.

    The sag is z(r) = sum_i c_i (r / scale)^(2 i), with c_i = p_i * reference radius, as in
    obdeect and sim_config.c.

    Parameters
    ----------
    surface : dict
        Surface node with the keys ``coefficients`` (p0 to p19) and ``reference_radius``.

    Returns
    -------
    tuple[list[float], float]
        Coefficients in metres and the reference radius in metres.
    """
    scale = _in_metres(surface["reference_radius"]["value"], surface["reference_radius"]["unit"])
    coefficients = surface["coefficients"]
    return [
        float(coefficients[f"p{index}"]["value"]) * scale
        for index in range(POLYNOMIAL_COEFFICIENTS)
    ], scale


def _secondary_coefficients(primary_surface, secondary_surface):
    """Secondary coefficients in the telescope frame, as in obdeect and sim_telarray.

    sim_telarray rotates the secondary frame by pi about y: the vertex changes sign if it
    lies below the primary's, and the polynomial terms always change sign.
    """
    primary, _ = asphere_coefficients(primary_surface)
    coefficients, scale = asphere_coefficients(secondary_surface)
    if coefficients[0] < primary[0]:
        coefficients[0] = -coefficients[0]
    coefficients[1:] = [-c for c in coefficients[1:]]
    return coefficients, scale


def _sag(coefficients, scale, radius):
    """Sag z(r) of an asphere in metres, at radii in metres (vertex included)."""
    q = (np.asarray(radius, dtype=float) / scale) ** 2
    return sum(c * q**i for i, c in enumerate(coefficients))


def _dual_mirror_apertures(model, overall):
    """Dual-mirror surfaces: rim discs, sag profiles and holes, in the telescope frame.

    The rim of each mirror is a disc at the sag height of its rim; its profile is drawn in
    the side view, where the curvature shows.
    """
    apertures = []
    surfaces = (
        ("primary", PRIMARY_SURFACE_PATH, PRIMARY_DIAMETER_PATH, PRIMARY_HOLE_DIAMETER_PATH),
        (
            "secondary",
            SECONDARY_SURFACE_PATH,
            SECONDARY_DIAMETER_PATH,
            SECONDARY_HOLE_DIAMETER_PATH,
        ),
    )
    for name, surface_path, diameter_path, hole_path in surfaces:
        if name == "secondary":
            coefficients, scale = _secondary_coefficients(
                model.value(PRIMARY_SURFACE_PATH), model.value(SECONDARY_SURFACE_PATH)
            )
        else:
            coefficients, scale = asphere_coefficients(model.value(surface_path))
        outer = 0.5 * length(model, diameter_path)
        hole = 0.5 * (length(model, hole_path, default=0.0) or 0.0)
        radii = np.linspace(hole, outer, 40)
        profile = []
        for theta in (0.0, np.pi):
            profile.append(
                np.column_stack(
                    [
                        radii * np.cos(theta),
                        radii * np.sin(theta),
                        _sag(coefficients, scale, radii) - overall,
                    ]
                )
            )
            profile.append(np.full((1, 3), np.nan))
        apertures.append(
            Element(
                name=name,
                group="mirror",
                points=_plane_corners(
                    [0.0, 0.0, _sag(coefficients, scale, outer) - overall],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    "circle",
                    outer,
                ),
            )
        )
        apertures.append(
            Element(
                name=f"{name}-profile",
                group="mirror",
                points=np.vstack(profile),
                kind="wire",
                side_only=True,
            )
        )
        if hole > 0.0:
            apertures.append(
                Element(
                    name=f"{name}-hole",
                    group="mirror_hole",
                    points=_plane_corners(
                        [0.0, 0.0, _sag(coefficients, scale, hole) - overall],
                        [0.0, 0.0, 1.0],
                        [1.0, 0.0, 0.0],
                        "circle",
                        hole,
                    ),
                )
            )
    return apertures


def _circle(z, radius):
    """Circle (48 points) of a given radius in the plane at height z."""
    return _plane_corners([0.0, 0.0, z], [0, 0, 1], [1, 0, 0], "circle", radius)


def _secondary_baffle(model, overall):
    """Secondary baffle (open cone wall) as a wire: its rings and generators.

    The baffle is given by its start and end positions (z1, z2), radii (R1, R2) and wall
    thickness; a zero end radius means R2 = R1.
    """
    if not model.has(SECONDARY_BAFFLE_PATH):
        return []
    if not model.value(SECONDARY_BAFFLE_PATH)["enabled"]:
        return []
    z1, z2, r1, thickness, r2 = (
        length(model, SECONDARY_BAFFLE_PATH, name)
        for name in ("start", "end", "start_radius", "wall_thickness", "end_radius")
    )
    if r1 <= 0.0:
        return []
    r2 = r2 or r1
    if z2 < z1:
        z1, z2 = z2, z1
        r1, r2 = r2, r1
    z1, z2 = z1 - overall, z2 - overall
    rings = []
    for radii in ((r1, r2), (r1 - thickness, r2 - thickness)):
        for z, radius in zip((z1, z2), radii, strict=True):
            rings.append(_circle(z, radius))
            rings.append(np.full((1, 3), np.nan))
    panels = []
    for side in (-1.0, 1.0):
        panels.append(
            Element(
                name="secondary-baffle",
                group="secondary",
                points=np.array(
                    [
                        [side * r1, 0.0, z1],
                        [side * r2, 0.0, z2],
                        [side * (r2 - thickness), 0.0, z2],
                        [side * (r1 - thickness), 0.0, z1],
                    ]
                ),
                side_only=True,
            )
        )
    return [
        Element(
            name="secondary-baffle",
            group="secondary",
            points=np.vstack(rings),
            kind="wire",
            top_only=True,
        ),
        *panels,
    ]


def _secondary_shadow(model, overall):
    """Secondary shadow plate (as in obdeect): a disc that stops the light before the mirror.

    A negative shadow diameter means that the shadow has the diameter of the secondary mirror.
    A non-positive offset places the plate at the sag of the secondary mirror.
    """
    if not model.has(SECONDARY_SHADOW_PATH):
        return []
    coefficients, scale = _secondary_coefficients(
        model.value(PRIMARY_SURFACE_PATH), model.value(SECONDARY_SURFACE_PATH)
    )
    diameter = length(model, SECONDARY_SHADOW_PATH, "diameter")
    if diameter < 0:
        diameter = length(model, SECONDARY_DIAMETER_PATH)
    if diameter <= 0:
        return []
    offset = length(model, SECONDARY_SHADOW_PATH, "offset")
    if offset <= 0:  # Concave secondary: the plate at its rim, otherwise at its vertex.
        offset = _sag(coefficients, scale, 0.5 * diameter)
        if coefficients[1] >= 0:
            offset = coefficients[0]
    else:
        offset -= overall
    return [
        Element(name="secondary-shadow", group="secondary", points=_circle(offset, 0.5 * diameter))
    ]


def _camera_housing(model, front, dual):
    """Camera body: the front plate, and the back plate of its depth."""
    diameter = length(model, CAMERA_BODY_DIAMETER_PATH, default=0.0)
    if not diameter:
        return []
    body_shape = model.value(CAMERA_BODY_SHAPE_PATH)
    rotation = body_shape["rotation"]["value"] if "rotation" in body_shape else 0.0
    shape = SHAPES[shape_code(body_shape["type"], rotation)]
    depth = length(model, CAMERA_BODY_DEPTH_PATH, default=0.0) or 0.0
    # The body extends from the front plate towards the mirrors for dual-mirror
    # telescopes (sim_telarray's camera body), and away from them otherwise.
    heights = [front - depth, front] if dual and depth > 0 else [front, front + depth]
    heights = sorted(set(heights))
    corners = [
        _plane_corners([0.0, 0.0, z], [0, 0, 1], [1, 0, 0], shape, 0.5 * diameter) for z in heights
    ]
    return [Element(name="camera-housing", group="camera", points=np.vstack(corners))]


def _structure_elements(table, overall):
    """Telescope structure (table in the primary mirror frame, metres) as elements."""
    frame = table.meta.get("coordinate_frame")
    if frame != STRUCTURE_FRAME:
        raise ValueError(f"telescope_structure has coordinate_frame {frame}, not {STRUCTURE_FRAME}")
    corners = sum(1 for c in table.colnames if c[0] == "x" and c[1:].isdigit())
    coordinates = {
        f"{axis}{i}": _metres(table[f"{axis}{i}"]) for i in range(1, corners + 1) for axis in "xyz"
    }
    diameters = _metres(table["diameter"]) if "diameter" in table.colnames else None
    elements = []
    for index, row in enumerate(table):
        points = []
        for i in range(1, corners + 1):
            x = coordinates[f"x{i}"][index]
            if not np.isnan(x):
                points.append(
                    [x, coordinates[f"y{i}"][index], coordinates[f"z{i}"][index] - overall]
                )
        group = str(row["group"]) if "group" in table.colnames else "structure"
        diameter = float(diameters[index]) if diameters is not None else 0.0
        elements.append(
            Element(
                name=str(row["id"]),
                group=group,
                points=np.array(points),
                diameter=0.0 if np.isnan(diameter) else diameter,
            )
        )
    return elements


def telescope_geometry(tel_model):
    """Nominal geometry of a telescope model, for plotting.

    Parameters
    ----------
    tel_model: TelescopeModel
        Telescope model.

    Returns
    -------
    TelescopeGeometry
        Mirrors (facets, or the apertures of a dual-mirror telescope), camera housing,
        and telescope structure (empty if the model has none).
    """
    overall = overall_offset(tel_model)
    dual = is_dual_mirror(tel_model)
    if dual:
        mirrors = _dual_mirror_apertures(tel_model, overall)
        primary_surface = tel_model.value(FOCAL_SURFACE_PATH)["shape"]
        front = asphere_coefficients(primary_surface)[0][0] - overall
    else:
        focal = tel_model.quantity(FOCAL_SURFACE_PATH, "focal_length").to_value(u.m)
        mirrors = _mirror_facets(tel_model, tel_model.mirrors.mirror_table, focal, overall)
        front = focal - overall
    structure = []
    if dual:
        structure += _secondary_baffle(tel_model, overall)
        structure += _secondary_shadow(tel_model, overall)
    if tel_model.has(STRUCTURE_PATH):
        structure += _structure_elements(tel_model.table(STRUCTURE_PATH), overall)
    return TelescopeGeometry(
        name=tel_model.name,
        mirrors=mirrors,
        camera=_camera_housing(tel_model, front, dual),
        structure=structure,
    )
