"""Compare star images without a traced window, with a flat and with a spherical window."""

import copy
import logging
import tempfile
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table
from obdeect.ray_tracing import (  # pylint: disable=no-name-in-module
    DETECTED,
    optical_model_from_bundle,
)

from simtools.data_model import model_schema
from simtools.model.mirrors import is_dual_mirror
from simtools.model.model_utils import initialize_simulation_models
from simtools.model.telescope_geometry import DISH_PATH
from simtools.model_repository.obdeect_bundles import write_telescope_bundles
from simtools.ray_tracing.window_study_analysis import measure_image
from simtools.ray_tracing.window_study_geometry import camera_edge_angle, panel_ray_angle_range
from simtools.visualization.camera_window_plots import plot_comparison, plot_image_pairs

logger = logging.getLogger(__name__)

# Allowed margin when comparing ray angles with the range the mirror panels deliver.
ANGLE_TOLERANCE_DEG = 1.0

FILTER_PATH = "telescope.camera.window.filter.transmission"
WINDOW_MODEL_PATH = "telescope.camera.window.model"
WINDOW_GEOMETRY_PATH = "telescope.camera.window.traced.geometry"
WINDOW_PATHS = (
    WINDOW_GEOMETRY_PATH,
    "telescope.camera.window.traced.refractive_index",
    "telescope.camera.window.traced.internal_transmittance",
)


def _reference_filter(telescope, wavelength_nm):
    """Return the measured normal-incidence filter transmission."""
    if not telescope.has(FILTER_PATH):
        raise ValueError(f"A measured filter table ({FILTER_PATH}) is required for the reference")
    table = telescope.table(FILTER_PATH)
    if "incidence_angle" in table.colnames:
        raise ValueError("Angular filter transmission tables are not supported by this study")
    if not {"wavelength", "transmission"}.issubset(table.colnames):
        raise ValueError(f"{FILTER_PATH} requires wavelength and transmission columns")
    wave = u.Quantity(table["wavelength"], copy=False).to_value(u.nm)
    transmission = np.asarray(table["transmission"], dtype=float)
    if len(wave) < 2 or not np.all(np.diff(wave) > 0) or not np.all(np.isfinite(transmission)):
        raise ValueError(f"{FILTER_PATH} needs a finite, strictly increasing wavelength table")
    if np.any((transmission < 0) | (transmission > 1)):
        raise ValueError(f"{FILTER_PATH} transmission must be between zero and one")
    if not wave[0] <= wavelength_nm <= wave[-1]:
        raise ValueError(f"Study wavelength is outside the {FILTER_PATH} wavelength range")
    return float(np.interp(wavelength_nm, wave, transmission))


def _window_geometries(telescope):
    """Return the spherical and the flat window geometry of the study.

    The ring between aperture and outer diameter is transparent: a flat ring for the dome. The
    flat window has the same thickness, diameters and flange plane.
    """
    for path in WINDOW_PATHS:
        if not telescope.has(path):
            raise ValueError(f"The telescope model requires {path}")
    spherical = copy.deepcopy(telescope.value(WINDOW_GEOMETRY_PATH))
    if spherical.get("shape") != "sphere":
        raise ValueError("The camera-window comparison requires spherical input geometry")
    spherical["opaque_rim"] = False
    spherical["flat_rim"] = True
    flat = {
        key: value
        for key, value in spherical.items()
        if key not in ("radius_of_curvature", "flat_rim")
    }
    flat["shape"] = "flat"
    for geometry in (spherical, flat):
        model_schema.validate_value(WINDOW_GEOMETRY_PATH, geometry)
    return spherical, flat


def _window_bundle(bundle, selected, geometry, directory):
    """Write a copy of a telescope bundle with a window selection (and geometry)."""
    variant = copy.copy(bundle)
    variant.set_value(WINDOW_MODEL_PATH, {"selected": selected})
    if geometry is not None:
        variant.set_value(WINDOW_GEOMETRY_PATH, geometry)
    return variant.write(directory)


def _compile_models(telescope, zenith_deg, instrument_seed):
    """Compile the three paired models without modifying the telescope model.

    The reference does not trace the window (the filter selection); the measured filter applies.
    The flat and spherical windows are traced with the same thickness, flange plane and
    material tables; the filter is not applied.
    """
    spherical, flat = _window_geometries(telescope)
    options = {
        "configuration_seed": instrument_seed,
        "propagation_group_index": 1.0,
        "zenith_deg": zenith_deg,
    }
    cases = {
        "reference": ("filter", None),
        "flat": ("traced", flat),
        "spherical": ("traced", spherical),
    }
    with tempfile.TemporaryDirectory(prefix="simtools-camera-window-") as temporary:
        directory = Path(temporary)
        _, site_bundle = write_telescope_bundles(
            telescope.model_version, telescope.name, directory / "model", model=telescope
        )
        instrument = telescope.bundles["instrument"]
        models = {
            name: optical_model_from_bundle(
                _window_bundle(instrument, selected, geometry, directory / name),
                site_bundle,
                **options,
            )
            for name, (selected, geometry) in cases.items()
        }
    for name in ("flat", "spherical"):
        if models[name].document["sampling"] != models["reference"].document["sampling"]:
            raise ValueError(f"Reference and {name} models do not have the same sampling domain")
    return models


def _offsets(edge_deg, step_deg):
    """Return a scan including both zero and the exact camera edge."""
    if not np.isfinite(step_deg) or step_deg <= 0 or not np.isfinite(edge_deg) or edge_deg <= 0:
        raise ValueError("Camera edge and offset step must be positive finite angles")
    offsets = np.arange(0.0, edge_deg, step_deg)
    return np.append(offsets, edge_deg)


def _window_transmission(trace):
    """Calculate window-only transmission weighted by light arriving at the window."""
    incoming = trace["window_incident_weight"]
    transmission = trace["window_transmission"]
    hits = np.isfinite(incoming)
    if not hits.any() or incoming[hits].sum() <= 0:
        return float("nan"), int(hits.sum())
    if not np.all(np.isfinite(transmission[hits])):
        raise ValueError("Window transmission is undefined for rays interrupted inside the window")
    return float(np.dot(incoming[hits], transmission[hits]) / incoming[hits].sum()), int(hits.sum())


def _trace_offset(models, offset_deg, azimuth_deg, count, seed, wavelength, rotation_deg=0.0):
    """Trace the same star photons through all cases; positions are rotated to camera axes."""
    angle = np.deg2rad(azimuth_deg - rotation_deg + 180.0)
    theta = np.deg2rad(offset_deg)
    direction = (np.sin(theta) * np.cos(angle), np.sin(theta) * np.sin(angle), np.cos(theta))
    photons = models["reference"].star_photons(
        count, seed=seed, towards_source=direction, wavelength_nm=wavelength
    )
    results = {}
    for name, model in models.items():
        outputs = ["status", "position_m", "weight", "direction"]
        if name != "reference":
            outputs += ["window_incident_weight", "window_transmission"]
        results[name] = model.trace(photons, seed=seed, apply_responses=True, outputs=outputs)
    rotation = np.deg2rad(rotation_deg)
    for result in results.values():
        positions = result["position_m"]
        x, y = positions[:, 0].copy(), positions[:, 1].copy()
        positions[:, 0] = x * np.cos(rotation) - y * np.sin(rotation)
        positions[:, 1] = x * np.sin(rotation) + y * np.cos(rotation)
    return results


def _ray_angles(result):
    """Angles in degrees between the detected rays and the optical axis (before any window)."""
    detected = (result["status"] == DETECTED) & (result["weight"] > 0.0)
    return np.degrees(np.arccos(np.clip(np.abs(result["direction"][detected, 2]), 0.0, 1.0)))


def _angle_check(angles, offset_deg, panel_range):
    """Compare observed ray angles with the range the mirror panels allow."""
    if angles.size == 0:
        return float("nan"), float("nan"), False
    low = max(panel_range[0] - offset_deg - ANGLE_TOLERANCE_DEG, 0.0)
    high = panel_range[1] + offset_deg + ANGLE_TOLERANCE_DEG
    return (
        float(angles.min()),
        float(angles.max()),
        bool(angles.min() >= low and angles.max() <= high),
    )


def run_window_study(context):
    """Trace paired star images and write measurements and a comparison figure."""
    args = context.args
    telescope, _, _ = initialize_simulation_models(
        label="evaluate_camera_window_optics",
        site=args["site"],
        telescope_name=args["telescope"],
        model_version=args["model_version"],
        context=context,
    )
    evaluate_window_study(telescope, args, context.paths.get_output_directory())


def _scan(models, offsets, settings):
    """Trace and measure the paired images at each offset."""
    records = {name: [] for name in models}
    image_samples = []
    image_indices = {0, len(offsets) // 2, len(offsets) - 1}
    for index, offset in enumerate(offsets):
        results = _trace_offset(
            models,
            offset,
            settings["azimuth"],
            settings["count"],
            settings["seed"],
            settings["wavelength"],
            settings["rotation"],
        )
        angle_min, angle_max, angle_ok = _angle_check(
            _ray_angles(results["reference"]), float(offset), settings["panel_angles"]
        )
        if not angle_ok:
            logger.warning(
                f"Offset {offset:g} deg: ray angles {angle_min:.2f}-{angle_max:.2f} deg lie "
                f"outside the mirror-panel range {settings['panel_angles']} deg"
            )
        detected = {name: result["status"] == DETECTED for name, result in results.items()}
        factors = {"reference": settings["filter"], "flat": 1.0, "spherical": 1.0}
        if index in image_indices:
            image_samples.append(
                (
                    float(offset),
                    results["flat"]["position_m"][detected["flat"]],
                    results["flat"]["weight"][detected["flat"]],
                    results["spherical"]["position_m"][detected["spherical"]],
                    results["spherical"]["weight"][detected["spherical"]],
                    settings["focus"],
                )
            )
        transmissions = {}
        for name in ("flat", "spherical"):
            transmissions[name] = _window_transmission(results[name])
        transmissions["reference"] = (
            settings["filter"] if np.isfinite(transmissions["spherical"][0]) else float("nan"),
            transmissions["spherical"][1],
        )
        for name, result in results.items():
            mask = detected[name]
            measured = measure_image(
                result["position_m"][mask],
                result["weight"][mask] * factors[name],
                models["reference"].sampling_area_m2,
                settings["count"],
                settings["focus"],
            )
            measured.update(
                offset_deg=float(offset),
                window_transmission=transmissions[name][0],
                window_hits=transmissions[name][1],
                ray_angle_min_deg=angle_min,
                ray_angle_max_deg=angle_max,
                ray_angle_within_panel_range=angle_ok,
                case=name,
            )
            records[name].append(measured)
    _add_differences(records, settings["filter"])
    return records, image_samples


def _add_differences(records, filter_transmission):
    """Add centroid shifts, D80 differences and transmission ratios to each row."""
    for rows in zip(*records.values(), strict=True):
        by_case = {row["case"]: row for row in rows}
        for row in rows:
            for other in ("flat", "reference"):
                suffix = f"_vs_{other}"
                row[f"centroid_shift_x{suffix}_deg"] = (
                    row["centroid_x_deg"] - by_case[other]["centroid_x_deg"]
                )
                row[f"centroid_shift_y{suffix}_deg"] = (
                    row["centroid_y_deg"] - by_case[other]["centroid_y_deg"]
                )
                row[f"d80_difference{suffix}_deg"] = row["d80_deg"] - by_case[other]["d80_deg"]
            row["transmission_ratio_vs_reference"] = (
                row["window_transmission"] / filter_transmission
                if filter_transmission > 0
                else float("nan")
            )


def centroid_summary(records, focal_length_m):
    """Return the centroid shifts between the cases for each offset.

    Columns hold the camera-axis x and y shifts, in degrees and in focal-plane
    millimetres, of: flat minus no window, spherical minus no window, spherical minus flat.
    """
    pairs = (
        ("flat", "reference", "flat_minus_no_window"),
        ("spherical", "reference", "spherical_minus_no_window"),
        ("spherical", "flat", "spherical_minus_flat"),
    )
    mm_per_deg = focal_length_m * 1000.0 * np.pi / 180.0
    summary = Table({"offset_deg": [row["offset_deg"] for row in records["reference"]] * u.deg})
    for axis in ("x", "y"):
        for case, other, label in pairs:
            shift = np.array(
                [
                    a[f"centroid_{axis}_deg"] - b[f"centroid_{axis}_deg"]
                    for a, b in zip(records[case], records[other], strict=True)
                ]
            )
            summary[f"centroid_{axis}_shift_{label}_deg"] = shift * u.deg
            summary[f"centroid_{axis}_shift_{label}_mm"] = shift * mm_per_deg * u.mm
    return summary


def evaluate_window_study(telescope, args, destination):
    """Evaluate one telescope model and write the study products."""
    count = int(args["number_of_photons"])
    wavelength = float(args["wavelength_nm"])
    azimuth = float(args["camera_azimuth_deg"])
    if count < 1 or wavelength <= 0 or not np.isfinite(wavelength) or not np.isfinite(azimuth):
        raise ValueError("Photon count and wavelength must be positive; azimuth must be finite")
    zenith = u.Quantity(args["zenith_angle"]).to_value(u.deg)
    step = u.Quantity(args["offset_step"]).to_value(u.deg)
    offsets = _offsets(camera_edge_angle(telescope.camera, azimuth), step)
    filter_transmission = _reference_filter(telescope, wavelength)
    if is_dual_mirror(telescope):
        raise ValueError("Camera-window study currently supports single-mirror telescopes only")
    focus_m = telescope.camera.focal_length * 0.01
    camera_rotation = np.rad2deg(telescope.camera.pixels.get("rotate_angle", 0.0)) + 90.0
    models = _compile_models(telescope, zenith, int(args["instrument_seed"]))
    panel_angles = panel_ray_angle_range(
        telescope.mirrors.mirror_table,
        focus_m,
        telescope.value(DISH_PATH)["shape"] == "parabolic",
    )
    settings = {
        "azimuth": azimuth,
        "count": count,
        "seed": int(args["simulation_seed"]),
        "wavelength": wavelength,
        "rotation": camera_rotation,
        "filter": filter_transmission,
        "focus": focus_m,
        "panel_angles": panel_angles,
    }
    records, image_samples = _scan(models, offsets, settings)
    table = Table(rows=[row for rows in records.values() for row in rows])
    for name in table.colnames:
        if name.endswith("_deg"):
            table[name].unit = u.deg
        elif name.endswith("_m2"):
            table[name].unit = u.m**2
        elif name.endswith("_m"):
            table[name].unit = u.m
    table.meta.update(
        wavelength_nm=wavelength,
        zenith_deg=zenith,
        camera_azimuth_deg=azimuth,
        camera_rotation_deg=camera_rotation,
        telescope=telescope.name,
        model_version=telescope.model_version,
        photons=count,
        instrument_seed=int(args["instrument_seed"]),
        simulation_seed=int(args["simulation_seed"]),
        opaque_rim=False,
        flat_rim=True,
        source="star at infinity",
        angular_conversion="focal-plane displacement / effective focal length",
        reference_filter_version=telescope.parameter_version(FILTER_PATH),
        window_parameter_versions={
            path: telescope.parameter_version(path) for path in WINDOW_PATHS
        },
        reference_model_sha256=models["reference"].sha256,
        flat_model_sha256=models["flat"].sha256,
        spherical_model_sha256=models["spherical"].sha256,
        panel_ray_angle_range_deg=list(panel_angles),
        panel_ray_angle_tolerance_deg=ANGLE_TOLERANCE_DEG,
        flat_window="flat plate, same thickness and flange plane as the spherical window",
        camera_edge_deg=float(offsets[-1]),
        camera_edge_method="radial intersection with enabled pixel footprints",
        focal_length_m=focus_m,
    )
    destination = Path(destination)
    table.write(destination / "camera_window_optics.ecsv", format="ascii.ecsv", overwrite=True)
    summary = centroid_summary(records, focus_m)
    summary.meta.update(table.meta)
    summary.write(
        destination / "camera_window_centroid_summary.ecsv", format="ascii.ecsv", overwrite=True
    )
    logger.info(
        "Centroid shifts (camera x, deg):\n%s",
        "\n".join(
            summary[
                [
                    "offset_deg",
                    "centroid_x_shift_flat_minus_no_window_deg",
                    "centroid_x_shift_spherical_minus_no_window_deg",
                    "centroid_x_shift_spherical_minus_flat_deg",
                ]
            ].pformat(max_lines=-1, max_width=-1)
        ),
    )
    columns = {
        name: {key: [row[key] for row in rows] for key in rows[0]} for name, rows in records.items()
    }
    plot_comparison(offsets, columns, destination / "camera_window_optics.png", wavelength)
    plot_image_pairs(image_samples, destination / "camera_window_images.png", wavelength)
