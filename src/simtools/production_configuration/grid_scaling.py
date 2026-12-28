"""Scaling of showers per run, energy ranges and total showers with zenith angle and energy."""

import logging

import numpy as np
from astropy import units as u

from simtools import constants

logger = logging.getLogger(__name__)


def calculate_log_energy_midpoint(energy_range_pair):
    """Return the geometric-mean energy for an energy range pair."""
    energy_min, energy_max = energy_range_pair
    if not isinstance(energy_min, u.Quantity) or not isinstance(energy_max, u.Quantity):
        raise TypeError("energy_range_pair must contain astropy Quantity values.")

    energy_min_tev = energy_min.to(u.TeV)
    energy_max_tev = energy_max.to(u.TeV)
    if energy_min_tev <= 0 * u.TeV or energy_max_tev <= 0 * u.TeV:
        raise ValueError("Energy range values must be strictly positive.")

    mean_log_energy = np.mean([np.log10(energy_min_tev.value), np.log10(energy_max_tev.value)])
    return 10**mean_log_energy * u.TeV


def calculate_scaled_showers_per_run(
    energy_range_pair, baseline_showers_per_run, showers_per_run_power_law=None
):
    """Return an energy-dependent showers per run value."""
    if baseline_showers_per_run < 1:
        raise ValueError("baseline_showers_per_run must be a positive integer.")
    if showers_per_run_power_law is None:
        return baseline_showers_per_run
    if len(showers_per_run_power_law) != 2:
        raise ValueError(
            "showers_per_run_power_law must contain exactly two values: "
            "(power_index, reference_energy)."
        )

    showers_per_run_power_index, reference_energy = showers_per_run_power_law
    midpoint_energy = calculate_log_energy_midpoint(energy_range_pair)
    scaling_factor = (midpoint_energy / reference_energy.to(midpoint_energy.unit)).to_value(
        u.dimensionless_unscaled
    ) ** showers_per_run_power_index
    scaled_showers_per_run = int(np.ceil(baseline_showers_per_run * scaling_factor))
    if scaled_showers_per_run < 1:
        raise ValueError("Scaled showers per run must be at least 1.")
    return scaled_showers_per_run


def calculate_zenith_scaled_showers_per_run(
    zenith_angle, baseline_showers_per_run, showers_per_run_scaling="fixed"
):
    """Return a zenith-angle-dependent showers per run value.

    Parameters
    ----------
    zenith_angle : astropy.units.Quantity
        Zenith angle for one simulation point.
    baseline_showers_per_run : int
        Showers-per-run value before zenith-angle scaling.
    showers_per_run_scaling : str
        Scaling mode ('fixed' or 'cosine_zenith').

    Returns
    -------
    int
        Zenith-scaled showers-per-run value.
    """
    if baseline_showers_per_run < 1:
        raise ValueError("baseline_showers_per_run must be a positive integer.")
    if showers_per_run_scaling == "fixed":
        return baseline_showers_per_run
    if showers_per_run_scaling == "cosine_zenith":
        cos_zenith = np.round(np.cos(zenith_angle.to(u.rad).value), decimals=12)
        scaled_showers_per_run = int(np.ceil(baseline_showers_per_run * cos_zenith))
        if scaled_showers_per_run < 1:
            raise ValueError("Scaled showers per run must be at least 1.")
        return scaled_showers_per_run
    raise ValueError(f"Unknown showers_per_run_scaling mode: {showers_per_run_scaling}")


def scale_energy_max_for_zenith_angle(zenith_angle, energy_range_pair, energy_max_scaling=None):
    """
    Scale energy_max with zenith angle and return an updated energy range pair.

    Parameters
    ----------
    zenith_angle : astropy.units.Quantity
        Zenith angle for one simulation point.
    energy_range_pair : tuple
        Tuple containing the minimum and maximum energy values.
    energy_max_scaling : tuple or None
        Tuple containing the scaling index and reference energy, or None.

    Returns
    -------
    tuple or None
        Updated energy range pair, or None if the scaling results in an invalid range.
    """
    if energy_max_scaling is None:
        return energy_range_pair

    energy_max_scaling_index, energy_max_scaling_reference = energy_max_scaling
    energy_min, energy_range_max = energy_range_pair
    cos_zenith = np.cos(zenith_angle.to(u.rad).value)

    if cos_zenith < 0:
        raise ValueError(
            "energy_max_scaling is only defined for zenith angles with cos(zenith) "
            ">= 0 (zenith <= 90 deg)."
        )
    if np.isclose(cos_zenith, 0.0) and energy_max_scaling_index < 0:
        raise ValueError(
            "energy_max_scaling with index < 0 is not defined for zenith angles with cos(zenith)=0."
        )

    scaling_reference = (
        energy_range_max
        if energy_max_scaling_reference is None
        else energy_max_scaling_reference.to(energy_range_max.unit)
    )
    scaled_energy_max = scaling_reference * (cos_zenith**energy_max_scaling_index)
    if scaled_energy_max <= energy_min.to(scaled_energy_max.unit):
        return None
    return energy_min, scaled_energy_max.to(energy_range_max.unit)


def clip_energy_range_from_threshold(energy_range_pair, lower_energy_threshold):
    """Clip the lower energy bound of a configured energy range."""
    if lower_energy_threshold is None:
        return energy_range_pair

    energy_min, energy_max = energy_range_pair
    lower_energy_threshold = lower_energy_threshold.to(energy_min.unit)
    if lower_energy_threshold > energy_max.to(lower_energy_threshold.unit):
        return None
    if lower_energy_threshold <= energy_min:
        return energy_range_pair
    return lower_energy_threshold, energy_max


def clip_energy_range_to_configured_bounds(energy_range_pair, configured_energy_range_pair):
    """Clip selected energy bounds to configured bounds; zero-width ranges are valid."""
    energy_min, energy_max = energy_range_pair
    configured_energy_min, configured_energy_max = configured_energy_range_pair

    selected_energy_min = max(energy_min.to(configured_energy_min.unit), configured_energy_min)
    selected_energy_max = min(energy_max.to(configured_energy_max.unit), configured_energy_max)
    if selected_energy_max < selected_energy_min.to(selected_energy_max.unit):
        return None
    return selected_energy_min, selected_energy_max


def clip_max_quantity(configured_max, lookup_max):
    """Clip a configured maximum value against an interpolated lookup value."""
    if lookup_max is None:
        return configured_max
    return min(configured_max, lookup_max.to(configured_max.unit))


def _scale_total_showers(
    total_showers,
    zenith_angle,
    total_showers_scaling,
    cos_scaling_factor=constants.ZENITH_ANGLE_SCALING_FACTOR_DEFAULT,
):
    """Return total showers adjusted for the selected scaling mode."""
    if total_showers_scaling == "fixed":
        return int(total_showers)
    if total_showers_scaling == "zenith_scaled":
        cos_zenith = np.cos(zenith_angle.to(u.rad).value)
        scaled_total_showers = total_showers * np.exp(cos_scaling_factor * (cos_zenith - 1))
        return int(np.ceil(scaled_total_showers))
    raise ValueError(f"Unknown total_showers_scaling mode: {total_showers_scaling}")


def _should_log_rounding_warning(rounding_warning_state):
    """Return whether to log a total-showers rounding warning and update its state."""
    if rounding_warning_state is None:
        return True
    if rounding_warning_state["emitted_warnings"] < rounding_warning_state["max_warnings"]:
        rounding_warning_state["emitted_warnings"] += 1
        return True
    if not rounding_warning_state.get("suppression_warning_emitted", False):
        logger.warning(
            "Reached max_total_showers_rounding_warnings=%s; further total_showers "
            "rounding warnings will be suppressed.",
            rounding_warning_state["max_warnings"],
        )
        rounding_warning_state["suppression_warning_emitted"] = True
    return False


def compute_per_point_runs(run_allocation, zenith_angle, selected_showers_per_run):
    """Compute the number of runs per point considering total-showers constraints."""
    effective_total_showers = _scale_total_showers(
        run_allocation.total_showers,
        zenith_angle,
        run_allocation.total_showers_scaling,
        cos_scaling_factor=run_allocation.zenith_angle_scaling_factor,
    )
    if effective_total_showers <= 0:
        return 0, selected_showers_per_run
    if run_allocation.max_showers_per_run is not None:
        showers_per_run_limit = min(selected_showers_per_run, run_allocation.max_showers_per_run)
        per_point_number_of_runs = int(np.ceil(effective_total_showers / showers_per_run_limit))
        selected_showers_per_run = int(np.ceil(effective_total_showers / per_point_number_of_runs))
        return per_point_number_of_runs, selected_showers_per_run
    number_of_full_runs, remainder_showers = divmod(
        effective_total_showers, selected_showers_per_run
    )
    per_point_number_of_runs = number_of_full_runs + int(remainder_showers > 0)
    if remainder_showers > 0 and _should_log_rounding_warning(
        run_allocation.rounding_warning_state
    ):
        logger.warning(
            "total_showers=%s is not divisible by showers_per_run=%s; "
            "adjusting to %s to keep equal showers per run.",
            effective_total_showers,
            selected_showers_per_run,
            per_point_number_of_runs * selected_showers_per_run,
        )
    return per_point_number_of_runs, selected_showers_per_run
