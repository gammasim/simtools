"""sim_telarray reference defaults used to interpret missing camera model parameters."""

SIM_DEFAULT_SOURCE = "sim_telarray default (cta_defaults.h)"
#: Values that sim_telarray uses for a parameter that a telescope configuration does not set
#: (``hess/cta_defaults.h``). simtools writes only the parameters the model defines, so these are
#: the values sim_telarray applies to an absent parameter: (value, unit).
SIM_TELARRAY_DEFAULTS = {
    "adjust_gain": (1.0, "dimensionless"),
    "camera_degraded_efficiency": (1.0, "dimensionless"),
    "min_photoelectrons": (-1, "dimensionless"),
    "min_photons": (-1.0, "dimensionless"),
    "mirror_degraded_reflection": (1.0, "dimensionless"),
    "nsb_scaling_factor": (1.0, "dimensionless"),
    "pm_average_gain": (40000.0, "dimensionless"),
    "pm_collection_efficiency": (1.0, "dimensionless"),
    "pm_gain_index": (4.0, "dimensionless"),
    "pm_transit_time": ([20.0, 9.7, 300.0, 1100.0], ["ns", "ns", "V", "V"]),
    "pm_voltage_variation": (0.03, "dimensionless"),
    "secondary_mirror_degraded_reflection": (1.0, "dimensionless"),
}


# Source revision checked against hess/cta_defaults.h.
SIM_DEFAULT_REVISION = "750b2ff6dc2da74ed286183c3a16834044504f9c"
