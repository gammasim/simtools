"""Single-photoelectron normalisation and trigger minima for obdeect cameras."""

from obdeect.camera import simulate


def achieved_spe_norm(amplitude, response):
    """Return the mean amplitude sampled from a single-photoelectron response.

    Parameters
    ----------
    amplitude, response : array-like
        Amplitude nodes and their response values.

    Returns
    -------
    float
        Mean sampled amplitude.
    """
    sampler_mean = getattr(simulate, "spe_mean", None)
    if sampler_mean is None:
        raise RuntimeError("The installed obdeect camera package does not expose spe_mean")
    return sampler_mean(amplitude, response)


def minimum_count(value, cast):
    """Return a non-negative trigger minimum converted using ``cast``."""
    return cast(max(value, 0))
