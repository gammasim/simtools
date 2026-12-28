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
    return simulate.spe_mean(amplitude, response)


def minimum_count(value, cast):
    """Return a non-negative trigger minimum converted using ``cast``."""
    return cast(max(value, 0))
