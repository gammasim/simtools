"""Single-photoelectron normalisation and trigger minima of the obdeect camera model.

Used by ``simtools.camera.backends.obdeect.model``. ``achieved_spe_norm`` reproduces
sim_telarray's read_spe and make_random_ipol_table; ``minimum_count`` maps the sim_telarray
minimum counts to the obdeect trigger settings.
"""

import numpy as np

# Step of the single-p.e. quantile sampling and tolerance of its mean (sim_signal.c:171-186).
SPE_NORM_STEP = 1e-4
SPE_NORM_TOLERANCE = 0.07


def achieved_spe_norm(amplitude, response):
    """Return the mean single-p.e. amplitude that sim_telarray achieves from a prompt response.

    Follows sim_telarray read_spe (``common/sim_signal.c:77-186``): trailing zero rows are
    dropped (``sim_signal.c:122-127``), the response is turned into a cumulative table as in
    make_random_ipol_table (``common/rndm_table.c:185-226``), and the mean of the inverse
    cumulative distribution is taken at the midpoints of 10000 equal steps (``dr`` = 1e-4).
    sim_telarray rejects a mean deviating by more than 0.07 from 1.

    Parameters
    ----------
    amplitude : array-like
        Amplitude in units of the mean single-p.e. amplitude (the table column ``amplitude``).
    response : array-like
        Prompt response probability at each amplitude (the table column ``response``).

    Returns
    -------
    float
        Mean achieved amplitude (sim_telarray ``spe_norm``).
    """
    x = np.asarray(amplitude, dtype=float)
    y = np.asarray(response, dtype=float)
    nsig = x.size
    if nsig < 3:
        raise ValueError("pm_photoelectron_spectrum needs at least 3 points for spe_norm")
    n_points = nsig
    for isig in range(nsig - 1, 1, -1):
        if y[isig] != 0 or y[isig - 1] != 0:
            break
        n_points = isig
    x = x[:n_points]
    y = y[:n_points]
    edges, cumulative = _random_table(x, y)
    steps = []
    step = 0.5 * SPE_NORM_STEP
    while step < 1.0:
        steps.append(step)
        step += SPE_NORM_STEP
    norm = float(np.mean(np.interp(steps, cumulative, edges)))
    if abs(norm - 1.0) > SPE_NORM_TOLERANCE:
        raise ValueError(
            f"Single-p.e. response is not normalised (mean {norm:.4f}); sim_telarray rejects "
            f"deviations above {SPE_NORM_TOLERANCE}"
        )
    return norm


def _random_table(x, y):
    """Return (edges, cumulative) as sim_telarray make_random_ipol_table (rndm_table.c:185-226)."""
    n = x.size
    xlow = x[0] - 0.5 * (x[1] - x[0])
    xhigh = x[n - 1] + 0.5 * (x[n - 1] - x[n - 2])
    cumulative = np.zeros(n + 1)
    cumulative[1] = y[0]
    for i in range(1, n):
        right = x[i + 1] if i + 1 < n else xhigh
        cumulative[i + 1] = cumulative[i] + y[i] * 0.5 * (right - x[i - 1]) / (x[1] - x[0])
    cumulative[:n] /= cumulative[n]
    cumulative[n] = 1.0
    edges = np.zeros(n + 1)
    edges[0] = xlow
    edges[1:n] = 0.5 * (x[:-1] + x[1:])
    edges[n] = xhigh
    return edges, cumulative


def minimum_count(value, cast):
    """Return a sim_telarray minimum count (min_photons, min_photoelectrons) as ``cast``.

    sim_telarray applies the minimum only when it is positive (its default -1 is off), so any
    value <= 0 is written as 0, which means off in the native trigger.
    """
    return cast(max(value, 0))
