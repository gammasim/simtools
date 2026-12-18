"""FITS image storage for histogram values and bin edges."""

import json

import numpy as np
from astropy.io import fits
from astropy.table import Table

from simtools.histogram.histogram import Histogram

HISTOGRAM_INDEX = "HISTOGRAM_INDEX"
HISTOGRAM_VALUES = "HISTOGRAM_VALUES"
HISTOGRAM_EDGE = "HISTOGRAM_EDGE"


def histogram_hdus(histograms_by_reference):
    """
    Build index and image HDUs for histograms grouped by reference ID.

    Each histogram occupies consecutive image extensions: the values image with
    EXTVER ``values_extver``, followed by one edge image per axis with EXTVER
    ``values_extver + 1`` to ``values_extver + ndim``.
    """
    rows = []
    images = []
    extver = 1
    keys = set()
    for reference_id, histograms in histograms_by_reference.items():
        for name, histogram in histograms.items():
            key = (str(reference_id).rstrip(), str(name).rstrip())
            if key in keys:
                raise ValueError(f"Duplicate histogram index key {key!r}.")
            keys.add(key)
            rows.append(
                {
                    "reference_id": key[0],
                    "histogram_name": key[1],
                    "ndim": histogram.ndim,
                    "values_extver": extver,
                    "axis_names": json.dumps(histogram.axis_names),
                    "axis_units": json.dumps(histogram.axis_units),
                }
            )
            images.append(
                fits.ImageHDU(data=np.asarray(histogram.values), name=HISTOGRAM_VALUES, ver=extver)
            )
            for edges in histogram.edges:
                extver += 1
                images.append(
                    fits.ImageHDU(data=np.asarray(edges), name=HISTOGRAM_EDGE, ver=extver)
                )
            extver += 1
    index = Table(
        rows=rows,
        names=[
            "reference_id",
            "histogram_name",
            "ndim",
            "values_extver",
            "axis_names",
            "axis_units",
        ],
    )
    images.insert(0, fits.BinTableHDU(data=index, name=HISTOGRAM_INDEX))
    return images


def _text(value):
    """Decode a FITS string value that may be read as bytes."""
    return value.decode("utf-8").rstrip() if isinstance(value, bytes) else str(value).rstrip()


def _image(hdus, name, ver):
    """Return a copy of one numeric image referenced by the index."""
    try:
        hdu = hdus[(name, ver)]
    except KeyError as exc:
        raise ValueError(f"Histogram index references a missing image {name} {ver}.") from exc
    if not isinstance(hdu, fits.ImageHDU) or hdu.data is None or hdu.data.dtype.kind not in "iuf":
        raise ValueError(f"Expected a numeric histogram image at {name} {ver}.")
    return hdu.data.copy()


def _histogram(hdus, row):
    """Restore one indexed histogram in NumPy axis order."""
    values_extver = int(row["values_extver"])
    values = _image(hdus, HISTOGRAM_VALUES, values_extver)
    edges = [
        _image(hdus, HISTOGRAM_EDGE, values_extver + axis)
        for axis in range(1, int(row["ndim"]) + 1)
    ]
    return Histogram.from_edges(
        edges,
        values=values,
        axis_names=json.loads(_text(row["axis_names"])),
        axis_units=json.loads(_text(row["axis_units"])),
    )


def read_histograms(hdulist):
    """Reconstruct histograms grouped by reference ID from FITS HDUs."""
    if HISTOGRAM_INDEX not in hdulist:
        return {}
    output = {}
    for row in hdulist[HISTOGRAM_INDEX].data:
        reference_id = _text(row["reference_id"])
        histogram_name = _text(row["histogram_name"])
        group = output.setdefault(reference_id, {})
        if histogram_name in group:
            raise ValueError(f"Duplicate histogram index key {(reference_id, histogram_name)!r}.")
        group[histogram_name] = _histogram(hdulist, row)
    return output
