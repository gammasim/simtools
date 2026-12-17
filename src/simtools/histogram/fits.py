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
    """Build index and image HDUs for histograms grouped by reference ID."""
    rows = []
    images = []
    extver = 1
    for reference_id, histograms in histograms_by_reference.items():
        for name, histogram in histograms.items():
            value_extver = extver
            images.append(
                fits.ImageHDU(data=np.asarray(histogram.values), name=HISTOGRAM_VALUES, ver=extver)
            )
            extver += 1
            edge_extvers = []
            for edges in histogram.edges:
                edge_extvers.append(extver)
                images.append(
                    fits.ImageHDU(data=np.asarray(edges), name=HISTOGRAM_EDGE, ver=extver)
                )
                extver += 1
            rows.append(
                {
                    "reference_id": str(reference_id),
                    "histogram_name": str(name),
                    "ndim": histogram.ndim,
                    "values_extver": value_extver,
                    "edge_extvers": json.dumps(edge_extvers),
                    "axis_names": json.dumps(histogram.axis_names),
                    "axis_units": json.dumps(histogram.axis_units),
                }
            )
    index = Table(
        rows=rows,
        names=[
            "reference_id",
            "histogram_name",
            "ndim",
            "values_extver",
            "edge_extvers",
            "axis_names",
            "axis_units",
        ],
    )
    images.insert(0, fits.BinTableHDU(data=index, name=HISTOGRAM_INDEX))
    return images


def _image(hdus, key):
    """Resolve an index link to one numeric image."""
    try:
        hdu = hdus[key]
    except KeyError as exc:
        raise ValueError(f"Histogram index references a missing image {key}.") from exc
    if not isinstance(hdu, fits.ImageHDU) or hdu.data is None or hdu.data.dtype.kind not in "iuf":
        raise ValueError(f"Expected a numeric histogram image at {key}.")
    return hdu.data.copy()


def _histogram(hdus, row, used_images):
    """Restore one indexed histogram in NumPy axis order."""
    ndim = int(row["ndim"])
    versions = json.loads(_text(row["edge_extvers"]))
    if ndim < 1 or not isinstance(versions, list) or len(versions) != ndim:
        raise ValueError("Invalid histogram index dimensions.")
    value_key = (HISTOGRAM_VALUES, int(row["values_extver"]))
    edge_keys = [(HISTOGRAM_EDGE, int(ver)) for ver in versions]
    keys = {value_key, *edge_keys}
    if len(keys) != ndim + 1 or keys.intersection(used_images):
        raise ValueError("Duplicate histogram image reference.")
    used_images.update(keys)
    values = _image(hdus, value_key)
    edges = [_image(hdus, key) for key in edge_keys]
    if values.ndim != ndim or any(edge.ndim != 1 for edge in edges):
        raise ValueError("Invalid histogram image dimensions.")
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
    index = hdulist[HISTOGRAM_INDEX]
    if not isinstance(index, fits.BinTableHDU):
        raise ValueError("Expected a binary histogram index table.")
    output = {}
    used_images = set()
    for row in index.data:
        reference_id = _text(row["reference_id"])
        name = _text(row["histogram_name"])
        group = output.setdefault(reference_id, {})
        if name in group:
            raise ValueError(f"Duplicate histogram index entry for {reference_id}/{name}.")
        group[name] = _histogram(hdulist, row, used_images)
    images = [
        (hdu.name, hdu.ver) for hdu in hdulist if hdu.name in (HISTOGRAM_VALUES, HISTOGRAM_EDGE)
    ]
    if len(images) != len(used_images) or set(images) != used_images:
        raise ValueError("Histogram index does not match histogram image extensions.")
    return output


def _text(value):
    """Decode an indexed FITS string value."""
    if isinstance(value, bytes):
        return value.decode("utf-8").rstrip()
    return str(value).rstrip()
