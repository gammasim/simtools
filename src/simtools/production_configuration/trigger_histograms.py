"""Build and load trigger-histogram products from reduced event data."""

import logging
import os
import pickle
import re
from collections import Counter
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io.registry import IORegistryError
from astropy.table import Table, vstack

from simtools.histogram.fits import HISTOGRAM_INDEX, histogram_hdus, read_histograms
from simtools.histogram.histogram import Histogram
from simtools.io import fits_stream_writer, table_handler
from simtools.io.ascii_handler import write_data_to_file
from simtools.io.file_type import product_value, validate_file_type
from simtools.job_execution.execution import map_ordered, options_from_args, submit_jobs
from simtools.job_execution.job import JobSpec
from simtools.model_repository.reader import with_resolved_model_reader
from simtools.production_configuration.production_event_data_helpers import (
    accumulate_histograms_by_telescope_config,
    merge_trigger_topology,
    normalize_telescope_configs,
    resolve_telescope_configs,
)
from simtools.production_configuration.production_file_selection import (
    ProductionManifest,
    check_manifest,
    discover_product_manifests,
    get_manifest_schema_metadata,
    normalize_for_comparison,
    reject_missing_runs,
    select_file_groups,
    selection_summary,
    stable_configuration_hash,
    values_match,
)
from simtools.runtime.context import RunContext
from simtools.sim_events.histograms import EventDataHistograms
from simtools.sim_events.metadata import build_standard_metadata
from simtools.sim_events.trigger_histogram_format import (
    TRIGGER_HISTOGRAM_BINS_TABLE,
    TRIGGER_HISTOGRAM_METADATA_TABLE,
    TRIGGER_SUBSET_HISTOGRAMS_TABLE,
    TRIGGER_TOPOLOGY_COUNTS_TABLE,
)
from simtools.utils import value_conversion

_RUN_NUMBERS = "run_numbers"

_CONFIGURATION_KEY = "configuration"
_FILES_KEY = "files"
_GROUPS_KEY = "groups"
_HISTOGRAM_SETTINGS_KEY = "histogram_settings"
_INPUT_FILES_KEY = "input_files"
_INPUT_RUN_NUMBERS_KEY = "input_run_numbers"
_ENERGY_BINS_PER_DECADE = "energy_bins_per_decade"
_ANGULAR_DISTANCE_BIN_WIDTH = "angular_distance_bin_width"
_CORE_DISTANCE_BIN_WIDTH = "core_distance_bin_width"
_MINIMUM_TRIGGERED_TELESCOPES = "minimum_triggered_telescopes"
_PRODUCTION_PATH_KEY = "production_path"
_REDUCED_EVENT_DATA = "reduced_event_data"
_SELECT_KEY = "select"
_TRIGGER_HISTOGRAMS = "trigger_histograms"

_DEFAULT_HISTOGRAM_SETTINGS = {
    _ENERGY_BINS_PER_DECADE: 10,
    _ANGULAR_DISTANCE_BIN_WIDTH: 0.5 * u.deg,
    _CORE_DISTANCE_BIN_WIDTH: 20.0 * u.m,
    _MINIMUM_TRIGGERED_TELESCOPES: 2,
}

_logger = logging.getLogger(__name__)


_DERIVED_HISTOGRAM_SUFFIXES = ("_eff", "_cumulative")
_REDUCED_EVENT_DATA_SUFFIX = product_value("sim_telarray_event_data", "default_suffix")
_PART_SUFFIX_PATTERN = re.compile(r"\.part\d+$")


def _get_angular_distance_bin_width(histograms):
    """Return the configured angular-distance bin width for metadata."""
    if histograms.angular_distance_bin_width is not None:
        return histograms.angular_distance_bin_width
    return np.diff(histograms.view_cone_bins)[0] * u.deg


def _data_range_value(histograms, name, index):
    """Return a stored data-range value, or NaN when unavailable."""
    data_range = getattr(histograms, "data_ranges", {}).get(name)
    if data_range is None:
        return np.nan
    return float(data_range[index])


def _create_histogram_tables(reference_specs):
    """Convert accumulated histogram products into metadata and bin tables."""
    metadata_tables = [
        _create_metadata_table(
            reference_id=spec["reference_id"],
            production_index=spec["production_index"],
            site=spec["site"],
            array_name=spec["array_name"],
            telescope_ids=spec["telescope_ids"],
            histograms=spec["histograms"],
        )
        for spec in reference_specs
    ]
    bin_tables = [
        _create_bin_table(
            reference_id=spec["reference_id"],
            production_index=spec["production_index"],
            array_name=spec["array_name"],
            histograms=spec["histograms"],
        )
        for spec in reference_specs
    ]

    return (
        vstack(metadata_tables, metadata_conflicts="silent"),
        vstack(bin_tables, metadata_conflicts="silent"),
    )


def _create_trigger_topology_count_table(reference_specs):
    """Create count table for trigger multiplicities, combinations, and telescope participation."""
    names = ["reference_id", "count_type", "subset", "key", "count"]
    # Arrays have many long telescope combinations: build the columns directly with one byte
    # per character instead of one dictionary per row and four bytes per character.
    columns = list(zip(*_trigger_topology_count_rows(reference_specs))) or [()] * len(names)
    table = Table(
        [np.array(column, dtype="S") for column in columns[:-1]]
        + [np.array(columns[-1], dtype=np.int64)],
        names=names,
        copy=False,
    )
    table.meta["EXTNAME"] = TRIGGER_TOPOLOGY_COUNTS_TABLE
    return table


def _trigger_topology_count_rows(reference_specs):
    """Yield one row of the trigger topology count table at a time."""
    for spec in reference_specs:
        reference_id = spec["reference_id"]
        topology = spec.get("trigger_topology") or {}
        for count_type in (
            "trigger_multiplicity",
            "trigger_combinations",
            "telescope_participation",
        ):
            for key, count in topology.get(count_type, {}).items():
                yield reference_id, count_type, "", str(key), int(count)
        for subset_name, multiplicity_counts in topology.get("subset_multiplicity", {}).items():
            for multiplicity, count in multiplicity_counts.items():
                key = str(multiplicity)
                yield reference_id, "subset_multiplicity", str(subset_name), key, int(count)


def _create_trigger_subset_histogram_table(reference_specs):
    """Create per-trigger-subset histograms for event-production comparisons."""
    rows = []
    for spec in reference_specs:
        topology = spec.get("trigger_topology") or {}
        subset_histograms = topology.get("subset_histograms", {})
        for quantity_name, histograms_by_subset in subset_histograms.items():
            for subset_name, subset_histogram in histograms_by_subset.items():
                bin_edges = subset_histogram.edges[0]
                for bin_index, count in enumerate(subset_histogram.values):
                    rows.append(
                        {
                            "reference_id": spec["reference_id"],
                            "subset": str(subset_name),
                            "quantity": quantity_name,
                            "bin_index": bin_index,
                            "bin_low": float(bin_edges[bin_index]),
                            "bin_high": float(bin_edges[bin_index + 1]),
                            "count": int(count),
                        }
                    )

    table = Table(
        rows=rows,
        names=["reference_id", "subset", "quantity", "bin_index", "bin_low", "bin_high", "count"],
    )
    table.meta["EXTNAME"] = TRIGGER_SUBSET_HISTOGRAMS_TABLE
    return table


def _create_metadata_table(
    reference_id,
    production_index,
    site,
    array_name,
    telescope_ids,
    histograms,
):
    """Create the one-row metadata table for trigger histograms."""
    file_info = histograms.file_info
    metadata = Table(
        rows=[
            {
                "reference_id": reference_id,
                "production_index": production_index,
                "site": site or "",
                "array_name": array_name,
                "telescope_ids": ",".join(telescope_ids) if telescope_ids else "",
                "primary_particle": file_info.get("primary_particle", ""),
                "zenith": file_info.get("zenith", 0.0 * u.deg),
                "azimuth": file_info.get("azimuth", 0.0 * u.deg),
                "nsb_level": file_info.get("nsb_level", 0.0),
                "spectral_index": file_info.get("spectral_index", np.nan),
                "energy_min": file_info.get("energy_min", 0.0 * u.TeV),
                "energy_max": file_info.get("energy_max", 0.0 * u.TeV),
                "viewcone_min": file_info.get("viewcone_min", 0.0 * u.deg),
                "viewcone_max": file_info.get("viewcone_max", 0.0 * u.deg),
                "core_scatter_min": file_info.get("core_scatter_min", 0.0 * u.m),
                "core_scatter_max": file_info.get("core_scatter_max", 0.0 * u.m),
                "scatter_area": file_info.get("scatter_area", 0.0 * u.cm**2),
                "solid_angle": file_info.get("solid_angle", 0.0 * u.sr),
                "angular_distance_min": _data_range_value(histograms, "angular_distance", 0)
                * u.deg,
                "angular_distance_max": _data_range_value(histograms, "angular_distance", 1)
                * u.deg,
                "energy_bins_per_decade": histograms.energy_bins_per_decade,
                "angular_distance_bin_width": _get_angular_distance_bin_width(histograms),
                "angular_distance_bin_count": len(histograms.view_cone_bins) - 1,
                "core_distance_bin_count": len(histograms.core_distance_bins) - 1,
                "total_simulated_events": int(
                    np.sum(
                        histograms.histograms[
                            "angular_distance_vs_energy_vs_core_distance_mc"
                        ].values
                    )
                ),
                "total_triggered_events": int(
                    np.sum(
                        histograms.histograms["angular_distance_vs_energy_vs_core_distance"].values
                    )
                ),
            }
        ]
    )
    metadata.meta["EXTNAME"] = TRIGGER_HISTOGRAM_METADATA_TABLE
    return metadata


def _dense_histogram_hdus(reference_specs):
    """Build FITS image and index HDUs for non-derived histograms."""
    payloads = {}
    for spec in reference_specs:
        reference_id = str(spec["reference_id"])
        if reference_id in payloads:
            raise ValueError(f"Duplicate histogram reference ID '{reference_id}'.")
        payloads[reference_id] = {
            name: histogram
            for name, histogram in spec["histograms"].histograms.items()
            if not name.endswith(_DERIVED_HISTOGRAM_SUFFIXES) and isinstance(histogram, Histogram)
        }
    return histogram_hdus(payloads)


def load_dense_histogram_payloads(reference_file):
    """Load dense histograms grouped by reference ID."""
    with table_handler.open_fits(reference_file) as hdulist:
        return read_histograms(hdulist)


def inspect_trigger_histogram_file(file_path, format_report=True):
    """
    Return trigger-histogram-specific consistency checks when applicable.

    Parameters
    ----------
    file_path : str or Path
        Path to the file to inspect.
    format_report : bool, optional
        Whether to format the report as human-readable text. Default is True.

    Returns
    -------
    str or dict or None
        Formatted report string, structured report dictionary, or None if the file
        does not contain trigger-histogram products.
    """
    with table_handler.open_fits(file_path) as hdulist:
        has_metadata = TRIGGER_HISTOGRAM_METADATA_TABLE in hdulist
        has_index = HISTOGRAM_INDEX in hdulist
        if not has_metadata and not has_index:
            return None
        dense_reference_ids = sorted(read_histograms(hdulist)) if has_index else []

        metadata_reference_ids = []
        if has_metadata:
            metadata = table_handler.read_tables(
                hdulist,
                [TRIGGER_HISTOGRAM_METADATA_TABLE],
            )[TRIGGER_HISTOGRAM_METADATA_TABLE]
            metadata_reference_ids = sorted(str(row["reference_id"]) for row in metadata)

    metadata_reference_id_set = set(metadata_reference_ids)
    dense_reference_id_set = set(dense_reference_ids)
    report = {
        "inspector": "trigger_histogram",
        "metadata_reference_count": len(metadata_reference_ids),
        "dense_reference_count": len(dense_reference_ids),
        "missing_dense_reference_ids": sorted(metadata_reference_id_set - dense_reference_id_set),
        "orphan_dense_reference_ids": sorted(dense_reference_id_set - metadata_reference_id_set),
    }
    return _format_trigger_histogram_inspection(report) if format_report else report


def _format_trigger_histogram_inspection(report):
    """Format trigger-histogram inspection results for console output."""
    lines = ["Trigger histogram consistency:"]
    lines.append(f"- metadata reference ids: {report['metadata_reference_count']}")
    lines.append(f"- dense payload reference ids: {report['dense_reference_count']}")
    if report["missing_dense_reference_ids"]:
        lines.append(
            "- missing dense payloads for metadata ids: "
            + ", ".join(report["missing_dense_reference_ids"])
        )
    else:
        lines.append("- missing dense payloads for metadata ids: none")
    if report["orphan_dense_reference_ids"]:
        lines.append(
            "- orphan dense payload ids without metadata rows: "
            + ", ".join(report["orphan_dense_reference_ids"])
        )
    else:
        lines.append("- orphan dense payload ids without metadata rows: none")
    return "\n".join(lines)


def _create_bin_table(reference_id, production_index, array_name, histograms):
    """Create the flattened per-bin histogram table."""
    triggered_hist = histograms.histograms["angular_distance_vs_energy_vs_core_distance"].values
    simulated_hist = histograms.histograms["angular_distance_vs_energy_vs_core_distance_mc"].values
    efficiency_hist = histograms.histograms[
        "angular_distance_vs_energy_vs_core_distance_eff"
    ].values
    energy_edges = histograms.energy_bins
    angular_edges = histograms.view_cone_bins
    core_edges = histograms.core_distance_bins

    angular_index, energy_index, core_index = np.indices(triggered_hist.shape).reshape(3, -1)
    count = angular_index.size
    bin_table = Table(
        {
            "reference_id": np.full(count, reference_id),
            "production_index": np.full(count, production_index),
            "array_name": np.full(count, array_name),
            "angular_distance_bin_index": angular_index,
            "energy_bin_index": energy_index,
            "core_distance_bin_index": core_index,
            "angular_distance_low": angular_edges[angular_index] * u.deg,
            "angular_distance_high": angular_edges[angular_index + 1] * u.deg,
            "energy_low": energy_edges[energy_index] * u.TeV,
            "energy_high": energy_edges[energy_index + 1] * u.TeV,
            "core_distance_low": core_edges[core_index] * u.m,
            "core_distance_high": core_edges[core_index + 1] * u.m,
            "simulated_count": simulated_hist.astype(np.int64)[
                angular_index, energy_index, core_index
            ],
            "triggered_count": triggered_hist.astype(np.int64)[
                angular_index, energy_index, core_index
            ],
            "trigger_efficiency": efficiency_hist.astype(float)[
                angular_index, energy_index, core_index
            ],
        }
    )
    bin_table.meta["EXTNAME"] = TRIGGER_HISTOGRAM_BINS_TABLE
    return bin_table


def _accumulate_production(job_spec, finalize=True):
    """Read one production once and build histograms for all telescope configurations."""
    return accumulate_histograms_by_telescope_config(
        job_spec["production_pattern"],
        job_spec["telescope_configs"],
        energy_bins_per_decade=job_spec["energy_bins_per_decade"],
        angular_distance_bin_width=job_spec["angular_distance_bin_width"],
        core_distance_bin_width=job_spec.get("core_distance_bin_width"),
        skip_invalid_event_data_files=job_spec["skip_invalid_event_data_files"],
        fill_efficiency_histogram=True,
        collect_trigger_topology=True,
        minimum_triggered_telescopes=job_spec.get("minimum_triggered_telescopes", 2),
        finalize=finalize,
    )


def _reference_specs(production_index, site, telescope_configs, accumulated):
    """Return one reference specification per accumulated telescope configuration."""
    return [
        {
            "production_index": production_index,
            "site": site,
            "array_name": config["array_name"],
            "telescope_ids": config["telescope_ids"],
            "histograms": histograms,
            "trigger_topology": trigger_topology,
        }
        for config, (_, histograms, trigger_topology) in zip(telescope_configs, accumulated)
    ]


def _execute_production_job(job_spec):
    """Execute one production-pattern histogram job in a worker process."""
    return _reference_specs(
        job_spec["production_index"],
        job_spec["site"],
        job_spec["telescope_configs"],
        _accumulate_production(job_spec),
    )


def _production_job_spec(args_dict, production_index, pattern, telescope_configs):
    """Return the settings needed to accumulate one production."""
    return {
        "production_index": production_index,
        "production_pattern": pattern,
        "site": args_dict.get("site"),
        "telescope_configs": telescope_configs,
        "energy_bins_per_decade": args_dict["energy_bins_per_decade"],
        "angular_distance_bin_width": args_dict["angular_distance_bin_width"],
        "core_distance_bin_width": args_dict.get("core_distance_bin_width"),
        "skip_invalid_event_data_files": args_dict.get("skip_invalid_event_data_files", False),
        "minimum_triggered_telescopes": args_dict.get("minimum_triggered_telescopes", 2),
    }


def discover_event_data_groups(event_data_directory):
    """
    Discover reduced event-data files and group partitioned products by filename.

    Parameters
    ----------
    event_data_directory : str or pathlib.Path
        Directory containing direct-child reduced event-data FITS files.

    Returns
    -------
    list[tuple[str, list[pathlib.Path]]]
        Sorted ``(group_name, files)`` pairs. A group name is the file stem with a
        trailing ``.part<digits>`` suffix removed.

    Raises
    ------
    FileNotFoundError
        If the input directory does not exist or is not a directory.
    ValueError
        If the directory does not contain matching reduced event-data files.
    """
    directory = Path(event_data_directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Event-data directory not found: {directory}")

    groups = {}
    for file_path in sorted(directory.glob(f"*{_REDUCED_EVENT_DATA_SUFFIX}")):
        if not file_path.is_file():
            continue
        file_stem = file_path.name.removesuffix(_REDUCED_EVENT_DATA_SUFFIX)
        group_name = _PART_SUFFIX_PATTERN.sub("", file_stem)
        groups.setdefault(group_name, []).append(file_path)

    if not groups:
        raise ValueError(
            "No reduced event-data files matching "
            f"'*{_REDUCED_EVENT_DATA_SUFFIX}' found in {directory}."
        )
    return [(group_name, groups[group_name]) for group_name in sorted(groups)]


def _write_trigger_histogram_product(
    args_dict,
    production_patterns,
    output_file,
    product_metadata=None,
    telescope_configs=None,
    context=None,
):
    """Build and write one trigger-histogram product from production sources."""
    telescope_configs = telescope_configs or _resolve_telescope_configs(args_dict, context)
    output_file = validate_file_type(output_file, file_type="fits")

    reference_specs = []
    job_specs = [
        _production_job_spec(args_dict, production_index, pattern, telescope_configs)
        for production_index, pattern in enumerate(production_patterns)
    ]
    _logger.info(
        "Processing %d trigger-histogram production pattern(s) with max_workers=%s",
        len(job_specs),
        args_dict.get("max_workers", 1),
    )
    for production_result in map_ordered(
        _execute_production_job,
        job_specs,
        backend=args_dict.get("backend", "local"),
        max_workers=args_dict.get("max_workers", 1),
        backend_config=args_dict.get("backend_config"),
        context=context,
    ):
        reference_specs.extend(production_result)

    return _write_reference_specs(
        args_dict, reference_specs, output_file, product_metadata, context
    )


def _write_reference_specs(args_dict, specs, output_file, product_metadata, context):
    """Write finalized histograms to one trigger-histogram product."""
    reference_specs = [
        spec | {"reference_id": f"reference_{index}"} for index, spec in enumerate(specs)
    ]
    metadata_table, bin_table = _create_histogram_tables(reference_specs)
    topology_count_table = _create_trigger_topology_count_table(reference_specs)
    subset_histogram_table = _create_trigger_subset_histogram_table(reference_specs)
    fits_stream_writer.write_table_chunks(
        [
            [
                metadata_table,
                bin_table,
                topology_count_table,
                subset_histogram_table,
            ]
        ],
        output_file,
        overwrite_existing=True,
        extra_hdus=_dense_histogram_hdus(reference_specs),
        metadata_documents={
            "METADATA": build_standard_metadata(
                args_dict,
                output_file,
                product_data_name=_TRIGGER_HISTOGRAMS,
                context=context,
            ),
        },
    )
    if product_metadata is not None:
        _write_trigger_histogram_metadata(args_dict, output_file, product_metadata)
    return metadata_table, bin_table


def _write_trigger_histogram_metadata(args_dict, output_file, product_metadata):
    """Write a neighboring YAML manifest for a trigger-histogram product."""
    output_file = Path(output_file)
    metadata_file = output_file.with_suffix(".yml")
    manifest_schema = get_manifest_schema_metadata(_TRIGGER_HISTOGRAMS)
    manifest = {
        **manifest_schema,
        "product_type": _TRIGGER_HISTOGRAMS,
        "status": "complete",
        _CONFIGURATION_KEY: product_metadata[_CONFIGURATION_KEY],
        _HISTOGRAM_SETTINGS_KEY: _histogram_settings(args_dict),
        "array_selection": product_metadata["array_selection"],
        _INPUT_RUN_NUMBERS_KEY: product_metadata[_RUN_NUMBERS],
        _INPUT_FILES_KEY: {
            _REDUCED_EVENT_DATA: [
                _relative_to_directory(path, metadata_file.parent)
                for path in product_metadata[_INPUT_FILES_KEY]
            ],
        },
        _FILES_KEY: {
            _TRIGGER_HISTOGRAMS: [_relative_to_directory(output_file, metadata_file.parent)],
        },
    }
    check_manifest(ProductionManifest(path=metadata_file, data=manifest))
    write_data_to_file(manifest, metadata_file)


def _group_job(index, args_dict, context, item, mount_paths, output_paths, function=None):
    """Return the submission spec for one trigger-histogram group product."""
    return JobSpec(
        job_id=f"trigger-histograms-{index:06d}",
        index=index,
        function=function or _write_directory_group_job,
        # worker payloads cannot hold the read-only mapping of the application arguments
        item={"args_dict": dict(args_dict), **item},
        context_spec=context.to_spec(),
        mount_paths=mount_paths,
        output_paths=output_paths,
    )


def _write_directory_group_job(job_spec, context=None):
    """Build one directory-discovered trigger-histogram product."""
    args_dict = job_spec["args_dict"] | {
        "event_data_files": job_spec["event_data_files"],
        "backend": "local",
        "backend_config": None,
        "max_workers": 1,
    }
    _write_trigger_histogram_product(
        args_dict,
        [job_spec["event_data_files"]],
        job_spec["output_file"],
        product_metadata=job_spec.get("product_metadata"),
        telescope_configs=job_spec.get("telescope_configs"),
        context=context,
    )
    return str(job_spec["output_file"])


def _partial_directory(output_file):
    """Return the directory holding the partial results of one product."""
    return Path(f"{output_file}.partial")


def _partial_chunks(event_data_files, output_file, files_per_job):
    """Split input files into consecutive chunks and name their partial result files."""
    return [
        (
            _partial_directory(output_file) / f"files-{start:06d}-{files_per_job}.pickle",
            event_data_files[start : start + files_per_job],
        )
        for start in range(0, len(event_data_files), files_per_job)
    ]


def _partial_settings(args_dict):
    """Return the settings which must agree between partial results and merge."""
    return {
        "site": args_dict.get("site"),
        "model_version": args_dict.get("model_version"),
        "array_layout_name": args_dict.get("array_layout_name"),
        "array_element_list": args_dict.get("array_element_list"),
        "skip_invalid_event_data_files": args_dict.get("skip_invalid_event_data_files", False),
        _HISTOGRAM_SETTINGS_KEY: str(_histogram_settings(args_dict)),
    }


def _write_partial_group_job(job_spec, context=None):
    """Accumulate the histograms of part of one group and write them to a partial file."""
    args_dict = job_spec["args_dict"]
    telescope_configs = _resolve_telescope_configs(args_dict, context)
    accumulated = _accumulate_production(
        _production_job_spec(args_dict, 0, job_spec["event_data_files"], telescope_configs),
        finalize=False,
    )
    output_file = Path(job_spec["output_file"])
    temporary_file = output_file.with_name(f"{output_file.name}.incomplete-{os.getpid()}")
    with temporary_file.open("wb") as handle:
        pickle.dump(
            {
                "settings": _partial_settings(args_dict),
                _INPUT_FILES_KEY: job_spec["event_data_files"],
                "accumulated": accumulated,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    temporary_file.replace(output_file)
    return str(output_file)


def _merge_partial_files(args_dict, chunks):
    """Merge partial results in input-file order and finalize the histograms."""
    merged = None
    for partial_file, event_data_files in chunks:
        # partial files are intermediate products written by _write_partial_group_job
        with partial_file.open("rb") as handle:
            partial = pickle.load(handle)
        if partial["settings"] != _partial_settings(args_dict):
            raise ValueError(f"Partial result was made with other settings: {partial_file}")
        if partial[_INPUT_FILES_KEY] != event_data_files:
            raise ValueError(f"Partial result was made from other input files: {partial_file}")
        if merged is None:
            merged = partial["accumulated"]
            continue
        for (config, histograms, topology), (other_config, other, other_topology) in zip(
            merged, partial["accumulated"], strict=True
        ):
            if config != other_config:
                raise ValueError(f"Partial result has other telescope layouts: {partial_file}")
            histograms.merge(other)
            merge_trigger_topology(topology, other_topology)

    for _, histograms, _ in merged:
        histograms.finalize()
    return merged


def _write_merged_group_job(job_spec, context=None):
    """Merge the partial results of one group, write its product and remove the parts."""
    args_dict = job_spec["args_dict"] | {
        "event_data_files": job_spec["event_data_files"],
        "backend": "local",
        "backend_config": None,
        "max_workers": 1,
    }
    output_file = Path(job_spec["output_file"])
    chunks = [(Path(path), files) for path, files in job_spec["chunks"]]
    merged = _merge_partial_files(args_dict, chunks)
    _write_reference_specs(
        args_dict,
        _reference_specs(0, args_dict.get("site"), [config for config, _, _ in merged], merged),
        output_file,
        None,
        context,
    )
    for partial_file, _ in chunks:
        partial_file.unlink()
    partial_directory = _partial_directory(output_file)
    if not any(partial_directory.iterdir()):
        partial_directory.rmdir()
    return str(output_file)


def _split_directory_jobs(args_dict, context, groups, event_data_directory, output_directory):
    """Return jobs writing partial results, or jobs merging them into products."""
    files_per_job = args_dict["files_per_job"]
    merge = args_dict.get("merge_partial_histograms", False)
    jobs = []
    missing = []
    for group_name, paths in groups:
        event_data_files = [str(path) for path in paths]
        output_file = validate_file_type(
            output_directory / f"{group_name}.trigger_histograms.fits.zst", file_type="fits"
        )
        chunks = _partial_chunks(event_data_files, output_file, files_per_job)
        absent = [chunk for chunk in chunks if not chunk[0].is_file()]
        if output_file.is_file() and len(absent) == len(chunks):
            _logger.info("Skipping existing trigger-histogram product %s", output_file)
            continue
        if merge:
            missing.extend(str(path) for path, _ in absent)
            item = {
                "event_data_files": event_data_files,
                "output_file": output_file,
                "chunks": [[str(path), files] for path, files in chunks],
            }
            jobs.append((_write_merged_group_job, item, output_file))
            continue
        _partial_directory(output_file).mkdir(parents=True, exist_ok=True)
        jobs.extend(
            (_write_partial_group_job, {"event_data_files": files, "output_file": path}, path)
            for path, files in absent
        )

    if missing:
        raise FileNotFoundError(
            f"Cannot merge, {len(missing)} partial result(s) are missing, e.g. {missing[0]}"
        )
    return [
        _group_job(
            index,
            args_dict,
            context,
            item,
            mount_paths=(event_data_directory,),
            output_paths=(output_path,),
            function=function,
        )
        for index, (function, item, output_path) in enumerate(jobs)
    ]


def _write_directory_products(args_dict, context=None):
    """Submit or execute one independent trigger-histogram product per directory group."""
    context = context or RunContext.from_environment()
    output_directory = context.paths.get_output_directory()
    event_data_directory = Path(args_dict["event_data_directory"]).resolve()
    groups = discover_event_data_groups(event_data_directory)
    if args_dict.get("files_per_job"):
        jobs = _split_directory_jobs(
            args_dict, context, groups, event_data_directory, output_directory
        )
        _logger.info("Submitting %d trigger-histogram split or merge job(s)", len(jobs))
        return submit_jobs(
            jobs, options_from_args(args_dict, max_workers=args_dict.get("max_workers"))
        )
    jobs = []
    for index, (group_name, event_data_files) in enumerate(groups):
        output_file = validate_file_type(
            output_directory / f"{group_name}.trigger_histograms.fits.zst",
            file_type="fits",
        )
        jobs.append(
            _group_job(
                index,
                args_dict,
                context,
                {
                    "event_data_files": [str(file_path) for file_path in event_data_files],
                    "output_file": output_file,
                },
                mount_paths=(event_data_directory,),
                output_paths=(output_file,),
            )
        )
    _logger.info("Submitting %d trigger-histogram directory group(s)", len(jobs))
    return submit_jobs(jobs, options_from_args(args_dict, max_workers=args_dict.get("max_workers")))


def _write_production_selection_products(args_dict, context=None):
    """Submit one trigger-histogram product per selected production configuration group."""
    context = context or RunContext.from_environment()
    if args_dict.get("file_type", _REDUCED_EVENT_DATA) != _REDUCED_EVENT_DATA:
        raise ValueError("Production metadata input requires file_type='reduced_event_data'.")
    output_directory = context.paths.get_output_directory()
    selection_result = select_file_groups(
        args_dict[_PRODUCTION_PATH_KEY],
        selections=args_dict.get(_SELECT_KEY),
        file_type=_REDUCED_EVENT_DATA,
        require_complete_runs=args_dict.get("require_complete_runs", False),
        job_grid_file=args_dict.get("job_grid_file"),
    )
    _logger.info("\n%s", selection_summary(selection_result))
    if not selection_result[_GROUPS_KEY]:
        raise ValueError("Production metadata selection did not match any files.")

    production_path = Path(args_dict[_PRODUCTION_PATH_KEY]).resolve()
    products = []
    for group in selection_result[_GROUPS_KEY]:
        telescope_configs = _resolve_group_telescope_configs(
            args_dict, group.configuration, context
        )
        product_identity = {
            _HISTOGRAM_SETTINGS_KEY: _histogram_settings(args_dict),
            "array_selection": telescope_configs,
        }
        output_stem = _group_output_stem(
            group, product_identity, selections=args_dict.get(_SELECT_KEY), include_hash=False
        )
        products.append((group, telescope_configs, product_identity, output_stem))

    stem_counts = Counter(product[-1] for product in products)
    jobs = []
    for index, (group, telescope_configs, product_identity, output_stem) in enumerate(products):
        if stem_counts[output_stem] > 1:
            output_stem = _group_output_stem(
                group,
                product_identity,
                selections=args_dict.get(_SELECT_KEY),
                include_hash=True,
            )
        output_file = validate_file_type(
            output_directory / f"{output_stem}.trigger_histograms.fits.zst",
            file_type="fits",
        )
        metadata_file = output_file.with_suffix(".yml")
        if output_file.exists() or metadata_file.exists():
            raise FileExistsError(f"Trigger-histogram output already exists: {output_file}")
        jobs.append(
            _group_job(
                index,
                args_dict,
                context,
                {
                    "event_data_files": [str(file_path) for file_path in group.file_paths],
                    "output_file": output_file,
                    "product_metadata": {
                        _CONFIGURATION_KEY: group.configuration,
                        _RUN_NUMBERS: group.run_numbers,
                        _INPUT_FILES_KEY: group.file_paths,
                        "array_selection": telescope_configs,
                    },
                    "telescope_configs": telescope_configs,
                },
                mount_paths=(production_path,),
                output_paths=(output_file, metadata_file),
            )
        )
    _logger.info("Submitting %d trigger-histogram production metadata group(s)", len(jobs))
    return submit_jobs(jobs, options_from_args(args_dict, max_workers=args_dict.get("max_workers")))


def write_trigger_histograms(args_dict, context=None):
    """
    Build trigger histograms and write them to file.

    Parameters
    ----------
    args_dict : dict
        Application arguments.

    Returns
    -------
    tuple[astropy.table.Table, astropy.table.Table] or simtools.job_execution.job.SubmissionHandle
        Metadata and per-bin histogram tables for explicit input patterns, or the submission
        handle for directory-mode jobs.

    Raises
    ------
    ValueError
        If the output file does not use a FITS suffix or no supported telescope
        selection is provided.
    """
    context = with_resolved_model_reader(context or RunContext.from_environment())
    if args_dict.get("event_data_directory"):
        return _write_directory_products(args_dict, context)
    if args_dict.get(_PRODUCTION_PATH_KEY):
        return _write_production_selection_products(args_dict, context)

    production_patterns = value_conversion.ensure_string_lists(args_dict["event_data_files"])
    output_file = context.paths.get_output_file(args_dict["output_file"])
    return _write_trigger_histogram_product(
        args_dict, production_patterns, output_file, context=context
    )


def _group_output_stem(group, product_identity=None, selections=None, include_hash=False):
    """Return a descriptive output stem for a selected production group.

    Parameters
    ----------
    group : ProductionFileGroup
        Selected production configuration group.
    product_identity : dict, optional
        Additional settings that define the product.
    selections : sequence of str, optional
        Command-line selection expressions to include in the filename.
    include_hash : bool, optional
        Append a stable identity hash when the descriptive filename is ambiguous.
        The production-selection workflow only enables this for colliding names.
    """
    configuration = group.configuration
    parts = [
        _safe_stem_part(configuration.get("primary", "production")),
        *_energy_stem_parts(configuration),
        _angle_stem_part("za", configuration.get("zenith_angle")),
        _angle_stem_part("azm", configuration.get("azimuth_angle")),
        _safe_stem_part(configuration.get("corsika_he_interaction")),
    ]
    parts = [part for part in parts if part]
    parts.extend(_selection_stem_parts(selections))
    layout_part = _safe_stem_part(configuration.get("array_layout_name"))
    if layout_part:
        parts.append(layout_part)
    if include_hash:
        parts.append(
            stable_configuration_hash(
                {
                    _CONFIGURATION_KEY: configuration,
                    **(product_identity or {}),
                }
            )
        )
    return "-".join(parts)


def _selection_stem_parts(selections):
    """Return filename components for command-line selection expressions."""
    parts = []
    for selection in selections or []:
        if "=" not in selection:
            continue
        key, value = selection.split("=", maxsplit=1)
        key = key.rsplit(".", maxsplit=1)[-1]
        if key in {
            "array_layout_name",
            "primary",
            "zenith_angle",
            "azimuth_angle",
            "energy_min",
            "energy_max",
        }:
            continue
        value = value.strip().strip("\"'")
        key_part = _safe_stem_part(key)
        value_part = _safe_stem_part(value)
        if key_part and value_part:
            parts.append(f"{key_part}-{value_part}")
    return parts


def _angle_stem_part(prefix, value):
    """Return an angle value formatted for an output file stem."""
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        quantity = float(value["value"]) * u.Unit(value["unit"])
        return f"{prefix}{quantity.to_value(u.deg):g}deg"
    return None


def _energy_stem_parts(configuration):
    """Return compact energy components for an output file stem."""
    minimum = _stem_quantity(configuration.get("energy_min"))
    maximum = _stem_quantity(configuration.get("energy_max"))
    if minimum is None or maximum is None:
        return []
    minimum = minimum.to(u.GeV)
    maximum = maximum.to(u.GeV)
    if np.isclose(minimum.value, maximum.value):
        return [_compact_energy_stem_part("e", minimum)]
    return [
        _compact_energy_stem_part("emin", minimum),
        _compact_energy_stem_part("emax", maximum),
    ]


def _compact_energy_stem_part(prefix, quantity):
    """Return an energy using GeV below 1 TeV and TeV otherwise."""
    if abs(quantity.to_value(u.TeV)) >= 1:
        quantity = quantity.to(u.TeV)
    return f"{prefix}{quantity.value:g}{str(quantity.unit).lower()}"


def _stem_quantity(value):
    """Return a quantity from a manifest value or an existing quantity."""
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        return float(value["value"]) * u.Unit(value["unit"])
    return value if hasattr(value, "to") else None


def _safe_stem_part(value):
    """Return a filesystem-safe output stem component."""
    if value is None:
        return None
    if isinstance(value, list | tuple):
        value = "-".join(map(str, value))
    return re.sub(r"[^A-Za-z0-9]+", "-", str(value)).strip("-").lower()


def _relative_to_directory(path, directory):
    """Return a portable path relative to a metadata directory."""
    path = Path(path).resolve()
    directory = Path(directory).resolve()
    return Path(os.path.relpath(path, directory)).as_posix()


def _resolve_telescope_configs(args_dict, context):
    """Return normalized telescope configurations with readable inline-list names."""
    readable_configs = []
    for config in normalize_telescope_configs(
        resolve_telescope_configs(args_dict, context=context)
    ):
        array_name = config["array_name"]
        if array_name == "array_element_list" and config["telescope_ids"]:
            array_name = "_".join(str(telescope_id) for telescope_id in config["telescope_ids"])
        readable_configs.append(config | {"array_name": array_name})
    return readable_configs


def _resolve_group_telescope_configs(args_dict, configuration, context):
    """Resolve telescope configurations from one selected production configuration."""
    group_args = dict(args_dict)
    _set_group_argument(group_args, configuration, "site")
    _set_group_argument(group_args, configuration, "model_version", list_value=True)
    if group_args.get("array_element_list"):
        return _resolve_telescope_configs(group_args, context)
    _set_group_argument(group_args, configuration, "array_layout_name", list_value=True)
    return _resolve_telescope_configs(group_args, context)


def _set_group_argument(args_dict, configuration, key, list_value=False):
    """Set one telescope-resolution argument from metadata or reject an incompatible override."""
    if key not in configuration:
        raise ValueError(f"Selected production metadata is missing configuration.{key}.")
    metadata_value = configuration[key]
    expected = _as_argument_value(metadata_value, list_value)
    provided = args_dict.get(key)
    if provided is not None and provided != expected:
        raise ValueError(
            f"Explicit --{key}={provided} does not match selected production metadata {expected}."
        )
    args_dict[key] = expected


def _as_argument_value(value, list_value):
    """Return manifest values in the form accepted by the command-line resolver."""
    if not list_value:
        return value
    return value if isinstance(value, list) else [value]


def _histogram_settings(args_dict):
    """Return settings that define a trigger-histogram product."""
    return {
        _ENERGY_BINS_PER_DECADE: args_dict[_ENERGY_BINS_PER_DECADE],
        _ANGULAR_DISTANCE_BIN_WIDTH: args_dict[_ANGULAR_DISTANCE_BIN_WIDTH],
        _CORE_DISTANCE_BIN_WIDTH: args_dict.get(_CORE_DISTANCE_BIN_WIDTH),
        _MINIMUM_TRIGGERED_TELESCOPES: args_dict.get(_MINIMUM_TRIGGERED_TELESCOPES, 2),
    }


def load_trigger_histograms(reference_file):
    """
    Load trigger-histogram metadata and bin tables from FITS.

    Parameters
    ----------
    reference_file : str or pathlib.Path
        Path to the trigger-histogram FITS file.

    Returns
    -------
    tuple[astropy.table.Table, astropy.table.Table]
        Metadata table and per-bin histogram table read from the input file.
    """
    tables = table_handler.read_tables(
        reference_file,
        [TRIGGER_HISTOGRAM_METADATA_TABLE, TRIGGER_HISTOGRAM_BINS_TABLE],
    )
    return tables[TRIGGER_HISTOGRAM_METADATA_TABLE], tables[TRIGGER_HISTOGRAM_BINS_TABLE]


def _row_value(row, name):
    """Return a scalar row value, preserving astropy quantities."""
    value = row[name]
    unit = getattr(value, "unit", None)
    table = getattr(row, "_table", None)
    if unit is None and table is not None and name in table.colnames:
        unit = getattr(table[name], "unit", None)
    if unit is not None:
        return value * unit
    return value


def _metadata_file_info(row):
    """Build EventDataHistograms.file_info from a metadata row."""
    return {
        "primary_particle": row["primary_particle"],
        "zenith": _row_value(row, "zenith"),
        "azimuth": _row_value(row, "azimuth"),
        "nsb_level": row["nsb_level"],
        "spectral_index": row["spectral_index"] if "spectral_index" in row.colnames else np.nan,
        "energy_min": _row_value(row, "energy_min"),
        "energy_max": _row_value(row, "energy_max"),
        "viewcone_min": _row_value(row, "viewcone_min"),
        "viewcone_max": _row_value(row, "viewcone_max"),
        "core_scatter_min": _row_value(row, "core_scatter_min"),
        "core_scatter_max": _row_value(row, "core_scatter_max"),
        "scatter_area": _row_value(row, "scatter_area"),
        "solid_angle": _row_value(row, "solid_angle"),
    }


def _metadata_data_ranges(row):
    """Build data_ranges from metadata values if present."""
    if "angular_distance_min" not in row.colnames or "angular_distance_max" not in row.colnames:
        return {}
    angular_min = _as_float_degrees(_row_value(row, "angular_distance_min"))
    angular_max = _as_float_degrees(_row_value(row, "angular_distance_max"))
    if np.isnan(angular_min) or np.isnan(angular_max):
        return {}
    return {"angular_distance": (angular_min, angular_max)}


def _as_float_degrees(value):
    """Return a metadata angle as a float in degrees."""
    return float(value.to_value(u.deg) if hasattr(value, "to") else value)


def _histograms_from_reference_row_dense(row, loaded_histograms):
    """Reconstruct finalized EventDataHistograms from dense FITS payloads."""
    histograms = EventDataHistograms.create_accumulator(
        array_name=row["array_name"],
        telescope_list=list(filter(None, str(row["telescope_ids"]).split(","))),
        energy_bins_per_decade=int(row["energy_bins_per_decade"]),
        angular_distance_bin_count=int(row["angular_distance_bin_count"]) + 1,
        angular_distance_bin_width=_row_value(row, "angular_distance_bin_width"),
        core_distance_bin_count=int(row["core_distance_bin_count"]) + 1,
    )
    # Exact bin edges of the stored energy, core-distance and viewcone axes.
    loaded_bin_edges = {
        edges_key: loaded_histograms[name].edges[0]
        for name, edges_key in (
            ("energy", "energy"),
            ("core_distance", "core_distance"),
            ("angular_distance", "viewcone"),
        )
        if name in loaded_histograms
    }
    histograms.set_loaded_histograms(
        loaded_histograms,
        file_info=_metadata_file_info(row),
        data_ranges=_metadata_data_ranges(row),
        loaded_bin_edges=loaded_bin_edges,
        contains_triggered_data=True,
    )
    histograms.calculate_efficiency_data()
    histograms.calculate_cumulative_data()
    return histograms


def load_event_data_histograms(reference_file, array_names=None, production_indices=None):
    """
    Load finalized EventDataHistograms objects from a trigger-histogram FITS file.

    Parameters
    ----------
    reference_file : str or pathlib.Path
        Path to the trigger-histogram FITS file.
    array_names : list[str], optional
        Restrict loaded histograms to these array names.
    production_indices : list[int], optional
        Restrict loaded histograms to these production indices.

    Returns
    -------
    list[tuple[astropy.table.Row, EventDataHistograms]]
        Metadata row and reconstructed histogram object for each reference.
    """
    with table_handler.open_fits(reference_file) as hdus:
        dense_payloads = read_histograms(hdus)
        metadata = table_handler.read_tables(hdus, [TRIGGER_HISTOGRAM_METADATA_TABLE])[
            TRIGGER_HISTOGRAM_METADATA_TABLE
        ]

    if array_names:
        metadata = metadata[np.isin(metadata["array_name"].astype(str), array_names)]
    if production_indices is not None:
        metadata = metadata[np.isin(metadata["production_index"], production_indices)]

    loaded = []
    for row in metadata:
        reference_id = str(row["reference_id"])
        loaded.append(
            (
                row,
                _histograms_from_reference_row_dense(row, dense_payloads[reference_id]),
            )
        )
    return loaded


def validate_derived_workflow(applications):
    """Check trigger products owned by histogram-writer workflow steps."""
    for application in applications:
        configuration = application.get(_CONFIGURATION_KEY, {})
        if (
            application.get("application") == "simtools-write-trigger-histograms"
            and _PRODUCTION_PATH_KEY in configuration
        ):
            validate_derived_products(configuration)


def validate_derived_products(configuration):
    """Check histogram metadata, run coverage, and source freshness without publishing it."""
    selection_result = select_file_groups(
        configuration[_PRODUCTION_PATH_KEY],
        selections=configuration.get(_SELECT_KEY),
        job_grid_file=configuration.get("job_grid_file"),
    )
    reject_missing_runs(selection_result)
    groups = selection_result[_GROUPS_KEY]
    products = discover_product_manifests(configuration["output_path"], _TRIGGER_HISTOGRAMS)
    by_key = {}
    for product in products:
        key = normalize_for_comparison(product.data[_CONFIGURATION_KEY])
        if key in by_key:
            raise ValueError("Duplicate derived configuration")
        by_key[key] = product
    if set(by_key) != {normalize_for_comparison(group.configuration) for group in groups}:
        raise ValueError("Derived configuration coverage differs from production")
    for group in groups:
        product = by_key[normalize_for_comparison(group.configuration)]
        _validate_derived_group(group, product, configuration)


def _validate_derived_group(group, product, configuration):
    """Require a readable histogram built from the current input runs and settings."""
    data = product.data
    if sorted(data[_INPUT_RUN_NUMBERS_KEY]) != sorted(group.run_numbers):
        raise ValueError("Derived run coverage differs from production")
    sources = [
        (product.directory / path).resolve() for path in data[_INPUT_FILES_KEY][_REDUCED_EVENT_DATA]
    ]
    if set(sources) != {path.resolve() for path in group.file_paths}:
        raise ValueError("Derived input files differ from production")
    output_files = data[_FILES_KEY][_TRIGGER_HISTOGRAMS]
    if len(output_files) != 1:
        raise ValueError("Expected one histogram per configuration")
    output = product.directory / output_files[0]
    try:
        metadata, bins = load_trigger_histograms(output)
    except (KeyError, OSError, ValueError, IORegistryError) as exc:
        raise ValueError(f"Unreadable trigger histogram: {output}") from exc
    if not metadata or not bins:
        raise ValueError("Empty trigger histogram")
    if any(path.stat().st_mtime_ns > output.stat().st_mtime_ns for path in group.file_paths):
        raise ValueError("Production inputs changed after derivation")
    for key, value in data[_HISTOGRAM_SETTINGS_KEY].items():
        expected = configuration.get(key, _DEFAULT_HISTOGRAM_SETTINGS.get(key))
        if not values_match(value, str(expected)):
            raise ValueError(f"Histogram setting changed: {key}")
