"""Histograms for shower and (if available) triggered events."""

import copy
import logging
from dataclasses import dataclass, field

import astropy.units as u
import numpy as np

from simtools.histogram.histogram import Histogram
from simtools.sim_events.reader import EventDataReader
from simtools.utils.general import resolve_file_patterns
from simtools.utils.value_conversion import get_value_as_quantity

_ANGULAR_DISTANCE = "Angular Distance (deg)"
_CORE_DISTANCE = "Core Distance (m)"
_ENERGY = "Energy (TeV)"
_EVENT_COUNT = "Event Count"
_REUSE_STAT_LABELS = {
    "mean": "Mean Triggers per Shower (trigger-weighted)",
    "max": "Max Reuse",
    "std": "Reuse Std Dev",
}
# Largest difference (deg) between angular distances of the same source offset; covers the
# rounding of the telescope pointing to 0.01 deg.
_SOURCE_OFFSET_TOLERANCE = 0.01
# Default width (deg) of the angular-distance bin of an off-axis point source.
_SOURCE_OFFSET_BIN_WIDTH = 0.5
# Largest distance beyond an outer bin edge, relative to the edge, at which an event value is
# counted in the outer bin. Covers single-precision rounding of event-data inputs, e.g. a core
# distance of 1400.00004 m for a 1400 m scatter radius or 10.000003 deg for a 10 deg view cone.
_EDGE_ROUNDING_TOLERANCE = 1.0e-5
_AXIS_NAMES_AND_UNITS = {
    _ENERGY: ("energy", "TeV"),
    _CORE_DISTANCE: ("core_distance", "m"),
    _ANGULAR_DISTANCE: ("angular_distance", "deg"),
    "Core X (m)": ("core_x", "m"),
    "Core Y (m)": ("core_y", "m"),
}
_PLOT_ONLY_KEYS = (
    "histogram",
    "title",
    "title_fontsize",
    "axis_titles",
    "plot_scales",
    "suffix",
)
# Exposure metadata of an event-data file and the unit each value is converted to.
_EXPOSURE_INFO_UNITS = {
    "primary_particle": None,
    "zenith": "deg",
    "azimuth": "deg",
    "nsb_level": None,
    "spectral_index": None,
    "energy_min": "TeV",
    "energy_max": "TeV",
    "core_scatter_min": "m",
    "core_scatter_max": "m",
    "viewcone_min": "deg",
    "viewcone_max": "deg",
    "solid_angle": "sr",
    "scatter_area": "cm2",
}


@dataclass
class _FillState:
    """Bookkeeping of one accumulation run (reset together)."""

    histogram_specs: dict = field(default_factory=dict)
    reuse_stat_accumulators: dict = field(default_factory=dict)
    filled_data_sets: int = 0
    contains_triggered_data: bool = False
    release_event_data_after_fill: bool = False
    file_info_source: str | None = None
    source_offset: float | None = None


def fold_edge_rounding(values, edges):
    """
    Move values beyond the outer bin edges by rounding only onto these edges.

    Simulated showers lie within the simulated ranges that bound the histogram axes, but
    rounding of single-precision inputs can place a value just outside. Values within
    ``_EDGE_ROUNDING_TOLERANCE`` (relative to the edge) are set to the edge value, so that
    they are counted in the outer bins; values further outside are not changed.

    Parameters
    ----------
    values : array-like
        Event values of one histogram axis.
    edges : array-like
        Bin edges of this axis.

    Returns
    -------
    numpy.ndarray
        Values with rounding overflow folded onto the outer edges.
    """
    values = np.asarray(values, dtype=float)
    lower, upper = float(edges[0]), float(edges[-1])
    below = (values < lower) & (values >= lower - _EDGE_ROUNDING_TOLERANCE * abs(lower))
    above = (values > upper) & (values <= upper + _EDGE_ROUNDING_TOLERANCE * abs(upper))
    if not (np.any(below) or np.any(above)):
        return values
    values = values.copy()
    values[below] = lower
    values[above] = upper
    return values


class EventDataHistograms:
    """
    Generate and fill histograms for shower and (if available) triggered events.

    Event data is read from the reduced MC event data file.
    Calculate cumulative and relative (efficiency) distributions.

    Parameters
    ----------
    event_data_file : str or list[pathlib.Path | str]
        Path to the event-data file or a list of event-data files.
    array_name : str, optional
        Name of the telescope array configuration (default is None).
    telescope_list : list, optional
        List of telescope IDs to filter the events (default is None).
    energy_bins_per_decade : int, optional
        Number of energy bins per decade for logarithmic energy histograms.
    angular_distance_bin_width : astropy.units.Quantity, optional
        Fixed angular-distance bin width. If omitted, the configured bin count is used.
    core_distance_bin_width : astropy.units.Quantity, optional
        Fixed core-distance bin width. If omitted, the configured bin count is used.
    skip_invalid_event_data_files : bool, optional
        Skip invalid event-data files while reading resolved input files.
    require_triggered_data : bool, optional
        Require triggered-event tables in each input file.
    """

    def __init__(
        self,
        event_data_file,
        array_name=None,
        telescope_list=None,
        energy_bins_per_decade=10,
        angular_distance_bin_count=100,
        angular_distance_bin_width=None,
        core_distance_bin_count=100,
        core_distance_bin_width=None,
        skip_invalid_event_data_files=False,
        require_triggered_data=False,
    ):
        """Initialize."""
        self._logger = logging.getLogger(__name__)
        self.event_data_files = self._normalize_event_data_files(event_data_file)
        self.skip_invalid_event_data_files = skip_invalid_event_data_files
        self.require_triggered_data = require_triggered_data
        self._set_binning_state(
            array_name,
            telescope_list,
            energy_bins_per_decade,
            angular_distance_bin_count,
            angular_distance_bin_width,
            core_distance_bin_count,
            core_distance_bin_width,
        )

        self.reader = None
        if not self.skip_invalid_event_data_files:
            self.reader = EventDataReader(
                self.event_data_files[0], telescope_list=self.telescope_list
            )
            self._fill_state.contains_triggered_data = self._reader_has_triggered_data(self.reader)

    @classmethod
    def create_accumulator(
        cls,
        array_name=None,
        telescope_list=None,
        energy_bins_per_decade=10,
        angular_distance_bin_count=100,
        angular_distance_bin_width=None,
        core_distance_bin_count=100,
        core_distance_bin_width=None,
    ):
        """Create an empty histogram accumulator for externally supplied event data.

        This avoids opening the same input files for every telescope configuration when
        one caller reads the event data once and distributes it to several accumulators.
        """
        instance = cls.__new__(cls)
        instance._logger = logging.getLogger(__name__)
        instance.event_data_files = []
        instance.skip_invalid_event_data_files = False
        instance.require_triggered_data = True
        instance._set_binning_state(
            array_name,
            telescope_list,
            energy_bins_per_decade,
            angular_distance_bin_count,
            angular_distance_bin_width,
            core_distance_bin_count,
            core_distance_bin_width,
        )
        instance._fill_state.contains_triggered_data = True
        instance._fill_state.release_event_data_after_fill = True
        instance.reader = None
        return instance

    def _set_binning_state(
        self,
        array_name,
        telescope_list,
        energy_bins_per_decade,
        angular_distance_bin_count,
        angular_distance_bin_width,
        core_distance_bin_count,
        core_distance_bin_width,
    ):
        """Set binning configuration and empty accumulation state."""
        self.array_name = array_name
        self.telescope_list = telescope_list
        self.energy_bins_per_decade = max(int(energy_bins_per_decade), 1)
        self.angular_distance_bin_count = max(int(angular_distance_bin_count), 2)
        self.angular_distance_bin_width = self._validate_angular_distance_bin_width(
            angular_distance_bin_width
        )
        self._core_distance_binning = (
            max(int(core_distance_bin_count), 2),
            self._validate_core_distance_bin_width(core_distance_bin_width),
        )
        self.histograms = {}
        self.energy_only = False
        self.file_info = {}
        self.data_ranges = {}
        self.loaded_bin_edges = {}
        self._fill_state = _FillState()

    def set_loaded_histograms(
        self,
        histograms,
        file_info=None,
        data_ranges=None,
        loaded_bin_edges=None,
        contains_triggered_data=True,
    ):
        """Install histogram data loaded from a serialized histogram product."""
        self.histograms = histograms
        self._fill_state.histogram_specs = self._define_histograms(None, None, None)
        if file_info is not None:
            self.file_info = file_info
        if data_ranges is not None:
            self.data_ranges = data_ranges
        if loaded_bin_edges is not None:
            self.loaded_bin_edges = loaded_bin_edges
        self._fill_state.filled_data_sets = 1
        self._fill_state.contains_triggered_data = contains_triggered_data
        self._fill_state.reuse_stat_accumulators = {}

    @staticmethod
    def _validate_angular_distance_bin_width(angular_distance_bin_width):
        """Return angular-distance bin width in deg, or None for count-based binning."""
        if angular_distance_bin_width is None:
            return None
        angular_distance_bin_width = get_value_as_quantity(angular_distance_bin_width, "deg")
        if angular_distance_bin_width.value <= 0.0:
            raise ValueError("angular_distance_bin_width must be positive.")
        return angular_distance_bin_width

    @staticmethod
    def _validate_core_distance_bin_width(core_distance_bin_width):
        """Return core-distance bin width in meters, or None for count-based binning."""
        if core_distance_bin_width is None:
            return None
        core_distance_bin_width = get_value_as_quantity(core_distance_bin_width, "m")
        if core_distance_bin_width.value <= 0.0:
            raise ValueError("core_distance_bin_width must be positive.")
        return core_distance_bin_width

    @property
    def core_distance_bin_count(self):
        """Return the configured count for count-based core-distance bins."""
        return self._core_distance_binning[0]

    @property
    def core_distance_bin_width(self):
        """Return the configured fixed core-distance bin width, if any."""
        return self._core_distance_binning[1]

    @property
    def event_data_file(self):
        """Return the first resolved event-data file, or all files for an accumulator."""
        if len(self.event_data_files) == 1:
            return self.event_data_files[0]
        return self.event_data_files

    def _normalize_event_data_files(self, event_data_file):
        """Return event-data files as a list of resolved file names."""
        return [str(file_name) for file_name in resolve_file_patterns(event_data_file)]

    def _reader_has_triggered_data(self, reader):
        """Check if a reader exposes triggered event tables."""
        return any(isinstance(ds, dict) and "TRIGGERS" in ds for ds in reader.data_sets)

    def _has_triggered_data(self):
        """Return whether triggered event tables were seen in the input."""
        return self._fill_state.contains_triggered_data or self._reader_has_triggered_data(
            self.reader
        )

    def _log_skipped_event_data_file(self, event_data_file, exception):
        """Log skipped invalid event-data file."""
        self._logger.warning(f"Skipping invalid event data file '{event_data_file}': {exception}")

    def _iter_readers(self):
        """Yield one reader per input file to keep memory usage bounded."""
        for index, event_data_file in enumerate(self.event_data_files):
            try:
                if index == 0 and self.reader is not None:
                    reader = self.reader
                else:
                    reader = EventDataReader(event_data_file, telescope_list=self.telescope_list)
                if self.require_triggered_data and not self._reader_has_triggered_data(reader):
                    raise ValueError("Missing triggered event table(s).")
            except (OSError, KeyError, ValueError) as exc:
                if self.skip_invalid_event_data_files:
                    self._log_skipped_event_data_file(event_data_file, exc)
                    continue
                raise

            self.reader = reader
            self._fill_state.contains_triggered_data = (
                self._fill_state.contains_triggered_data
                or self._reader_has_triggered_data(self.reader)
            )
            yield event_data_file, self.reader

    def _get_file_info_value(self, file_info_table, key, unit=None):
        """Return file-info value, converting to the requested unit when provided."""
        value = file_info_table.get(key)
        if value is None or unit is None:
            return value
        return get_value_as_quantity(value, unit)

    @staticmethod
    def _file_info_values_equal(first, second):
        """Return whether two normalized file-info values are equal."""
        if first is None or second is None:
            return first is second
        if isinstance(first, u.Quantity) or isinstance(second, u.Quantity):
            try:
                return bool(np.allclose(first.to_value(second.unit), second.value, equal_nan=True))
            except TypeError, ValueError, u.UnitConversionError:
                return False
        try:
            return bool(np.allclose(first, second, equal_nan=True))
        except TypeError, ValueError:
            return first == second

    def _update_file_info(self, file_info_table, source_file=None):
        """Store normalized metadata and reject incompatible exposures."""
        file_info = {
            key: self._get_file_info_value(file_info_table, key, unit)
            for key, unit in _EXPOSURE_INFO_UNITS.items()
        }
        if file_info["spectral_index"] is None:
            file_info["spectral_index"] = np.nan
        if self.file_info:
            differing_keys = [
                key
                for key in _EXPOSURE_INFO_UNITS
                if not self._file_info_values_equal(self.file_info.get(key), file_info.get(key))
            ]
            if differing_keys:
                previous_source = self._fill_state.file_info_source or "the first input file"
                current_source = source_file or "current input"
                details = ", ".join(
                    f"{key}: {self.file_info.get(key)!r} != {file_info.get(key)!r}"
                    for key in differing_keys
                )
                raise ValueError(
                    "Cannot accumulate event data with different exposure metadata "
                    f"between {previous_source} and {current_source}: {details}"
                )
        else:
            self._fill_state.file_info_source = source_file
        self.file_info = file_info

    def _update_source_offset(self, shower_data, source_file=None):
        """Store the angular distance (deg) of a point source and reject different offsets.

        Point sources are simulated without a view cone, so that the view cone does not contain
        their offset from the telescope pointing.
        """
        viewcone_min = self.file_info.get("viewcone_min")
        if viewcone_min is None or viewcone_min != self.file_info.get("viewcone_max"):
            return
        angular_distance = np.asarray(shower_data.angular_distance, dtype=float)
        if angular_distance.size == 0:
            return
        if np.ptp(angular_distance) > _SOURCE_OFFSET_TOLERANCE:
            raise ValueError(
                f"Different source offsets in {source_file or 'current input'}: "
                f"{np.min(angular_distance):.3f} deg to {np.max(angular_distance):.3f} deg"
            )
        offset = float(np.median(angular_distance))
        previous = self._fill_state.source_offset
        if previous is None:
            self._fill_state.source_offset = offset
        elif abs(offset - previous) > _SOURCE_OFFSET_TOLERANCE:
            raise ValueError(
                "Cannot accumulate event data with different source offsets between "
                f"{self._fill_state.file_info_source or 'the first input file'} and "
                f"{source_file or 'current input'}: {previous:.3f} deg != {offset:.3f} deg"
            )

    def _merge_histograms(self, current_histograms):
        """Carry over accumulated histogram counts before filling new data."""
        self._fill_state.histogram_specs = current_histograms
        merged = {}
        for name, spec in current_histograms.items():
            previous = self.histograms.get(name)
            if previous is not None:
                if not self._histogram_bin_edges_equal(previous, spec):
                    raise ValueError(f"Cannot accumulate histogram '{name}' with different bins.")
                merged[name] = previous
        self.histograms = merged

    @staticmethod
    def _histogram_bin_edges_equal(first, second):
        """Return whether two histogram definitions use identical bin edges."""
        first_edges = first.edges
        second_edges = second["edges"]
        return len(first_edges) == len(second_edges) and all(
            np.array_equal(first_edge, second_edge)
            for first_edge, second_edge in zip(first_edges, second_edges)
        )

    def _fill_current_histograms(self, simulated_counts=None):
        """Fill all currently defined histograms with their event data."""
        for name, data in self._fill_state.histogram_specs.items():
            if simulated_counts is None or not name.endswith("_mc"):
                self._fill_histogram_and_bin_edges(name, data)
            else:
                self._add_simulated_counts(name, data, simulated_counts)

    def _add_simulated_counts(self, name, data, simulated_counts):
        """Add simulated-event counts, binning the showers only once per binning."""
        values = self._event_values(data)
        if values is None:
            return
        key = (name, tuple(np.asarray(edges).tobytes() for edges in data["edges"]))
        if key not in simulated_counts:
            counts = self._create_histogram(data)
            counts.fill(*values)
            simulated_counts[key] = counts.values
        histogram = self.histograms.get(name)
        if histogram is None:
            self.histograms[name] = self._create_histogram(data, simulated_counts[key].copy())
        else:
            # update in place of the dictionary entry: the output order follows insertion order
            histogram.values = histogram.values + simulated_counts[key]

    def _update_data_range(self, name, values):
        """Accumulate the finite minimum and maximum of an event-data field."""
        try:
            values = np.asarray(values, dtype=float)
        except TypeError, ValueError:
            return
        values = values[np.isfinite(values)]
        if values.size == 0:
            return

        current_min, current_max = self.data_ranges.get(name, (np.inf, -np.inf))
        self.data_ranges[name] = (
            min(current_min, float(np.min(values))),
            max(current_max, float(np.max(values))),
        )

    def _release_event_data(self):
        """Release raw event references after their histogram counts have been accumulated."""
        for data in self._fill_state.histogram_specs.values():
            if data["1d"] or data["event_data"] is None:
                data["event_data"] = None
            else:
                data["event_data"] = tuple(None for _ in data["event_data"])

    def accumulate(
        self,
        file_info_table,
        shower_data,
        event_data,
        triggered_data,
        source_file=None,
        simulated_counts=None,
    ):
        """
        Accumulate one already-read event dataset into all configured histograms.

        Accumulators filled with the same ``shower_data`` can share a ``simulated_counts``
        dictionary (one per dataset) to bin the simulated events only once.
        """
        self._update_file_info(file_info_table, source_file=source_file)
        self._update_source_offset(shower_data, source_file=source_file)
        if triggered_data is not None:
            self._update_data_range("angular_distance", triggered_data.angular_distance)
        current_histograms = self._define_histograms(event_data, triggered_data, shower_data)
        if self.energy_only:
            current_histograms = {
                name: spec
                for name, spec in current_histograms.items()
                if name in ("energy", "energy_mc")
            }
        self._merge_histograms(current_histograms)
        self._fill_current_histograms(simulated_counts)
        if not self.energy_only:
            self._accumulate_reuse_histograms(event_data, triggered_data)
        if self._fill_state.release_event_data_after_fill:
            self._release_event_data()
        self._fill_state.filled_data_sets += 1

    @property
    def fill_state(self):
        """Return the bookkeeping of the accumulation, needed to merge accumulators."""
        return self._fill_state

    def merge(self, other):
        """
        Add the accumulated, not yet finalized counts of another accumulator.

        Merging accumulators of consecutive input files gives the same result as
        accumulating all files in one instance. ``other`` must not be used afterwards.

        Parameters
        ----------
        other : EventDataHistograms
            Accumulator for the same configuration and the following input files.
        """
        if other.fill_state.filled_data_sets == 0:
            return
        self._update_file_info(other.file_info, source_file=other.fill_state.file_info_source)
        for name, values in other.data_ranges.items():
            self._update_data_range(name, values)

        for name, histogram in other.histograms.items():
            previous = self.histograms.get(name)
            if previous is None:
                self.histograms[name] = histogram
            elif not name.startswith("reuse_"):
                previous.add_counts(histogram)
        self._merge_reuse_statistics(other.fill_state.reuse_stat_accumulators)

        self._fill_state.contains_triggered_data |= other.fill_state.contains_triggered_data
        self._fill_state.filled_data_sets += other.fill_state.filled_data_sets

    def _merge_reuse_statistics(self, other_accumulators):
        """Add reuse-statistic accumulators and update the reuse histograms."""
        accumulators = self._fill_state.reuse_stat_accumulators
        for name, other in other_accumulators.items():
            accumulator = accumulators.get(name)
            if accumulator is None:
                accumulators[name] = other
                continue
            for key in ("count", "sum", "sum_sq"):
                accumulator[key] += other[key]
            np.fmax(accumulator["max"], other["max"], out=accumulator["max"])
        for name, accumulator in accumulators.items():
            statistic = name.removeprefix("reuse_").split("_vs_", maxsplit=1)[0]
            self.histograms[name].values = self._finalize_reuse_statistic(accumulator, statistic)

    def release_fill_definitions(self):
        """Drop the fill definitions, which are not needed to merge or finalize."""
        self._fill_state.histogram_specs = {}

    def finalize(self, fill_efficiency_histogram=True):
        """Finalize accumulated histograms after all event datasets have been added."""
        if self._fill_state.filled_data_sets == 0:
            raise ValueError("No readable event data files or datasets found.")
        self.print_summary()
        if fill_efficiency_histogram:
            self.calculate_efficiency_data()
        self.calculate_cumulative_data()

    def iter_event_data(self):
        """Yield reduced event datasets sequentially, keeping input memory bounded."""
        total_files = len(self.event_data_files)
        for file_index, (event_data_file, reader) in enumerate(self._iter_readers(), start=1):
            for data_set in reader.data_sets:
                self._logger.info(
                    f"Reading event data from {event_data_file} for {data_set}"
                    f" ({file_index}/{total_files})"
                )
                try:
                    file_info_table, shower_data, event_data, triggered_data = (
                        reader.read_event_data(event_data_file, table_name_map=data_set)
                    )
                    file_info_table = reader.get_reduced_simulation_file_info(file_info_table)
                except (OSError, KeyError, ValueError) as exc:
                    if self.skip_invalid_event_data_files:
                        self._log_skipped_event_data_file(event_data_file, exc)
                        break
                    raise
                yield reader, (file_info_table, shower_data, event_data, triggered_data)

    def fill(self, fill_efficiency_histogram=True):
        """
        Fill histograms with event data.

        Involves looping over all event data, and therefore is the slowest part of the
        histogram module. Adds the histograms to the histogram dictionary.

        Assume that all event data files are generated with similar configurations
        (self.file_info contains the file info of the last file).

        Parameters
        ----------
        fill_efficiency_histogram : bool, optional
            Whether to calculate and fill the efficiency histograms.
        """
        for _, values in self.iter_event_data():
            self.accumulate(*values)
        self.finalize(fill_efficiency_histogram=fill_efficiency_histogram)

    def _define_histograms(self, event_data, triggered_data, shower_data):
        """
        Define the simulated and triggered histograms, including reuse summaries.

        Triggered histograms read event_data and triggered_data; the simulated (``_mc``)
        counterparts read shower_data.

        Returns
        -------
        dict
            Dictionary with histogram definitions.
        """
        xy_bins = np.linspace(
            -1.0 * self.core_distance_bins.max(),
            self.core_distance_bins.max(),
            len(self.core_distance_bins),
        )
        definitions = {
            "energy": {
                "event_data_column": "simulated_energy",
                "event_data": event_data,
                "bin_edges": self.energy_bins,
                "axis_titles": [_ENERGY, _EVENT_COUNT],
                "plot_scales": {"x": "log", "y": "log"},
            },
            "core_distance": {
                "event_data_column": "core_distance_shower",
                "event_data": event_data,
                "bin_edges": self.core_distance_bins,
                "axis_titles": [_CORE_DISTANCE, _EVENT_COUNT],
                "plot_scales": {"y": "log"},
            },
            "angular_distance": {
                "event_data_column": "angular_distance",
                "event_data": triggered_data,
                "bin_edges": self.view_cone_bins,
                "axis_titles": [_ANGULAR_DISTANCE, _EVENT_COUNT],
                "plot_scales": {"y": "log"},
            },
            "x_core_shower_vs_y_core_shower": {
                "event_data_column": ("x_core_shower", "y_core_shower"),
                "event_data": (event_data, event_data),
                "bin_edges": (xy_bins, xy_bins),
                "is_1d": False,
                "axis_titles": ["Core X (m)", "Core Y (m)", _EVENT_COUNT],
            },
            "core_distance_vs_energy": {
                "event_data_column": ("core_distance_shower", "simulated_energy"),
                "event_data": (event_data, event_data),
                "bin_edges": (self.core_distance_bins, self.energy_bins),
                "is_1d": False,
                "axis_titles": [_CORE_DISTANCE, _ENERGY, _EVENT_COUNT],
                "plot_scales": {"y": "log"},
            },
            "angular_distance_vs_energy": {
                "event_data_column": ("angular_distance", "simulated_energy"),
                "event_data": (triggered_data, event_data),
                "bin_edges": (self.view_cone_bins, self.energy_bins),
                "is_1d": False,
                "axis_titles": [_ANGULAR_DISTANCE, _ENERGY, _EVENT_COUNT],
                "plot_scales": {"y": "log"},
            },
            "angular_distance_vs_energy_vs_core_distance": {
                "event_data_column": (
                    "angular_distance",
                    "simulated_energy",
                    "core_distance_shower",
                ),
                "event_data": (triggered_data, event_data, event_data),
                "bin_edges": (self.view_cone_bins, self.energy_bins, self.core_distance_bins),
                "is_1d": False,
                "axis_titles": [_ANGULAR_DISTANCE, _ENERGY, _CORE_DISTANCE, _EVENT_COUNT],
                "plot_scales": {"y": "log"},
            },
        }

        hists = {
            name: self.get_histogram_definition(**cfg) | {"suffix": "", "title": "Triggered Events"}
            for name, cfg in definitions.items()
        }
        hists |= {
            f"{key}_mc": copy.copy(hist)
            | {
                "suffix": "_mc",
                "title": "Simulated Events",
                "event_data": (
                    shower_data
                    if hist["1d"]
                    else tuple(shower_data for _ in hist["event_data_column"])
                ),
            }
            for key, hist in hists.items()
        }
        hists.update(self._define_reuse_histograms())
        for definition in hists.values():
            labels = definition.get("axis_titles") or []
            axis_metadata = [_AXIS_NAMES_AND_UNITS[label] for label in labels[:-1]]
            definition["axis_names"] = [name for name, _ in axis_metadata] if labels else None
            definition["axis_units"] = [unit for _, unit in axis_metadata] if labels else None
            for key in _PLOT_ONLY_KEYS:
                definition.pop(key, None)
        return hists

    def _reuse_definitions(self):
        """Return bin edges, axis titles and plot scales of each reuse summary base."""
        return {
            "energy": (self.energy_bins, [_ENERGY], {"x": "log", "y": "linear"}),
            "core_distance": (
                self.core_distance_bins,
                [_CORE_DISTANCE],
                {"x": "linear", "y": "linear"},
            ),
            "angular_distance": (
                self.view_cone_bins,
                [_ANGULAR_DISTANCE],
                {"x": "linear", "y": "linear"},
            ),
            "core_distance_vs_energy": (
                (self.core_distance_bins, self.energy_bins),
                [_CORE_DISTANCE, _ENERGY],
                {"x": "linear", "y": "log"},
            ),
            "angular_distance_vs_energy": (
                (self.view_cone_bins, self.energy_bins),
                [_ANGULAR_DISTANCE, _ENERGY],
                {"x": "linear", "y": "log"},
            ),
        }

    def _define_reuse_histograms(self):
        """Return definitions for reuse summary histograms."""
        definitions = self._reuse_definitions()
        return {
            f"reuse_{statistic}_vs_{base_name}": self.get_histogram_definition(
                event_data_column=() if isinstance(bin_edges, tuple) else None,
                histogram=None,
                bin_edges=bin_edges,
                title=f"Triggered reuse {statistic}",
                axis_titles=[*axis_titles, label],
                suffix="",
                is_1d=not isinstance(bin_edges, tuple),
                plot_scales=plot_scales,
            )
            for statistic, label in _REUSE_STAT_LABELS.items()
            for base_name, (bin_edges, axis_titles, plot_scales) in definitions.items()
        }

    def _accumulate_reuse_histograms(self, event_data, triggered_data):
        """Accumulate reuse summary statistics into their histogram definitions."""
        if not self._can_accumulate_reuse_histograms(event_data, triggered_data):
            return

        try:
            reuse_counts = self._triggered_reuse_counts(triggered_data)
            energy = np.asarray(event_data.simulated_energy, dtype=float)
            core_distance = np.asarray(event_data.core_distance_shower, dtype=float)
            angular_distance = np.asarray(triggered_data.angular_distance, dtype=float)
        except AttributeError, TypeError, ValueError:
            return
        values_by_base = {
            "energy": energy,
            "core_distance": core_distance,
            "angular_distance": angular_distance,
            "core_distance_vs_energy": (core_distance, energy),
            "angular_distance_vs_energy": (angular_distance, energy),
        }
        definitions = self._reuse_definitions()

        for statistic in _REUSE_STAT_LABELS:
            for base_name, values in values_by_base.items():
                histogram_name = f"reuse_{statistic}_vs_{base_name}"
                spec = self._fill_state.histogram_specs.get(histogram_name)
                if spec is None:
                    continue
                bin_edges = definitions[base_name][0]
                accumulator = self._fill_state.reuse_stat_accumulators.setdefault(
                    histogram_name,
                    self._create_reuse_stat_accumulator(bin_edges),
                )
                self._update_reuse_stat_accumulator(accumulator, values, reuse_counts, bin_edges)
                self.histograms[histogram_name] = self._create_histogram(
                    spec, self._finalize_reuse_statistic(accumulator, statistic)
                )

    @staticmethod
    def _can_accumulate_reuse_histograms(event_data, triggered_data):
        """Return whether the required inputs for reuse summaries are available."""
        required_event_attrs = (
            "file_id",
            "shower_id",
            "simulated_energy",
            "core_distance_shower",
        )
        required_triggered_attrs = ("file_id", "shower_id", "angular_distance")
        return (
            event_data is not None
            and triggered_data is not None
            and all(hasattr(event_data, attr) for attr in required_event_attrs)
            and all(hasattr(triggered_data, attr) for attr in required_triggered_attrs)
        )

    @staticmethod
    def _triggered_reuse_counts(triggered_data):
        """Return triggered reuse count per triggered event row."""
        triggered_keys = np.column_stack(
            (
                np.asarray(triggered_data.file_id, dtype=np.int64),
                np.asarray(triggered_data.shower_id, dtype=np.int64),
            )
        )
        _, inverse, counts = np.unique(
            triggered_keys, axis=0, return_inverse=True, return_counts=True
        )
        return counts[inverse].astype(float)

    def _create_reuse_stat_accumulator(self, bin_edges):
        """Return empty accumulation arrays for one reuse-statistic histogram."""
        shape = (
            tuple(len(edges) - 1 for edges in bin_edges)
            if isinstance(bin_edges, tuple)
            else (len(bin_edges) - 1,)
        )
        return {
            "count": np.zeros(shape, dtype=int),
            "sum": np.zeros(shape, dtype=float),
            "sum_sq": np.zeros(shape, dtype=float),
            "max": np.full(shape, np.nan, dtype=float),
        }

    def _update_reuse_stat_accumulator(self, accumulator, values, reuse_counts, bin_edges):
        """Update one reuse-statistic accumulator with one dataset (1D or 2D values)."""
        value_arrays = values if isinstance(values, tuple) else (values,)
        edge_arrays = bin_edges if isinstance(bin_edges, tuple) else (bin_edges,)
        valid = np.isfinite(reuse_counts)
        index_arrays = []
        for value, edges, size in zip(value_arrays, edge_arrays, accumulator["count"].shape):
            value = fold_edge_rounding(value, edges)
            indices = np.digitize(value, edges) - 1
            indices[value == edges[-1]] = size - 1
            valid &= np.isfinite(value) & (indices >= 0) & (indices < size)
            index_arrays.append(indices)
        self._accumulate_reuse_bin_values(
            accumulator, [indices[valid] for indices in index_arrays], reuse_counts[valid]
        )

    @staticmethod
    def _accumulate_reuse_bin_values(accumulator, index_arrays, reuse_counts):
        """Update count, sum, sum-of-squares, and max for addressed bins."""
        reuse_counts = np.asarray(reuse_counts, dtype=float)
        positive = reuse_counts > 0.0
        if not np.any(positive):
            return

        shape = accumulator["count"].shape
        flat_indices = np.ravel_multi_index(
            tuple(np.asarray(indices, dtype=np.int64)[positive] for indices in index_arrays),
            shape,
        )
        values = reuse_counts[positive]
        flat_size = int(np.prod(shape, dtype=np.int64))

        accumulator["count"] += np.bincount(flat_indices, minlength=flat_size).reshape(shape)
        accumulator["sum"] += np.bincount(
            flat_indices, weights=values, minlength=flat_size
        ).reshape(shape)
        accumulator["sum_sq"] += np.bincount(
            flat_indices, weights=values**2, minlength=flat_size
        ).reshape(shape)
        np.fmax.at(accumulator["max"].reshape(-1), flat_indices, values)

    @staticmethod
    def _finalize_reuse_statistic(accumulator, statistic):
        """Return finalized reuse statistic values from accumulation arrays."""
        count = accumulator["count"]
        result = np.full(count.shape, np.nan, dtype=float)
        valid = count > 0

        if statistic == "mean":
            result[valid] = accumulator["sum"][valid] / count[valid]
            return result
        if statistic == "max":
            result[valid] = accumulator["max"][valid]
            return result
        if statistic == "std":
            mean = np.zeros(count.shape, dtype=float)
            mean[valid] = accumulator["sum"][valid] / count[valid]
            variance = np.zeros(count.shape, dtype=float)
            variance[valid] = accumulator["sum_sq"][valid] / count[valid] - mean[valid] ** 2
            result[valid] = np.sqrt(np.maximum(variance[valid], 0.0))
            return result

        raise ValueError(f"Unsupported reuse statistic: {statistic}")

    def get_histogram_definition(
        self,
        event_data_column=None,
        event_data=None,
        histogram=None,
        bin_edges=None,
        title=None,
        axis_titles=None,
        suffix=None,
        is_1d=True,
        plot_scales=None,
    ):
        """Return a single histogram definition (histogram is None until filled)."""
        edges = [bin_edges] if is_1d else list(bin_edges)
        if histogram is not None and not isinstance(histogram, Histogram):
            histogram = Histogram.from_edges(edges, values=histogram)
        return {
            "histogram": histogram,
            "edges": edges,
            "event_data_column": event_data_column,
            "event_data": event_data,
            "1d": is_1d,
            "title": title,
            "title_fontsize": "xx-small",
            "axis_titles": axis_titles,
            "suffix": suffix,
            "plot_scales": plot_scales,
        }

    @staticmethod
    def _event_values(data):
        """Return the event columns filling a histogram, or None without event data."""
        if data["event_data"] is None:
            return None
        if data["1d"]:
            event_data_list, columns = [data["event_data"]], [data["event_data_column"]]
        else:
            event_data_list, columns = data["event_data"], data["event_data_column"]
        if any(event_data is None for event_data in event_data_list):
            return None
        return [
            fold_edge_rounding(getattr(event_data, column_name), edges)
            for event_data, column_name, edges in zip(event_data_list, columns, data["edges"])
        ]

    def _fill_histogram_and_bin_edges(self, name, data):
        """
        Fill histogram and bin edges into the histogram dictionary.

        Adds to existing histogram if present, otherwise initializes it.
        """
        values = self._event_values(data)
        if values is None:
            return
        histogram = self.histograms.get(name)
        if histogram is None:
            histogram = self._create_histogram(data)
            self.histograms[name] = histogram
        histogram.fill(*values)

    @staticmethod
    def _create_histogram(definition, values=None):
        """Create a histogram with physical metadata from its fill definition."""
        return Histogram.from_edges(
            definition["edges"],
            values=values,
            axis_names=definition.get("axis_names"),
            axis_units=definition.get("axis_units"),
        )

    def calculate_efficiency_data(self):
        """
        Calculate efficiency histograms (triggered divided by simulated).

        Assumes that for each histogram with simulated events, there is a
        corresponding histogram with triggered events.

        Returns
        -------
        dict
            Dictionary containing the efficiency histograms.
        """
        if not self._has_triggered_data():
            return None

        eff_histograms = {}
        for name, mc_hist in self.histograms.items():
            if not name.endswith("_mc"):
                continue

            base_name = name[:-3]
            trig_hist = self.histograms.get(base_name)
            if trig_hist is None:
                continue

            if mc_hist.shape != trig_hist.shape:
                self._logger.warning(
                    f"Shape mismatch for {base_name} and {name}, skipping efficiency calculation."
                )
                continue

            eff_histograms[f"{base_name}_eff"] = trig_hist.efficiency(mc_hist)

        self.histograms.update(eff_histograms)
        return eff_histograms

    @property
    def energy_bins(self):
        """
        Return bins for the energy histogram.

        Use logarithmically spaced interior edges with the configured bins per decade.
        Bound the first and last bins by the energies recorded in the simulation metadata.
        A mono-energetic simulation (equal bounds) gets one bin of the configured
        logarithmic width centred on its energy.

        Returns
        -------
        np.ndarray            Array of energy bin edges in TeV.
        """
        if "energy" in self.loaded_bin_edges:
            return self.loaded_bin_edges["energy"]

        energy_min = self.file_info.get("energy_min", 1.0e-3 * u.TeV).to("TeV").value
        energy_max = self.file_info.get("energy_max", 1.0e3 * u.TeV).to("TeV").value
        if 0 < energy_min == energy_max < np.inf:
            half_width = 0.5 / self.energy_bins_per_decade
            return energy_min * np.array([10.0**-half_width, 10.0**half_width])
        if not 0 < energy_min < energy_max < np.inf:
            raise ValueError("Simulation energy bounds must be finite, positive and increasing.")

        lower_decade = np.floor(np.log10(energy_min))
        upper_decade = np.ceil(np.log10(energy_max))
        n_bins = int((upper_decade - lower_decade) * self.energy_bins_per_decade)
        edges = np.logspace(lower_decade, upper_decade, n_bins + 1)
        interior_edges = edges[(edges > energy_min) & (edges < energy_max)]
        return np.concatenate(([energy_min], interior_edges, [energy_max]))

    @property
    def core_distance_bins(self):
        """
        Return bins for the core distance histogram.

        CORSIKA CSCAT ('core_scatter_max') is defined in the shower plane.
        """
        if "core_distance" in self.loaded_bin_edges:
            return self.loaded_bin_edges["core_distance"]

        core_min_value = self.file_info.get("core_scatter_min")
        core_max_value = self.file_info.get("core_scatter_max")
        core_min = (core_min_value if core_min_value is not None else 0.0 * u.m).to("m").value
        core_max = (core_max_value if core_max_value is not None else 1.0e5 * u.m).to("m").value
        if self.core_distance_bin_width is not None:
            width = self.core_distance_bin_width.to_value(u.m)
            lower = np.floor(core_min / width) * width
            upper = np.ceil(core_max / width) * width
            bin_count = max(int(np.ceil((upper - lower) / width)), 1)
            return lower + np.arange(bin_count + 1) * width
        return np.linspace(core_min, core_max, self.core_distance_bin_count)

    @property
    def view_cone_bins(self):
        """
        Return bins for the viewcone histogram.

        Off-axis point sources have a single bin of the configured width (default 0.5 deg)
        centred on the source offset, or starting at 0 deg for offsets below half the width.
        """
        if "viewcone" in self.loaded_bin_edges:
            return self.loaded_bin_edges["viewcone"]

        source_offset = self._fill_state.source_offset
        if source_offset is not None and source_offset > _SOURCE_OFFSET_TOLERANCE:
            return self._source_offset_bin(source_offset)

        viewcone_min = self.file_info.get("viewcone_min", 0.0 * u.deg).to("deg").value
        viewcone_max = self.file_info.get("viewcone_max", 20.0 * u.deg).to("deg").value

        # avoid zero-width bins
        if viewcone_min == viewcone_max:
            viewcone_max = viewcone_min + 0.5

        if self.angular_distance_bin_width is not None:
            return self._fixed_width_bins(
                viewcone_min,
                viewcone_max,
                self.angular_distance_bin_width.to_value(u.deg),
            )

        return np.linspace(viewcone_min, viewcone_max, self.angular_distance_bin_count)

    def _source_offset_bin(self, source_offset):
        """Return the edges (deg) of the angular-distance bin of an off-axis point source."""
        width = _SOURCE_OFFSET_BIN_WIDTH
        if self.angular_distance_bin_width is not None:
            width = self.angular_distance_bin_width.to_value(u.deg)
        # room on both sides for the spread of the values and the rounding of the bin centre
        if width < 4.0 * _SOURCE_OFFSET_TOLERANCE:
            raise ValueError(
                "angular_distance_bin_width must be at least "
                f"{4.0 * _SOURCE_OFFSET_TOLERANCE} deg for off-axis point sources, got {width} deg"
            )
        centre = round(source_offset, 2)  # same edges for all productions with this offset
        lower = max(centre - 0.5 * width, 0.0)
        return np.array([lower, lower + width])

    @staticmethod
    def _fixed_width_bins(lower_edge, upper_edge, bin_width):
        """Return bin edges from lower to upper edge using fixed-width bins."""
        if upper_edge <= lower_edge:
            upper_edge = lower_edge + bin_width
        bin_count = int(np.floor((upper_edge - lower_edge) / bin_width))
        edges = lower_edge + np.arange(bin_count + 1) * bin_width
        if np.isclose(edges[-1], upper_edge):
            edges[-1] = upper_edge
        elif edges[-1] < upper_edge:
            edges = np.append(edges, upper_edge)
        return edges

    def calculate_cumulative_data(self):
        """
        Calculate cumulative distributions for triggered histograms.

        Returns
        -------
        dict
            Dictionary containing the cumulative histograms.
        """
        if not self._has_triggered_data():
            return None

        cumulative_data = {}

        def add_cumulative(name, hist, **kwargs):
            cumulative_data[f"{name}_cumulative"] = hist.cumulative(**kwargs)

        # 2D histograms vs energy
        for name, hist in self.histograms.items():
            if (
                name.endswith("_vs_energy")
                and not name.endswith("_mc")
                and not name.startswith("reuse_")
            ):
                add_cumulative(name, hist, axis=0, normalize=True)

        # 1D histograms
        for name in ["energy", "core_distance", "angular_distance"]:
            if (hist := self.histograms.get(name)) is not None:
                add_cumulative(name, hist, reverse=name == "energy")

        self.histograms.update(cumulative_data)
        return cumulative_data

    def print_summary(self):
        """
        Print a summary of the histogram statistics.

        Total number of events is retrieved from the 'energy' histograms.
        """
        simulated = self.histograms.get("energy_mc")
        triggered = self.histograms.get("energy")
        total_simulated = np.sum(simulated.values) if simulated is not None else 0
        total_triggered = np.sum(triggered.values) if triggered is not None else 0

        self._logger.info(f"Total simulated events: {total_simulated}")
        self._logger.info(f"Total triggered events: {total_triggered}")
