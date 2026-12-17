# Output Data Formats

simtools workflows exchange structured data products between preparation, production, and
validation steps. This page summarizes the main formats and their typical roles.

## Event-level simulation output

- **EventIO / sim_telarray output** (`.simtel`, often compressed): telescope-level simulated events
  and embedded metadata.
- EventIO output is consumed by downstream CTAO tools and by simtools validation utilities.

## Tabular workflow products

- **ECSV** (`.ecsv`): human-readable tables with units and metadata, used for production grids,
  CORSIKA limits, and statistics summaries.
- **FITS** (`.fits.zst`) for reduced events and trigger histograms. Both use whole-file
  Zstandard compression at level 1. Use `simtools.io.table_handler.open_fits` or decompress
  with `zstd -d` before opening the FITS file with Astropy.

### Reduced events

Each `.reduced_event_data.fits.zst` file contains the binary tables `SHOWERS`, `TRIGGERS`
and `FILE_INFO`. The `file_id` column links event rows to their input file. Column units
are stored in FITS `TUNIT` cards. Named metadata extensions contain a single UTF-8 JSON
byte vector with its byte count in `JSONLEN`.

### Trigger histograms

Each `.trigger_histograms.fits.zst` file contains reference metadata, reference bins,
topology counts, subset histograms and a `METADATA` document. The `HISTOGRAM_INDEX`
binary table pairs each reference ID and histogram name with the extension versions
of its `HISTOGRAM_VALUES` image and ordered `HISTOGRAM_EDGE` images. Axis names and
units are JSON arrays in NumPy axis order or JSON `null` when absent.

## Configuration and parameter files

- **YAML** (`.yml`, `.yaml`): workflow configuration and schema documents.
- **JSON** (`.json`): model-parameter records and machine-oriented interchange products.

## Selection guidance

- Use ECSV when tables need inspection, version control, or manual review.
- Use FITS for large numeric arrays and histogram products.
- Use YAML and JSON for configuration and schema-validated parameter definitions.

For metadata structures attached to these formats, see [Metadata](metadata.md).
