"""Model data writer module."""

import logging
from pathlib import Path

from astropy.io.registry.base import IORegistryError

import simtools.utils.general as gen
from simtools.data_model import model_schema, product_checksum, validate_data
from simtools.data_model.metadata_collector import MetadataCollector
from simtools.data_model.metadata_keys import OBSERVATORY_KEY
from simtools.io import ascii_handler
from simtools.io.output_paths import OutputPaths
from simtools.runtime.context import RunContext
from simtools.utils import value_conversion

# run-context arguments that identify the producer and the application of a data product
_RUN_CONTEXT_METADATA_KEYS = (
    "user_name user_email user_orcid user_organization _application_description".split()
)


class ModelDataWriter:
    """
    Writer for simulation model data and metadata.

    Parameters
    ----------
    output_file: str
        Name of output file.
    output_file_format: str
        Format of output file.
    output_path: str or Path
        Path to output file.
    """

    def __init__(
        self,
        output_file=None,
        output_file_format=None,
        output_path=None,
        *,
        context=None,
    ):
        """Initialize model data writer."""
        self._logger = logging.getLogger(__name__)
        self.context = context or RunContext.from_environment()
        self.output_label = "default"
        selected_output_path = output_path or self.context.args.get("output_path")
        if selected_output_path is not None:
            paths = OutputPaths(
                output_path=selected_output_path,
                model_path=self.context.paths.model_path,
            )
            self.context = self.context.replace(paths=paths)
        self.io_handler = self.context.paths
        try:
            self.output_file = (
                self.io_handler.get_output_file(
                    file_name=output_file, output_path_label=self.output_label
                )
                if self.output_label in self.io_handler.output_path
                else None
            )
        except TypeError:
            self.output_file = None
        self.output_file_format = self._derive_data_format(output_file_format, self.output_file)

    @staticmethod
    def write_product_data(
        output_file=None,
        metadata=None,
        product_data=None,
        output_file_format="ascii.ecsv",
        validate_schema_file=None,
        metadata_output_file=None,
        context=None,
    ):
        """
        Write model data and metadata (as static method).

        Parameters
        ----------
        output_file: string or Path
            Name of output file (args["output_file"] is used if this parameter is not set).
        metadata: MetadataCollector object
            Metadata to be written.
        product_data: astropy Table
            Model data to be written
        output_file_format: str
            Format of output file.
        validate_schema_file: str
            Schema file used in validation of output data.
        metadata_output_file: str or Path, optional
            Separate output path for application metadata. If omitted, metadata is
            written next to the product data.
        """
        writer = ModelDataWriter(
            output_file=output_file,
            output_file_format=output_file_format,
            context=context,
        )
        skip_output_validation = writer.context.args.get("skip_output_validation", True)
        if validate_schema_file is not None and not skip_output_validation:
            product_data = writer.validate_and_transform(
                product_data_table=product_data,
                validate_schema_file=validate_schema_file,
            )
        writer.write_data(
            metadata=metadata,
            product_data=product_data,
            metadata_output_file=metadata_output_file,
        )

    @staticmethod
    def write_model_record(
        parameter,
        value,
        instrument,
        parameter_version,
        output_file,
        output_path=None,
        metadata_input_dict=None,
        context=None,
        provenance=None,
    ):
        """
        Validate a model parameter value and write it as a model record (JSON).

        The record has the keys ``parameter`` (dotted path), ``instrument``,
        ``parameter_version``, ``schema_version`` (from the path descriptor) and ``value``.
        ``provenance`` (e.g. ``{"activity_id": ...}``) is added if given.

        Parameters
        ----------
        parameter: str
            Dotted parameter path (for example ``telescope.optics.primary.segmented.mirror_panel``).
        value: any
            Record value as defined by the path descriptor.
        instrument: str
            Name of the instrument (array element or site).
        parameter_version: str
            Version of the parameter (semantic version).
        output_file: str
            Name of output file.
        output_path: str or Path
            Path to output file.
        metadata_input_dict: dict
            Input to metadata collector.
        context: RunContext, optional
            Run context.
        provenance: dict, optional
            Provenance of the record.

        Returns
        -------
        dict
            Validated model record.
        """
        writer = ModelDataWriter(
            output_file=output_file,
            output_file_format="json",
            output_path=output_path,
            context=context,
        )
        output_file = writer.io_handler.get_output_file(
            output_file, output_path_label=writer.output_label
        )

        metadata_input_dict = dict(metadata_input_dict or {})
        for key in _RUN_CONTEXT_METADATA_KEYS:
            if metadata_input_dict.get(key) is None and writer.context.args.get(key) is not None:
                metadata_input_dict[key] = writer.context.args[key]
        metadata_input_dict.setdefault("instrument", instrument)
        metadata_input_dict["output_file"] = Path(output_file).name
        metadata_input_dict["output_file_format"] = Path(output_file).suffix.lstrip(".")
        if metadata_input_dict.get("activity_id") is None:
            activity_id = gen.extract_uuid7_from_path(output_file)
            if activity_id is not None:
                metadata_input_dict["activity_id"] = activity_id
        metadata = MetadataCollector(
            args_dict=metadata_input_dict,
            model_parameter_name=parameter,
            context=context,
        )
        unique_id = (
            metadata.get_top_level_metadata().get(OBSERVATORY_KEY, {}).get("product", {}).get("id")
        )

        record = writer.get_model_record(
            parameter, value, instrument, parameter_version, unique_id, provenance=provenance
        )
        output_file = writer.write_model_record_json(output_file, record)
        metadata.set_product_checksum(product_checksum.sha256_of_file(output_file))
        metadata.write(output_file)
        return record

    def get_model_record(
        self, parameter, value, instrument, parameter_version, unique_id=None, provenance=None
    ):
        """
        Build and validate a model record for one parameter path.

        Parameters
        ----------
        parameter: str
            Dotted parameter path.
        value: any
            Record value (validated against the path descriptor).
        instrument: str
            Name of the instrument (array element or site).
        parameter_version: str
            Version of the parameter.
        unique_id: str, optional
            Unique ID of the parameter set (from metadata).
        provenance: dict, optional
            Provenance of the record (added if given).

        Returns
        -------
        dict
            Model record with keys ``parameter``, ``instrument``, ``parameter_version``,
            ``schema_version``, ``value`` (and ``unique_id`` and ``provenance`` if given).

        Raises
        ------
        KeyError
            If no descriptor exists for the parameter path.
        ValueError
            If the value does not match the descriptor.
        """
        self._logger.debug(f"Building model record for {parameter} ({instrument})")
        model_schema.validate_value(parameter, value)
        record = {
            "parameter": parameter,
            "instrument": instrument,
            "parameter_version": parameter_version,
            "schema_version": model_schema.get_descriptor(parameter)["schema_version"],
            "value": value,
        }
        if unique_id is not None:
            record["unique_id"] = unique_id
        if provenance is not None:
            record["provenance"] = provenance
        return record

    def write_model_record_json(self, file_name, record):
        """
        Write a model record to a JSON file.

        Parameters
        ----------
        file_name : str
            Name of output file.
        record : dict
            Model record.

        Returns
        -------
        Path
            Resolved output file path.
        """
        output_file = self.io_handler.get_output_file(
            file_name, output_path_label=self.output_label
        )
        self._logger.info(f"Writing data to {output_file}")
        ascii_handler.write_data_to_file(
            data=record,
            output_file=output_file,
            sort_keys=True,
            numpy_types=True,
        )
        return output_file

    def validate_and_transform(
        self,
        product_data_table=None,
        product_data_dict=None,
        validate_schema_file=None,
    ):
        """
        Validate product data using jsonschema given in metadata.

        If necessary, transform product data to match schema.

        Parameters
        ----------
        product_data_table: astropy Table
            Model data to be validated.
        product_data_dict: dict
            Model data to be validated.
        validate_schema_file: str
            Schema file used in validation of output data.
        is_model_parameter: bool
            True if data describes a model parameter.
        """
        _validator = validate_data.DataValidator(
            schema_file=validate_schema_file,
            data_table=product_data_table,
            data_dict=product_data_dict,
            check_exact_data_type=False,
        )
        return _validator.validate_and_transform()

    def write_data(self, product_data=None, metadata=None, metadata_output_file=None):
        """
        Write model data and metadata.

        Parameters
        ----------
        product_data: astropy Table
            Model data to be written
        metadata: MetadataCollector object
            Metadata to be written.
        metadata_output_file: str or Path, optional
            Separate output path for application metadata. If omitted, metadata is
            written next to the product data.

        Raises
        ------
        FileNotFoundError
            if data writing was not successful.

        """
        if product_data is None:
            return

        explicit_metadata = metadata is not None
        is_table = not isinstance(product_data, dict)
        is_ecsv = is_table and Path(self.output_file).suffix == ".ecsv"
        if metadata is None:
            metadata = MetadataCollector(
                args_dict={
                    **self.context.args,
                    "output_file": Path(self.output_file).name,
                    "output_file_format": Path(self.output_file).suffix.lstrip("."),
                },
                context=self.context,
            )
        if is_ecsv:
            metadata.set_product_checksum(product_checksum.CHECKSUM_PLACEHOLDER)
        if is_table and (explicit_metadata or is_ecsv):
            product_data.meta.update(
                value_conversion.change_dict_keys_case(metadata.get_top_level_metadata(), True)
            )

        self._write_product_data(product_data)
        if is_ecsv:
            metadata.set_product_checksum(product_checksum.write_embedded_sha256(self.output_file))
        else:
            metadata.set_product_checksum(product_checksum.sha256_of_file(self.output_file))
        # embedded metadata (ecsv) is written with the data; sidecars otherwise
        if explicit_metadata or not is_ecsv:
            metadata.write(
                metadata_output_file or self.output_file,
                add_activity_name=True,
            )

    def _write_product_data(self, product_data):
        """Write product data (table or model-parameter dictionary) to the output file."""
        self._logger.info(f"Writing data to {self.output_file}")
        if isinstance(product_data, dict) and Path(self.output_file).suffix == ".json":
            self.write_model_record_json(self.output_file, product_data)
            return
        try:
            product_data.write(self.output_file, format=self.output_file_format, overwrite=True)
        except IORegistryError:
            self._logger.error(f"Error writing model data to {self.output_file}.")
            raise

    @staticmethod
    def _derive_data_format(product_data_format, output_file=None):
        """
        Derive data format and ensure conformance with astropy data format naming.

        If product_data_format is None and output_file is given, derive format
        from output_file suffix.

        Parameters
        ----------
        product_data_format: string
            format identifier

        """
        if product_data_format is None and output_file is not None:
            product_data_format = Path(output_file).suffix.lstrip(".")
        return "ascii.ecsv" if product_data_format == "ecsv" else product_data_format
