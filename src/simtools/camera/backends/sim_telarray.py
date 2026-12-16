"""Camera-model backend of sim_telarray: the sim_telarray camera file of one telescope."""

from pathlib import Path

from simtools.simtel.simtel_config_writer import SimtelConfigWriter


class _TableReader:
    """Give the sim_telarray config writer the table access of a model reader."""

    def __init__(self, read_table):
        self._read_table = read_table

    def get_parameter_table(self, parameter_data):
        """Return the astropy table of a parameter entry."""
        return self._read_table(parameter_data)


class SimtelCameraBackend:
    """
    Write the sim_telarray camera file (``camera-<telescope>.dat``) of one telescope.

    The file is written in the directory of the output path. No settings are needed.
    """

    def write(self, request, output_path):
        """Write the camera file next to ``output_path`` and return its path."""
        writer = SimtelConfigWriter(
            site=None,
            model_version=request.model_version,
            telescope_model_name=request.telescope_name,
            model_reader=_TableReader(request.read_table),
        )
        file_name = writer.write_camera_file(
            request.parameters, output_path, request.telescope_name
        )
        if file_name is None:
            raise ValueError(f"No camera parameters for telescope {request.telescope_name}")
        return Path(output_path).parent / file_name
