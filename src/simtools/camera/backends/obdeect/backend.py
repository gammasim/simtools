"""Camera-model backend of obdeect: the obdeect camera configuration as JSON."""

from pathlib import Path

from simtools.camera.backends.obdeect import model

REQUIRED_SETTINGS = ("analog_step_ns", "trace_start_ns", "trace_length_ns")


class ObdeectCameraBackend:
    """
    Write the obdeect camera configuration (schema ``obdeect.camera.model``).

    Settings of the request: ``analog_step_ns``, ``trace_start_ns`` and ``trace_length_ns``
    (ns, required) and ``ignore_unsupported`` (optional, names of active unsupported settings).
    """

    def write(self, request, output_path):
        """Write the camera model to ``output_path`` and return that path."""
        model.write_camera_model(self.export(request), output_path)
        return Path(output_path)

    def export(self, request):
        """Return the obdeect camera configuration in memory."""
        missing = [name for name in REQUIRED_SETTINGS if name not in request.settings]
        if missing:
            raise ValueError(f"Obdeect camera-model settings are missing: {missing}")
        return model.export_camera_model(
            request.parameters,
            request.read_table,
            request.telescope_name,
            request.model_version,
            analog_step_ns=request.settings["analog_step_ns"],
            trace_start_ns=request.settings["trace_start_ns"],
            trace_length_ns=request.settings["trace_length_ns"],
            ignore_unsupported=request.settings.get("ignore_unsupported", ()),
        )
