"""Camera-model backend of obdeect: the obdeect camera configuration built from the model bundles.

obdeect builds the camera model from the resolved bundles of the telescope and its site
(``obdeect.camera.bundle.camera_model_from_bundle``); simtools only writes the bundles and
passes the settings of the simulation.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from obdeect.camera.bundle import (  # pylint: disable=import-error,no-name-in-module
    camera_model_from_bundle,
)

from simtools.model_repository.obdeect_bundles import site_nsb_scaling, write_telescope_bundles

REQUIRED_SETTINGS = ("analog_step_ns", "trace_start_ns")


class ObdeectCameraBackend:
    """
    Write the obdeect camera configuration (schema ``obdeect.camera.model``) of a telescope.

    Settings of the request: ``analog_step_ns`` and ``trace_start_ns`` (ns, required);
    ``nsb_factor`` (night-sky pixel-rate factor replacing the site value, default None: site
    value); ``nsb_autoscale`` (zenith airmass scaling of the night-sky rates, default True);
    ``ignore_unsupported`` (names of active unsupported features to drop, default none).
    """

    def write(self, request, output_path):
        """Write the camera model to ``output_path`` and return that path."""
        return write_camera_model(self.export(request), output_path)

    def export(self, request):
        """Return the obdeect camera configuration in memory."""
        missing = [name for name in REQUIRED_SETTINGS if name not in request.settings]
        if missing:
            raise ValueError(f"Obdeect camera-model settings are missing: {missing}")
        settings = request.settings
        with TemporaryDirectory(prefix="simtools-obdeect-camera-") as directory:
            telescope_bundle, site_bundle = write_telescope_bundles(
                request.model_version, request.telescope_name, Path(directory) / "bundles"
            )
            model = camera_model_from_bundle(
                telescope_bundle,
                analog_step_ns=settings["analog_step_ns"],
                trace_start_ns=settings["trace_start_ns"],
                site_bundle_dir=site_bundle,
                nsb_scale=_nsb_scale(settings.get("nsb_factor"), site_bundle),
                ignore_unsupported=settings.get("ignore_unsupported", ()),
            )
        if not settings.get("nsb_autoscale", True):
            # Zenith airmass scaling off: airglow fraction 0 (as sim_telarray reads it).
            electronics = model["electronics"]
            electronics["nsb_autoscale_airmass"] = [0.0, electronics["nsb_autoscale_airmass"][1]]
        return model


def _nsb_scale(nsb_factor, site_bundle):
    """Return the obdeect night-sky scale (on the site's rates) of a replacing rate factor."""
    if nsb_factor is None:
        return 1.0
    site_factor = site_nsb_scaling(site_bundle)
    if not site_factor:
        raise ValueError("The site night-sky scaling is zero; a night-sky factor cannot be applied")
    return float(nsb_factor) / site_factor


def write_camera_model(model, path):
    """Write the obdeect camera configuration as JSON (sorted keys, indent 1); return the path."""
    path = Path(path)
    path.write_text(json.dumps(model, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return path
