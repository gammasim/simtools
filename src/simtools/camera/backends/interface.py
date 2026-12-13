"""Camera-model export: request type, backend contract and backend selection.

A camera-model backend writes the camera model of one telescope in the format of one
simulation software. Callers use only this module; the backend modules are loaded by
name through the simulation software catalog, as the ray-tracing backends are.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from simtools.runtime import software_catalog


@dataclass(frozen=True)
class CameraModelRequest:
    """
    Camera model of one telescope to write.

    Parameters
    ----------
    parameters : Mapping
        Resolved model parameters of the telescope, keyed by name. Each entry has ``value``,
        ``unit``, ``instrument`` and ``parameter_version``.
    read_table : callable
        Function returning an astropy Table for a parameter entry.
    telescope_name : str
        Telescope name.
    model_version : str
        Simulation model version.
    settings : Mapping
        Simulation settings of a backend. A backend reads the keys it needs and ignores the others.
    model : TelescopeModel, optional
        Telescope model of the run (repository and overrides). Backends that build the camera
        from model bundles use it; without it, the bundles come from the environment repository.
    """

    parameters: Mapping[str, Any]
    read_table: Callable
    telescope_name: str
    model_version: str
    settings: Mapping[str, Any] = field(default_factory=dict)
    model: Any = None


class CameraModelBackend(Protocol):
    """Contract implemented by camera-model backends."""

    def write(self, request, output_path):
        """
        Write the camera model of a request.

        A backend with a fixed file name writes that file in the directory of ``output_path``.

        Returns
        -------
        Path
            Path of the written file.
        """


class InMemoryCameraModelBackend(CameraModelBackend, Protocol):
    """Optional backend capability for obtaining a model before writing it."""

    def export(self, request):
        """Return a backend-specific model in memory for the request."""


def get_backend(name):
    """
    Return the camera-model backend class registered under a name.

    Parameters
    ----------
    name : str
        Backend name, as declared in the simulation software catalog.

    Returns
    -------
    type
        Backend class.
    """
    backends = software_catalog.camera_model_backends()
    if name not in backends:
        raise ValueError(
            f"Unknown camera-model backend {name!r}; choose from: {', '.join(backends)}"
        )
    return software_catalog.load_object(backends[name])
