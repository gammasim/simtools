"""Builders for simulation productions: job manifests and job grids."""

from pathlib import Path

import astropy.units as u

from simtools.io.ascii_handler import write_data_to_file
from simtools.production_configuration.jobs_io import serialize_job_grid
from simtools.production_configuration.production_file_selection import SIMULATE_PROD_JOB_METADATA


def write_job_manifest(base, job_name, run_number, he_interaction="qgs3", zenith=None):
    """Write a simulate_prod job directory with (empty) data files and its manifest."""
    base = Path(base)
    job_directory = base / job_name
    job_directory.mkdir()
    data_file = job_directory / f"gamma_run{run_number:06d}.reduced_event_data.fits.zst"
    simtel_file = job_directory / f"gamma_run{run_number:06d}.simtel.zst"
    data_file.touch()
    simtel_file.touch()
    manifest = {
        "schema_name": "simulate_prod_job_metadata",
        "schema_version": "2.0.0",
        "product_type": "simulate_prod_job",
        "job_id": job_name,
        "status": "complete",
        "catalog_metadata": {"runNumber": run_number},
        "configuration": {
            "run_number": run_number,
            "primary": "gamma",
            "site": "North",
            "array_layout_name": "CTAO-North-Alpha",
            "model_version": "7.0.0",
            "simulation_software": ["corsika", "sim_telarray"],
            "corsika_he_interaction": he_interaction,
            "azimuth_angle": {"value": 180.0, "unit": "deg"},
            "zenith_angle": zenith or {"value": 20.0, "unit": "deg"},
            "energy_min": {"value": 0.03, "unit": "TeV"},
            "energy_max": {"value": 300.0, "unit": "TeV"},
            "view_cone_min": {"value": 0.0, "unit": "deg"},
            "view_cone_max": {"value": 10.0, "unit": "deg"},
            "cores_per_shower": 10,
            "core_scatter_max": {"value": 500.0, "unit": "m"},
            "showers_per_run": 100,
            "model_parameter_overrides": {},
            "atmosphere": {},
        },
        "files": {
            "reduced_event_data": [data_file.name],
            "sim_telarray": [simtel_file.name],
        },
    }
    manifest_path = job_directory / SIMULATE_PROD_JOB_METADATA
    write_data_to_file(manifest, manifest_path)
    return manifest_path


def write_production_runs(base, run_numbers, zenith=20.0):
    """Write one job directory for each run number."""
    for run in run_numbers:
        write_job_manifest(base, f"job-{run:06d}", run, zenith={"value": zenith, "unit": "deg"})


def write_job_grid(base, zenith_angles=(20.0,), runs_per_point=5):
    """Write a job grid with consecutive runs (starting at 1) for each zenith angle."""
    rows = [
        {
            "run_number": point * runs_per_point + run + 1,
            "run_index": run,
            "primary": "gamma",
            "azimuth_angle": 180.0 * u.deg,
            "zenith_angle": zenith_angle * u.deg,
            "energy_min": 0.03 * u.TeV,
            "energy_max": 300.0 * u.TeV,
            "cores_per_shower": 10,
            "core_scatter_max": 500.0 * u.m,
            "view_cone_min": 0.0 * u.deg,
            "view_cone_max": 10.0 * u.deg,
            "showers_per_run": 100,
            "nsb_rate": 0.24 / (u.cm**2 * u.ns * u.sr),
            "model_version": "7.0.0",
            "array_layout_name": "CTAO-North-Alpha",
            "corsika_le_interaction": "urqmd",
            "corsika_he_interaction": "qgs3",
        }
        for point, zenith_angle in enumerate(zenith_angles)
        for run in range(runs_per_point)
    ]
    job_grid_file = Path(base) / "job_grid.ecsv"
    serialize_job_grid(
        rows,
        job_grid_file,
        metadata={"site": "North", "simulation_software": ["corsika", "sim_telarray"]},
    )
    return job_grid_file
