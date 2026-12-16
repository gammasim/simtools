"""Exercise the 365 nm flasher relative photon map workflow (obdeect)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from simtools.testing import options


def test_flashcam_dc_illumination(tmp_path, request, simtools_root_path):
    """The map is a per-pixel table, normalized to mean 1 over existing pixels."""
    model_version = request.config.getoption("model_version")
    if model_version and model_version != "8.0.0":
        pytest.skip("The FlashCam illumination workflow uses model 8.0.0")
    model_path = options.get_mirrored_option(request.config, "simulation_models_path")
    git_path = options.get_mirrored_option(request.config, "simulation_models_git_path")
    revision = options.get_mirrored_option(request.config, "simulation_models_git_revision")
    if not model_path and not git_path:
        model_path = Path(simtools_root_path).parent / "simulation-models"
    if model_path:
        model_args = ["--simulation_models_path", str(Path(model_path).resolve())]
    else:
        model_args = ["--simulation_models_git_path", str(Path(git_path).resolve())]
        if revision:
            model_args.extend(["--simulation_models_git_revision", revision])
    environment = os.environ.copy()
    environment["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{environment.get('PATH', '')}"
    config = Path(__file__).parent / "config/derive_flashcam_dc_illumination.yml"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "simtools.applications.run_application",
            "--config_file",
            str(config),
            "--ignore_runtime_environment",
            *model_args,
            "--replace",
            f"__OUTPUT__={tmp_path}",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=simtools_root_path,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "light_source.emission.dc_illumination.relative_photons_at_pixel"
    stem = "light_source.emission.dc_illumination.relative_photons_at_pixel-8.0.0"
    assert (tmp_path / f"{stem}.png").is_file()
    assert (tmp_path / f"{stem}_radial.png").is_file()
    assert (output / f"{stem}.meta.yml").is_file()
    with open(output / f"{stem}.json", encoding="utf-8") as file:
        record = json.load(file)
    table_file = record["value"]["table"]
    assert table_file == "flasher_dc_relative_photons_at_pixel-8.0.0.ecsv"
    table = Table.read(output / table_file, format="ascii.ecsv")
    assert list(table["pixel_id"]) == list(range(1764))
    rates = np.asarray(table["relative_photons"], dtype=float)
    assert np.all(rates >= 0)
    assert np.sum(rates == 0) >= 6
    assert np.mean(rates[rates > 0]) == pytest.approx(1.0)
