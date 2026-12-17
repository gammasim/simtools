import gzip
import logging
from compression import zstd
from pathlib import Path

import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.constants import MODEL_PARAMETER_SCHEMA_PATH
from simtools.testing import assertions

logging.getLogger().setLevel(logging.DEBUG)


@pytest.fixture
def test_yaml_file():
    return MODEL_PARAMETER_SCHEMA_PATH / "num_gains.schema.yml"


@pytest.fixture
def tar_with_log(tmp_test_directory, safe_tar_open):
    """Helper fixture to create tar.gz with log content."""

    def _create_tar(log_content: bytes, filename: str = "test_logs.tar.gz"):
        tmp_path = Path(tmp_test_directory)
        tar_path = tmp_path / filename
        with safe_tar_open(tar_path, "w:gz") as tar:
            log_gz = tmp_path / "test.log.gz"
            with gzip.open(log_gz, "wb") as gz:
                gz.write(log_content)
            tar.add(log_gz, arcname="test.log.gz")
        return tar_path

    return _create_tar


def test_assert_file_type_json(tmp_test_directory, test_yaml_file):
    json_file = tmp_test_directory / "model_parameter.json"
    json_file.write_text('{"value": 1}\n', encoding="utf-8")

    assert assertions.assert_file_type("json", json_file)
    assert not assertions.assert_file_type("json", "tests/unit_tests/resources/does_not_exist.json")
    assert not assertions.assert_file_type("json", test_yaml_file)


def test_assert_file_type_yaml(test_yaml_file):
    assert assertions.assert_file_type("yaml", test_yaml_file)
    assert assertions.assert_file_type("yml", test_yaml_file)
    assert not assertions.assert_file_type(
        "yml", "tests/unit_tests/resources/does_not_exit.schema.yml"
    )

    assert not assertions.assert_file_type(
        "yaml", "tests/unit_tests/resources/telescope_positions-South-ground.ecsv"
    )


def test_assert_file_type_others(caplog):
    with caplog.at_level(logging.INFO):
        assert assertions.assert_file_type(
            "ecsv", "tests/unit_tests/resources/telescope_positions-South-ground.ecsv"
        )
    assert (
        "File type test is checking suffix only for tests/unit_tests/resources/"
        "telescope_positions-South-ground.ecsv (suffix: ecsv)" in caplog.text
    )


def test_assert_fits_tables(tmp_test_directory):
    plain_file = Path(tmp_test_directory) / "output.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU(Table({"value": [1]}), name="TABLE"),
            fits.ImageHDU(name="IMAGE", data=[1, 2]),
        ]
    ).writeto(plain_file)
    output_file = Path(tmp_test_directory) / "output.fits.zst"
    output_file.write_bytes(zstd.compress(plain_file.read_bytes()))
    assert assertions.assert_fits_tables(output_file, ["TABLE"])
    assert assertions.assert_fits_tables(output_file, [])
    with pytest.raises(AssertionError, match=r"missing tables \['MISSING'\]"):
        assertions.assert_fits_tables(output_file, ["TABLE", "MISSING"])
    with pytest.raises(AssertionError, match=r"missing tables \['IMAGE'\]"):
        assertions.assert_fits_tables(output_file, ["IMAGE"])


def test_assert_fits_table_min_rows(tmp_test_directory):
    output_file = tmp_test_directory / "output.fits"
    table = Table({"value": [1, 2]})
    table.meta["EXTNAME"] = "SHOWERS"
    table.write(output_file, format="fits", overwrite=True)
    assert assertions.assert_fits_table_min_rows(output_file, {"SHOWERS": 2})
    assert assertions.assert_fits_table_min_rows(output_file, {"SHOWERS": 1})
    assert assertions.assert_fits_table_min_rows(output_file, {})
    with pytest.raises(
        AssertionError, match=r"'SHOWERS' in .* has 2 row\(s\), expected at least 3"
    ):
        assertions.assert_fits_table_min_rows(output_file, {"SHOWERS": 3})
    with pytest.raises(AssertionError, match="has no table named 'MISSING'"):
        assertions.assert_fits_table_min_rows(output_file, {"MISSING": 1})


def test_assert_fits_table_min_rows_rejects_image_hdu(tmp_test_directory):
    output_file = tmp_test_directory / "image.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(name="IMAGE", data=[1, 2])]).writeto(output_file)
    with pytest.raises(AssertionError, match="entry 'IMAGE' is not a binary table"):
        assertions.assert_fits_table_min_rows(output_file, {"IMAGE": 1})


@pytest.mark.parametrize(
    ("filename", "file_content", "mock_function", "expected_result"),
    [
        ("test.log", "test log content\n", "check_plain_logs", True),
        ("test.log", "test log content\n", "check_plain_logs", False),
        ("test_logs.tar.gz", b"fake tar content", "check_tar_logs", True),
        ("test_logs.tar.gz", b"fake tar content", "check_tar_logs", False),
    ],
)
def test_check_log_files(
    tmp_test_directory, mocker, filename, file_content, mock_function, expected_result
):
    log_file = Path(str(tmp_test_directory)) / filename
    if isinstance(file_content, bytes):
        log_file.write_bytes(file_content)
    else:
        log_file.write_text(file_content)

    mock_check = mocker.patch(f"simtools.testing.assertions.{mock_function}")
    mock_check.return_value = expected_result

    file_test = (
        {"wanted_patterns": ["test"]} if expected_result else {"forbidden_patterns": ["error"]}
    )
    result = assertions.check_log_files(log_file, file_test)

    assert result is expected_result
    mock_check.assert_called_once_with(log_file, file_test)


def test_check_output_from_sim_telarray_no_expected_output(mocker):
    mock_file = Path("test_file.zst")
    file_test = {"some_other_key": "value"}

    result = assertions.check_output_from_sim_telarray(mock_file, file_test)

    assert result is True


@pytest.mark.parametrize(
    ("file_test_config", "expected_result", "check_showers", "event_type"),
    [
        (
            {"expected_sim_telarray_output": {"event_type": "shower", "some_key": "some_value"}},
            True,
            True,
            "shower",
        ),
        ({"expected_sim_telarray_metadata": {"version": "1.0"}}, True, True, "shower"),
        ({"expected_sim_telarray_output": {"event_type": "background"}}, True, False, "background"),
        ({"expected_sim_telarray_output": {"event_type": "shower"}}, False, True, "shower"),
        ({"expected_sim_telarray_output": None}, True, True, "shower"),
    ],
)
def test_check_output_from_sim_telarray(
    mocker, file_test_config, expected_result, check_showers, event_type
):
    mock_file = Path("test_file.zst")

    mock_assert_output = mocker.patch(
        "simtools.simtel.output_validation.assert_expected_sim_telarray_output_and_event_type",
        return_value=expected_result,
    )
    mock_assert_metadata = mocker.patch(
        "simtools.simtel.output_validation.assert_expected_sim_telarray_metadata",
        return_value=True,
    )
    mock_assert_events = mocker.patch(
        "simtools.simtel.output_validation.assert_events_of_type", return_value=True
    )
    mock_assert_showers = mocker.patch(
        "simtools.simtel.output_validation.assert_n_showers_and_energy_range",
        return_value=True,
    )

    result = assertions.check_output_from_sim_telarray(mock_file, file_test_config)

    assert result is expected_result

    if "expected_sim_telarray_output" in file_test_config:
        mock_assert_output.assert_called_once_with(
            file=mock_file,
            expected_sim_telarray_output=file_test_config["expected_sim_telarray_output"],
            event_type=event_type,
        )
        mock_assert_events.assert_not_called()
        if check_showers:
            mock_assert_showers.assert_called_once_with(mock_file)
        else:
            mock_assert_showers.assert_not_called()
    else:
        mock_assert_output.assert_not_called()
        mock_assert_events.assert_called_once_with(mock_file, event_type=event_type)

    if "expected_sim_telarray_metadata" in file_test_config:
        mock_assert_metadata.assert_called_once_with(
            file=mock_file,
            expected_sim_telarray_metadata=file_test_config["expected_sim_telarray_metadata"],
        )
