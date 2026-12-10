import json
from pathlib import Path

import pytest

from simtools.applications import submit_model_parameter_from_external as submit_parameter
from simtools.io.output_paths import OutputPaths
from simtools.runtime.context import RunContext

PARAMETER_NAME = "telescope.position"
INSTRUMENT_NAME = "LSTN-01"
SITE_NAME = "North"
PARAMETER_VERSION = "1.0.1"
VALUE_ARGUMENT = "value"
_METRE_ZERO = {"value": 0.0, "unit": "m"}
POSITION_VALUE = {
    "authoritative": "utm",
    "ground": {
        "frame": "ground",
        "site": "North",
        "x": _METRE_ZERO,
        "y": _METRE_ZERO,
        "z": _METRE_ZERO,
    },
    "utm": {
        "frame": "utm",
        "reference_point": "ground_level",
        "site": "North",
        "x": _METRE_ZERO,
        "y": _METRE_ZERO,
        "z": _METRE_ZERO,
    },
}


def _parse(*arguments):
    parser = submit_parameter.APPLICATION.build_parser()
    return parser.parse_args(
        [
            "--parameter",
            PARAMETER_NAME,
            "--instrument",
            INSTRUMENT_NAME,
            "--site",
            SITE_NAME,
            "--parameter_version",
            PARAMETER_VERSION,
            "--value",
            *arguments,
        ]
    )


def test_value_argument_accepts_json_record_value():
    args = _parse(json.dumps(POSITION_VALUE))

    assert json.loads(args.value[0]) == POSITION_VALUE


def test_main_writes_model_record(tmp_test_directory, model_repository, mocker):
    output_path = Path(tmp_test_directory)
    context = RunContext.from_arguments(
        {
            "parameter": PARAMETER_NAME,
            "instrument": INSTRUMENT_NAME,
            "site": SITE_NAME,
            "parameter_version": PARAMETER_VERSION,
            VALUE_ARGUMENT: [json.dumps(POSITION_VALUE)],
            "output_path": None,
        },
        model_reader=model_repository,
        paths=OutputPaths(output_path=output_path),
    )
    application = mocker.Mock()
    application.start.return_value = context
    mocker.patch.object(submit_parameter, "APPLICATION", application)

    submit_parameter.main()

    written = json.loads(
        (output_path / f"{PARAMETER_NAME}-{PARAMETER_VERSION}.json").read_text(encoding="utf-8")
    )
    assert written["parameter"] == PARAMETER_NAME
    assert written["instrument"] == INSTRUMENT_NAME
    assert written["parameter_version"] == PARAMETER_VERSION
    assert written["schema_version"] == "1.0.0"
    assert written["value"] == POSITION_VALUE


def test_main_rejects_value_not_matching_descriptor(tmp_test_directory, model_repository, mocker):
    context = RunContext.from_arguments(
        {
            "parameter": PARAMETER_NAME,
            "instrument": INSTRUMENT_NAME,
            "site": SITE_NAME,
            "parameter_version": PARAMETER_VERSION,
            VALUE_ARGUMENT: ['{"authoritative": "other"}'],
            "output_path": None,
        },
        model_reader=model_repository,
        paths=OutputPaths(output_path=Path(tmp_test_directory)),
    )
    application = mocker.Mock()
    application.start.return_value = context
    mocker.patch.object(submit_parameter, "APPLICATION", application)

    with pytest.raises(ValueError, match=r"telescope\.position: invalid value"):
        submit_parameter.main()
