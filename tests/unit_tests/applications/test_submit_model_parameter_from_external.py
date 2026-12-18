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
ACTIVITY_ID = "01a1d4ab-310b-770d-9c6c-63a507e80182"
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
            "activity_id": ACTIVITY_ID,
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
        (output_path / "telescope" / "position" / f"position-{PARAMETER_VERSION}.json").read_text(
            encoding="utf-8"
        )
    )
    assert written["parameter"] == PARAMETER_NAME
    assert written["instrument"] == INSTRUMENT_NAME
    assert written["parameter_version"] == PARAMETER_VERSION
    assert written["schema_version"] == "1.0.0"
    assert written["value"] == POSITION_VALUE
    assert written["provenance"] == {"activity_id": ACTIVITY_ID}


def _field_context(model_repository, output_path, **overrides):
    arguments = {
        "parameter": PARAMETER_NAME,
        "instrument": INSTRUMENT_NAME,
        "site": SITE_NAME,
        "parameter_version": PARAMETER_VERSION,
        VALUE_ARGUMENT: ['{"unit": "m", "value": 3.5}'],
        "field": "ground.x",
        "model_version": "8.0.0",
        "activity_id": ACTIVITY_ID,
        "output_path": None,
    }
    arguments.update(overrides)
    return RunContext.from_arguments(
        arguments,
        model_reader=model_repository,
        paths=OutputPaths(output_path=output_path),
    )


def test_main_field_mode_replaces_field_of_base_record(
    tmp_test_directory, model_repository, model_version, mocker
):
    model_repository.set_record(INSTRUMENT_NAME, PARAMETER_NAME, POSITION_VALUE)
    output_path = Path(tmp_test_directory)
    context = _field_context(model_repository, output_path, model_version=model_version)
    application = mocker.Mock()
    application.start.return_value = context
    mocker.patch.object(submit_parameter, "APPLICATION", application)

    submit_parameter.main()

    written = json.loads(
        (output_path / "telescope" / "position" / f"position-{PARAMETER_VERSION}.json").read_text(
            encoding="utf-8"
        )
    )
    expected = json.loads(json.dumps(POSITION_VALUE))
    expected["ground"]["x"] = {"unit": "m", "value": 3.5}
    assert written["value"] == expected
    assert written["provenance"] == {"activity_id": ACTIVITY_ID}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_version": None}, "requires --model_version"),
        ({"model_version": ["8.0.0", "8.0.1"]}, "exactly one --model_version"),
        ({"field": "ground.x", "parameter": "telescope.optics.primary.reflectivity"}, "not set"),
    ],
)
def test_main_field_mode_rejects_missing_base(
    tmp_test_directory, model_repository, mocker, overrides, message
):
    model_repository.set_record(INSTRUMENT_NAME, PARAMETER_NAME, POSITION_VALUE)
    context = _field_context(model_repository, Path(tmp_test_directory), **overrides)
    application = mocker.Mock()
    application.start.return_value = context
    mocker.patch.object(submit_parameter, "APPLICATION", application)

    with pytest.raises(ValueError, match=message):
        submit_parameter.main()


def test_main_rejects_value_not_matching_descriptor(tmp_test_directory, model_repository, mocker):
    context = RunContext.from_arguments(
        {
            "parameter": PARAMETER_NAME,
            "instrument": INSTRUMENT_NAME,
            "site": SITE_NAME,
            "parameter_version": PARAMETER_VERSION,
            VALUE_ARGUMENT: ['{"authoritative": "other"}'],
            "activity_id": ACTIVITY_ID,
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


def test_main_field_mode_copies_referenced_tables(
    tmp_test_directory, model_repository, model_version, mocker, make_ecsv
):
    table_text = make_ecsv({"time": ("ns", [0.0, 1.0]), "amplitude": (None, [0.0, 1.0])})
    model_repository.set_record(
        INSTRUMENT_NAME,
        "telescope.camera.signal_chain.pulse_shape",
        {"table": "pulse.ecsv"},
        assets={"pulse.ecsv": table_text},
    )
    output_path = Path(tmp_test_directory)
    context = _field_context(
        model_repository,
        output_path,
        parameter="telescope.camera.signal_chain.pulse_shape",
        field="table",
        model_version=model_version,
        **{VALUE_ARGUMENT: ['"pulse.ecsv"']},
    )
    application = mocker.Mock()
    application.start.return_value = context
    mocker.patch.object(submit_parameter, "APPLICATION", application)

    submit_parameter.main()

    directory = output_path / "telescope" / "camera" / "signal_chain" / "pulse_shape"
    assert (directory / "pulse.ecsv").read_text(encoding="utf-8") == table_text
    written = json.loads(
        (directory / f"pulse_shape-{PARAMETER_VERSION}.json").read_text(encoding="utf-8")
    )
    assert written["value"] == {"table": "pulse.ecsv"}
