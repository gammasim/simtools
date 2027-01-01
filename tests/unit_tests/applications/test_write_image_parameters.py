"""Tests for the write_image_parameters application."""

from simtools.applications import write_image_parameters as application


def test_post_parse(mocker):
    parser = mocker.Mock()

    application._post_parse({"production_path": "p"}, {"output_path": "cli"}, parser)
    application._post_parse({"input_files": ["f"]}, {"output_path": "cli"}, parser)
    parser.error.assert_not_called()

    application._post_parse({"production_path": "p", "require_complete_runs": True}, {}, parser)
    assert parser.error.call_count == 2

    parser.reset_mock()
    application._post_parse({}, {"output_path": "cli"}, parser)
    application._post_parse(
        {"production_path": "p", "input_files": ["f"]}, {"output_path": "cli"}, parser
    )
    assert parser.error.call_count == 2


def test_post_parse_rejects_production_options_with_input_files(mocker):
    parser = mocker.Mock()

    for option, value in (
        ("select", ["configuration.primary=gamma"]),
        ("job_grid_file", "grid.yml"),
        ("require_complete_runs", True),
    ):
        parser.reset_mock()
        application._post_parse(
            {"input_files": ["f"], option: value}, {"output_path": "cli"}, parser
        )
        messages = [call.args[0] for call in parser.error.call_args_list]
        assert any(
            f"--{option} require '--production_path'" in m or f"--{option}," in m for m in messages
        )


def test_main(mocker):
    context = mocker.Mock(args={"production_path": "production"})
    mocker.patch(
        "simtools.application.definition.ApplicationDefinition.start", return_value=context
    )
    write = mocker.patch.object(application.gamma_images, "write_image_parameters")

    application.main()

    write.assert_called_once_with(context.args)
