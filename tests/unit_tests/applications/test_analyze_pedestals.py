from unittest.mock import MagicMock

from simtools.applications import analyze_pedestals


def test_main(mocker):
    context = MagicMock()
    context.args = {"simtel_files": ["a.simtel.zst"], "telescope": "LSTN-01"}
    application = mocker.patch.object(analyze_pedestals, "APPLICATION")
    application.start.return_value = context
    analyze = mocker.patch.object(analyze_pedestals.pedestals, "analyze")

    analyze_pedestals.main()

    analyze.assert_called_once_with(
        ["a.simtel.zst"], "LSTN-01", context.paths.get_output_directory.return_value
    )
