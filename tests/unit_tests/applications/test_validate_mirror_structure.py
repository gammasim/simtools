from pathlib import Path
from types import SimpleNamespace

from astropy.table import Table

from simtools.applications import validate_mirror_structure as app


def test_main_writes_results(tmp_test_directory, mocker):
    output = Path(tmp_test_directory) / "out"
    context = SimpleNamespace(
        args={"site": "North", "telescope": "MSTN-01", "model_version": "8.0.0"},
        model_reader=None,
        paths=SimpleNamespace(get_output_directory=lambda: output),
    )
    mocker.patch.object(app, "APPLICATION", start=mocker.Mock(return_value=context))
    model = mocker.patch.object(app, "TelescopeModel")
    mocker.patch.object(
        app.mirror_structure,
        "evaluate",
        return_value=({"telescope": "MSTN-01"}, Table({"wavelength": [300.0]})),
    )

    app.main()

    assert model.call_args.kwargs["telescope_name"] == "MSTN-01"
    assert (output / "mirror_structure_summary_MSTN-01.yml").is_file()
