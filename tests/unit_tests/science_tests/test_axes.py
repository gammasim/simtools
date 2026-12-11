import pytest

from simtools.science_tests import axes

CHAIN = ["corsika", "corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
SWAPPED_CHAIN = [
    "corsika",
    "corsika_to_stream",
    "obdeect_optics",
    "obdeect_atmosphere",
    "obdeect_camera",
]


def _provenance(**overrides):
    base = {
        "simtools": "0.10.0",
        "simulation_software": list(CHAIN),
        "models_revision": "abc123",
        "model_version": "6.0.0",
        "interaction_model": "default",
    }
    base.update(overrides)
    return base


def test_axes_constant():
    assert axes.AXES == (
        "simtools",
        "simulation_software",
        "models_revision",
        "model_version",
        "interaction_model",
    )


def test_single_axis_difference_is_ok():
    result = axes.check_single_axis(
        _provenance(), _provenance(models_revision="def456"), "models_revision"
    )

    assert result["ok"] is True
    assert result["differing"] == ["models_revision"]
    assert result["unknown"] == []
    assert "models_revision" in result["message"]


def test_two_axes_differing_is_rejected():
    result = axes.check_single_axis(
        _provenance(),
        _provenance(models_revision="def456", model_version="6.1.0"),
        "models_revision",
    )

    assert result["ok"] is False
    assert result["differing"] == ["model_version", "models_revision"]
    assert result["unknown"] == []


def test_identical_with_declared_none_is_ok():
    result = axes.check_single_axis(_provenance(), _provenance(), None)

    assert result["ok"] is True
    assert result["differing"] == []
    assert result["unknown"] == []


def test_difference_with_declared_none_is_rejected():
    result = axes.check_single_axis(_provenance(), _provenance(simtools="0.11.0"), None)

    assert result["ok"] is False
    assert result["differing"] == ["simtools"]


def test_declared_axis_not_differing_is_rejected():
    result = axes.check_single_axis(_provenance(), _provenance(), "simtools")

    assert result["ok"] is False
    assert result["differing"] == []


def test_unknown_axis_is_reported_and_rejected():
    candidate = _provenance(models_revision="def456")
    del candidate["interaction_model"]

    result = axes.check_single_axis(_provenance(), candidate, "models_revision")

    assert result["ok"] is False
    assert result["unknown"] == ["interaction_model"]
    assert "interaction_model" in result["differing"]


def test_none_value_counts_as_unknown():
    baseline = _provenance(model_version=None)

    assert axes.unknown_axes(baseline, _provenance()) == ["model_version"]
    assert "model_version" in axes.differing_axes(baseline, _provenance())


def test_unknown_declared_axis_is_rejected():
    baseline = _provenance()
    del baseline["models_revision"]

    result = axes.check_single_axis(baseline, _provenance(), "models_revision")

    assert result["ok"] is False
    assert result["differing"] == ["models_revision"]
    assert result["unknown"] == ["models_revision"]
    assert "unknown value" in result["message"]


def test_both_sides_unknown_is_differing_and_unknown():
    baseline = _provenance()
    candidate = _provenance()
    del baseline["simtools"]
    del candidate["simtools"]

    assert axes.differing_axes(baseline, candidate) == ["simtools"]
    assert axes.unknown_axes(baseline, candidate) == ["simtools"]


def test_chain_swap_is_one_declared_axis():
    result = axes.check_single_axis(
        _provenance(),
        _provenance(simulation_software=list(SWAPPED_CHAIN)),
        "simulation_software",
    )

    assert result["ok"] is True
    assert result["differing"] == ["simulation_software"]


def test_list_order_difference_counts_as_differing():
    reordered = _provenance(simulation_software=list(reversed(CHAIN)))

    assert axes.differing_axes(_provenance(), reordered) == ["simulation_software"]
    assert axes.unknown_axes(_provenance(), reordered) == []


def test_tuple_and_list_with_same_order_are_equal():
    candidate = _provenance(simulation_software=tuple(CHAIN))

    assert axes.differing_axes(_provenance(), candidate) == []


def test_differing_axes_sorted():
    candidate = _provenance(model_version="6.1.0", simtools="0.11.0", interaction_model="other")

    assert axes.differing_axes(_provenance(), candidate) == [
        "interaction_model",
        "model_version",
        "simtools",
    ]


def test_unknown_declared_axis_raises():
    with pytest.raises(ValueError, match="Unknown provenance axis 'not_an_axis'"):
        axes.check_single_axis(_provenance(), _provenance(), "not_an_axis")


def test_unknown_entry_in_declared_list_raises():
    with pytest.raises(ValueError, match="Unknown provenance axis 'not_an_axis'"):
        axes.check_single_axis(_provenance(), _provenance(), ["simtools", "not_an_axis"])


def test_declared_axes_as_string_is_one_element_list():
    assert axes.declared_axes("models_revision") == ["models_revision"]
    assert axes.declared_axes(None) == []
    assert axes.declared_axes(("simtools", "models_revision")) == [
        "models_revision",
        "simtools",
    ]


def test_string_declared_axis_matches_list_of_one():
    candidate = _provenance(models_revision="def456")
    as_string = axes.check_single_axis(_provenance(), candidate, "models_revision")
    as_list = axes.check_single_axis(_provenance(), candidate, ["models_revision"])

    assert as_string == as_list


def test_list_of_declared_axes_that_all_differ_is_ok():
    candidate = _provenance(
        simtools="0.41.0",
        simulation_software=list(SWAPPED_CHAIN),
        models_revision="def456",
    )
    result = axes.check_single_axis(
        _provenance(),
        candidate,
        ["simtools", "simulation_software", "models_revision"],
    )

    assert result["ok"] is True
    assert result["differing"] == ["models_revision", "simtools", "simulation_software"]
    assert result["message"] == (
        "Only the declared axes ['models_revision', 'simtools', 'simulation_software'] differ."
    )


def test_list_with_extra_differing_axis_is_rejected():
    candidate = _provenance(simtools="0.41.0", models_revision="def456", model_version="8.1.0")
    result = axes.check_single_axis(_provenance(), candidate, ["simtools", "models_revision"])

    assert result["ok"] is False
    assert result["differing"] == ["model_version", "models_revision", "simtools"]
    assert "undeclared axis 'model_version' differs" in result["message"]


def test_list_with_declared_unchanged_axis_is_rejected():
    candidate = _provenance(simtools="0.41.0")
    result = axes.check_single_axis(_provenance(), candidate, ["simtools", "models_revision"])

    assert result["ok"] is False
    assert result["differing"] == ["simtools"]
    assert "declared axis 'models_revision' did not change" in result["message"]


def test_tuple_of_declared_axes_is_accepted():
    result = axes.check_single_axis(
        _provenance(),
        _provenance(interaction_model="qgs3/urqmd"),
        ("interaction_model",),
    )

    assert result["ok"] is True
    assert result["differing"] == ["interaction_model"]


def test_schema_axes_match_provenance_registry():
    from simtools.data_model import schema

    release_schema = schema.load_schema("science_tests/release.schema.yml", "latest")
    assert set(release_schema["definitions"]["ProvenanceAxis"]["enum"]) == set(axes.AXES)


@pytest.mark.parametrize("declared", ["simtools", ["simtools", "model_version"]])
def test_release_schema_accepts_single_and_multiple_axes(declared):
    from simtools.science_tests import definitions

    definitions.validate_config(
        {"release_label": "v1", "required_sites": ["north"], "declared_axis": declared},
        "release.schema.yml",
    )
