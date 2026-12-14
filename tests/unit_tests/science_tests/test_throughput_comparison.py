from simtools.science_tests import throughput_comparison


def test_missing_telescope_is_incomplete():
    result = throughput_comparison._compare_telescope("LSTN-01", {}, {}, {}, {}, None)
    assert result == {"status": "incomplete", "diagnostics": ["Missing baseline or candidate."]}
