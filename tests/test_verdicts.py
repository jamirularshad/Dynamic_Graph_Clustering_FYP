import pytest

from dgc.metrics.verdicts import verdict

# The confirmation primary comparison (absolute vs fixed 6%, seeds 301-320).
PRIMARY = {"ci_low": -0.0037, "ci_high": 0.0005, "work_ratio": 0.9377}
# The confirmation secondary comparison (absolute vs fixed 10%).
SECONDARY = {"ci_low": -0.0065, "ci_high": -0.0023, "work_ratio": 0.7707}


def test_superiority_ignores_the_work_tolerance():
    # Regression: the primary was labelled "saves work" by the generic Week 4b rule,
    # although its protocol declared superiority with no work tolerance.
    assert verdict(PRIMARY, "superiority") == "not shown"
    assert verdict(PRIMARY, "either") == "saves work"


def test_superiority_needs_ci_above_zero_and_no_more_work():
    assert verdict({"ci_low": 0.001, "ci_high": 0.01, "work_ratio": 1.0}, "superiority") == (
        "improves quality"
    )
    assert verdict({"ci_low": 0.022, "ci_high": 0.031, "work_ratio": 1.01}, "superiority") == (
        "not shown"
    )


def test_noninferiority():
    assert verdict(SECONDARY, "noninferiority") == "inconclusive"
    assert verdict({"ci_low": -0.004, "ci_high": -0.001, "work_ratio": 0.78}, "noninferiority") == (
        "saves work"
    )
    assert verdict({"ci_low": -0.02, "ci_high": -0.006, "work_ratio": 0.5}, "noninferiority") == (
        "worse"
    )


def test_descriptive_and_unknown():
    assert verdict(PRIMARY, "descriptive") == ""
    with pytest.raises(ValueError):
        verdict(PRIMARY, "equivalence")
