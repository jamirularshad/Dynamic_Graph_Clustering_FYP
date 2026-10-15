import math

import numpy as np
import pytest

from dgc.methods import dygmf as D
from dgc.methods.budget import BudgetRule, capped, median_mad_count, past_quantile_count

N = 100  # active nodes in the unit tests


def rule(name, **kwargs):
    settings = dict(mu=0.16, min_fraction=0.02, max_fraction=0.6, mad_k=2.0, quantile=0.84)
    return BudgetRule(name, window=kwargs.pop("window", 3), **(settings | kwargs))


def low_change(rng):
    return rng.random(N) * 0.1


def test_caps_clip_to_declared_fractions():
    assert capped(0, N, 0.02, 0.6) == 2
    assert capped(90, N, 0.02, 0.6) == 60
    assert capped(30, N, 0.02, 0.6) == 30


def test_fixed_rule_is_the_published_budget_and_ignores_caps():
    budget = rule("fixed", max_fraction=0.1).budget(np.zeros(N - 5), n_active=N, t=1)
    assert budget.raw_candidates == budget.requested == math.ceil(0.16 * N)


def test_uniform_scores_under_median_mad_give_no_candidates_but_min_cap_applies():
    """Every score equal: MAD = 0, so strict > admits nothing, however large the scores."""
    scores = np.full(N, 7.0)
    assert median_mad_count(scores, k=2.0) == 0
    budget = rule("median_mad").budget(scores, n_active=N, t=1)
    assert budget.raw_candidates == 0
    assert budget.requested == 2  # ceil(0.02 * 100): the minimum cap still updates nodes


def test_median_mad_picks_outliers():
    scores = np.r_[np.zeros(90), np.full(10, 5.0)] + np.linspace(0, 0.01, N)
    assert median_mad_count(scores, k=2.0) == 10


def test_past_calibrated_responds_to_a_uniform_jump_after_low_change():
    """Low-change history, then every score jumps above the historical threshold."""
    rng = np.random.default_rng(0)
    past = rule("past_calibrated")
    for _ in range(3):
        past.budget(low_change(rng), n_active=N, t=1)
    jump = past.budget(np.full(N, 1.0), n_active=N, t=1)
    assert jump.raw_candidates == N
    assert jump.requested == 60  # max cap
    # median/MAD sees the same uniform jump as "no outliers"
    assert rule("median_mad").budget(np.full(N, 1.0), n_active=N, t=1).raw_candidates == 0


def test_past_calibrated_sustained_high_change_is_recorded_not_asserted_away():
    """Under sustained high change the history adapts and the rule stops responding.
    This is the documented weakness of past calibration; the test pins the behaviour."""
    rng = np.random.default_rng(1)
    past = rule("past_calibrated", window=3)
    for _ in range(3):
        past.budget(low_change(rng), n_active=N, t=1)
    raw = [past.budget(1.0 + low_change(rng), n_active=N, t=1).raw_candidates for _ in range(5)]
    assert raw[0] == N  # responds to the onset
    assert all(r < 0.3 * N for r in raw[3:])  # history now holds only high scores
    assert raw[3] == pytest.approx((1 - 0.84) * N, abs=8)  # back to the quantile's share


def test_past_calibrated_without_history_requests_the_fixed_budget():
    budget = rule("past_calibrated").budget(np.ones(N), n_active=N, t=1)
    assert budget.raw_candidates == math.ceil(0.16 * N)
    assert past_quantile_count(np.ones(3), [], 0.5) is None


def test_scores_join_history_only_after_the_budget():
    past = rule("past_calibrated")
    past.budget(np.zeros(N), n_active=N, t=1)
    assert len(past.history) == 1
    assert past.budget(np.ones(N), n_active=N, t=1).raw_candidates == N  # judged against zeros


def test_unknown_rule_and_bad_caps_rejected():
    with pytest.raises(ValueError):
        rule("nope")
    with pytest.raises(ValueError):
        rule("median_mad", min_fraction=0.5, max_fraction=0.1)
    with pytest.raises(ValueError):
        D.DyGMFConfig(budget="nope")


@pytest.fixture(scope="module")
def data():
    from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate

    return generate(SyntheticConfig(5, 30, 5, 0.35, 0.02, 0.05, [ScheduledEvent(3, "birth")]), 4)


@pytest.mark.parametrize("budget", ["median_mad", "past_calibrated"])
def test_dygmf_reports_budget_fields(data, budget):
    snapshots, _ = data
    core = D.DyGMFCore(
        D.DyGMFConfig(r=10, n_iter=10, k_max=8, scorer="profile", budget=budget), seed=1
    )
    first = core.process(snapshots[0], None)
    assert first.raw_candidates is None and first.cap_exception is None
    for snap in snapshots[1:]:
        result = core.process(snap, None)
        n = len(snap.nodes)
        assert result.raw_candidates is not None and result.requested_budget is not None
        assert math.ceil(0.02 * n) <= result.requested_budget <= math.floor(0.6 * n)
        assert result.actual_budget == len(result.selected) <= result.requested_budget
        assert result.cap_exception is False  # births here are 30 of 150+ nodes


def test_cap_exception_when_mandatory_nodes_exceed_the_max_cap(data):
    snapshots, _ = data
    core = D.DyGMFCore(
        D.DyGMFConfig(r=10, n_iter=10, k_max=8, scorer="profile", max_fraction=0.1), seed=1
    )
    for snap in snapshots[:3]:
        core.process(snap, None)
    result = core.process(snapshots[3], None)  # a 30-node birth among ~180 nodes
    assert result.cap_exception is True


def test_absolute_rule_keeps_zeros_out_and_falls_to_the_minimum_cap():
    tau = 0.05
    absolute = rule("absolute", tau=tau)
    all_zero = absolute.budget(np.zeros(N), n_active=N, t=1)
    assert (all_zero.raw_candidates, all_zero.requested) == (0, 2)
    few_small = np.r_[np.zeros(90), np.full(10, 0.01)]
    assert absolute.budget(few_small, n_active=N, t=2).raw_candidates == 0
    jump = absolute.budget(np.full(N, 0.5), n_active=N, t=3)
    assert (jump.raw_candidates, jump.requested) == (N, 60)
    # sustained large scores keep being selected: no history to adapt to
    assert absolute.budget(np.full(N, 0.5), n_active=N, t=4).raw_candidates == N


def test_past_absolute_never_exceeds_past_calibrated_and_respects_tau():
    rng = np.random.default_rng(2)
    past, both = rule("past_calibrated"), rule("past_absolute", tau=0.08)
    for t in range(1, 8):
        scores = low_change(rng) * (5 if t == 5 else 1)
        a, b = past.budget(scores, N, t), both.budget(scores, N, t)
        assert b.raw_candidates <= a.raw_candidates
        assert b.raw_candidates <= int((scores > 0.08).sum())
    assert rule("past_absolute", tau=0.08).budget(np.zeros(N), N, 1).raw_candidates == 0


def test_replay_requests_the_schedule_without_caps():
    replay = rule("replay", schedule={1: 0, 2: 90})
    assert replay.budget(np.ones(N), N, 1).requested == 0
    assert replay.budget(np.ones(N), N, 2).requested == 90
    assert replay.budget(np.ones(N), N, 3).requested == 0
    with pytest.raises(ValueError):
        rule("replay")


def test_recompute_breakdown_adds_up_and_reports_coordinates(data):
    snapshots, _ = data
    core = D.DyGMFCore(D.DyGMFConfig(r=10, n_iter=10, k_max=8, scorer="profile"), seed=1)
    core.process(snapshots[0], None)
    for snap in snapshots[1:]:
        result = core.process(snap, None)
        d = result.diagnostics
        assert d["n_mandatory"] + d["n_selected"] + d["n_landmark_only"] == len(
            result.updated_nodes
        )
        assert 0 <= d["anchor_fraction"] <= 1 and 0 <= d["score_zero_frac"] <= 1
        assert d["coord_cosine_matched"] >= d["coord_cosine"] - 1e-9


def test_coordinate_agreement_detects_permuted_axes():
    rng = np.random.default_rng(0)
    old = rng.random((30, 5)) ** 4
    same = D.coordinate_agreement(old, old)
    assert same["coord_cosine"] == pytest.approx(1) == same["coord_cosine_matched"]
    permuted = D.coordinate_agreement(old, old[:, [1, 2, 3, 4, 0]])
    assert permuted["coord_cosine"] < 0.8 and permuted["coord_cosine_matched"] == pytest.approx(1)


def test_budget_policy_does_not_shift_other_random_choices(data):
    """Per-phase streams: two budgets give the same landmarks at every snapshot."""
    snapshots, _ = data
    cfg = dict(r=10, n_iter=10, k_max=8, scorer="profile")
    a = D.DyGMFCore(D.DyGMFConfig(**cfg, mu=0.05), seed=3)
    b = D.DyGMFCore(D.DyGMFConfig(**cfg, mu=0.5), seed=3)
    for snap in snapshots:
        a.process(snap, None)
        b.process(snap, None)
        assert a.prev is not None and b.prev is not None
        assert np.array_equal(a.prev.landmarks, b.prev.landmarks)


def test_replay_schedule_accepts_string_keys_from_overrides():
    replay = rule("replay", schedule={"3": "7"})
    assert replay.budget(np.ones(N), N, 3).requested == 7
