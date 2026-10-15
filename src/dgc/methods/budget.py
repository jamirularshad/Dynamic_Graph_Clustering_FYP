"""Update budgets: how many score-selected nodes to update at a snapshot (E4).

A rule turns the scores of the selectable (non-mandatory) nodes, and for past
calibration their earlier scores, into a raw candidate count; caps then bound it to
[min_fraction, max_fraction] of the active nodes. All three numbers are logged so
responsiveness can be checked.

- "fixed": always ceil(mu * n_active), the published DyG-MF setting. No caps.
- "median_mad": candidates are nodes with score > median + k * MAD of the current
  scores (the original proposal's rule). If every score is equal, MAD is 0 and the
  strict inequality admits no node, however large the scores are.
- "past_calibrated": candidates are nodes whose score exceeds the q-quantile of the
  scores pooled over the previous `window` snapshots. It responds when scores rise
  above their recent past; under sustained high change the history catches up and
  the count falls back. With no history yet it requests the fixed budget.
- "absolute": candidates are nodes whose score exceeds a fixed level tau, calibrated
  beforehand on validation sequences without membership change. It can fall to the
  minimum cap when scores stay small, which a relative rule cannot.
- "past_absolute": candidates must exceed both the past quantile and tau. For the same
  scores and history it never selects more than "past_calibrated".
- "replay": requests a given count per snapshot (`schedule[t]`), with no caps. It is an
  offline control: a schedule taken from a finished run, e.g. with its counts permuted,
  keeps the total budget and changes only its timing.

Zero scores are kept as they are: with tau > 0 an exact zero is never a candidate.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

BUDGET_RULES = ("fixed", "median_mad", "past_calibrated", "absolute", "past_absolute", "replay")


@dataclass(frozen=True)
class Budget:
    """Candidate count from the rule, and the count requested after caps."""

    raw_candidates: int
    requested: int


def capped(raw: int, n: int, min_fraction: float, max_fraction: float) -> int:
    """Clip a candidate count to [ceil(min_fraction * n), floor(max_fraction * n)]."""
    low = math.ceil(min_fraction * n)
    high = max(low, math.floor(max_fraction * n))
    return min(max(raw, low), high)


def median_mad_count(scores: np.ndarray, k: float) -> int:
    """Number of scores strictly above median + k * median absolute deviation."""
    if len(scores) == 0:
        return 0
    median = np.median(scores)
    mad = np.median(np.abs(scores - median))
    return int((scores > median + k * mad).sum())


def past_threshold(history: list[np.ndarray], q: float) -> float | None:
    """The q-quantile of the pooled history; None if there is no history."""
    pooled = [h for h in history if len(h)]
    if not pooled:
        return None
    return float(np.quantile(np.concatenate(pooled), q))


def past_quantile_count(scores: np.ndarray, history: list[np.ndarray], q: float) -> int | None:
    """Number of scores above the q-quantile of the pooled history; None if no history."""
    threshold = past_threshold(history, q)
    return None if threshold is None else int((scores > threshold).sum())


class BudgetRule:
    """Stateful budget rule; call `budget` once per snapshot after the first."""

    def __init__(
        self,
        rule: str,
        mu: float,
        min_fraction: float,
        max_fraction: float,
        mad_k: float,
        quantile: float,
        window: int,
        tau: float = 0.0,
        schedule: dict[int, int] | None = None,
    ):
        if rule not in BUDGET_RULES:
            raise ValueError(f"unknown budget rule {rule!r}; known: {list(BUDGET_RULES)}")
        if not 0 <= min_fraction <= max_fraction <= 1:
            raise ValueError("need 0 <= min_fraction <= max_fraction <= 1")
        self.rule, self.mu = rule, mu
        self.min_fraction, self.max_fraction = min_fraction, max_fraction
        if rule == "replay" and schedule is None:
            raise ValueError("the replay rule needs a schedule")
        self.mad_k, self.quantile, self.tau = mad_k, quantile, tau
        # keys may arrive as strings from YAML/JSON overrides
        self.schedule = {int(t): int(c) for t, c in (schedule or {}).items()}
        self.history: deque[np.ndarray] = deque(maxlen=window)

    def budget(self, scores: np.ndarray, n_active: int, t: int) -> Budget:
        """Budget for the selectable nodes' `scores` at snapshot t with `n_active` nodes.

        The scores join the history only after the budget is computed.
        """
        raw = self._raw(scores, n_active, t)
        self.history.append(np.asarray(scores, dtype=float))
        if self.rule in ("fixed", "replay"):
            return Budget(raw_candidates=raw, requested=raw)
        return Budget(raw, capped(raw, n_active, self.min_fraction, self.max_fraction))

    def _raw(self, scores: np.ndarray, n_active: int, t: int) -> int:
        fixed = math.ceil(self.mu * n_active)
        if self.rule == "fixed":
            return fixed
        if self.rule == "replay":
            return self.schedule.get(t, 0)
        if self.rule == "median_mad":
            return median_mad_count(scores, self.mad_k)
        if self.rule == "absolute":
            return int((scores > self.tau).sum())
        past = list(self.history)
        if self.rule == "past_absolute":
            threshold = past_threshold(past, self.quantile)
            if threshold is None:
                return min(fixed, int((scores > self.tau).sum()))
            return int((scores > max(threshold, self.tau)).sum())
        counted = past_quantile_count(scores, past, self.quantile)
        return fixed if counted is None else counted
