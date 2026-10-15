"""Pre-declared verdicts for paired policy comparisons.

Each comparison is judged only by the criterion its protocol declared for it. A row
holds the paired NMI difference (`mean_diff`, `ci_low`, `ci_high`: policy minus
reference, 95% interval over sequences) and `work_ratio` (policy work / reference work).
"""

TOLERANCE = 0.005

CRITERIA = ("superiority", "noninferiority", "either", "descriptive")


def verdict(row: dict, criterion: str, tolerance: float = TOLERANCE) -> str:
    """Label one comparison under its declared criterion.

    - superiority: "improves quality" if the policy uses no more work and the CI lies
      above 0; otherwise "not shown". No work tolerance applies.
    - noninferiority: "saves work" if the policy uses less work and the CI lower bound
      is above -tolerance; "worse" if the CI lies below -tolerance; else "inconclusive".
    - either: the Week 4b rule, which declared both outcomes for every comparison.
    - descriptive: no verdict (for example the offline random-timing control).
    """
    lower, upper, ratio = row["ci_low"], row["ci_high"], row["work_ratio"]
    if criterion == "superiority":
        return "improves quality" if ratio <= 1 and lower > 0 else "not shown"
    if criterion == "noninferiority":
        if ratio < 1 and lower > -tolerance:
            return "saves work"
        return "worse" if upper < -tolerance else "inconclusive"
    if criterion == "either":
        if ratio < 1 and lower > -tolerance:
            return "saves work"
        if ratio <= 1 and lower > 0:
            return "improves quality"
        return "worse" if upper < -tolerance else "inconclusive"
    if criterion == "descriptive":
        return ""
    raise ValueError(f"unknown criterion {criterion!r}; expected one of {CRITERIA}")
