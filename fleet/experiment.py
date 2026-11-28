"""Power of a cluster-randomised coaching trial: branches (clusters) are drawn to coaching or control,
trucks in a branch share the arm, fuel use is the mean L/100 km of each truck over the trial weeks.

Variance of a truck's trial mean, in units of the control mean squared (coefficient of variation):
    cv_between^2 * (icc + (1 - icc) / m)  +  cv_week^2 / (weeks * m)       per branch mean
where m trucks per branch, icc the share of between-truck variance that is between branches, and
cv_week the week-to-week coefficient of variation of one truck. Two-sided z test on the difference
of arm means with k branches per arm. Ported to sim.js and checked against tests/data/power_cases.json.
"""
from __future__ import annotations

import math

from statistics import NormalDist

_N = NormalDist()


def branch_mean_var(cv_between: float, cv_week: float, icc: float, trucks_per_branch: int, weeks: int) -> float:
    m = trucks_per_branch
    return cv_between ** 2 * (icc + (1 - icc) / m) + cv_week ** 2 / (weeks * m)


def power(effect: float, branches_per_arm: int, trucks_per_branch: int, weeks: int,
          cv_between: float, cv_week: float, icc: float, alpha: float = 0.05) -> float:
    v = branch_mean_var(cv_between, cv_week, icc, trucks_per_branch, weeks)
    se = math.sqrt(2 * v / branches_per_arm)
    z = _N.inv_cdf(1 - alpha / 2)
    return _N.cdf(effect / se - z) + _N.cdf(-effect / se - z)


def branches_needed(effect: float, trucks_per_branch: int, weeks: int, cv_between: float, cv_week: float,
                    icc: float, target: float = 0.8, alpha: float = 0.05, max_branches: int = 500) -> int | None:
    for k in range(2, max_branches + 1):
        if power(effect, k, trucks_per_branch, weeks, cv_between, cv_week, icc, alpha) >= target:
            return k
    return None


def weeks_needed(effect: float, branches_per_arm: int, trucks_per_branch: int, cv_between: float,
                 cv_week: float, icc: float, target: float = 0.8, alpha: float = 0.05, max_weeks: int = 104) -> int | None:
    for w in range(1, max_weeks + 1):
        if power(effect, branches_per_arm, trucks_per_branch, w, cv_between, cv_week, icc, alpha) >= target:
            return w
    return None
