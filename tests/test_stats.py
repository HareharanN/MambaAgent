"""Paired statistics used to compare the two model arms.

The McNemar cases are the ones already reported in the journal (§20.11,
§20.12, §21.3), so this implementation agrees with every p-value published so
far from the same data.
"""

import pytest

from mambaagent.evals.stats import mcnemar_exact, paired_diff_ci, wilson


@pytest.mark.parametrize("b,c,p", [
    (18, 20, 0.871),   # HumanEvalFix final, Codestral vs Qwen
    (21, 30, 0.262),   # HumanEvalFix turn 1
    (16, 9, 0.230),    # feedback gain
    (10, 7, 0.629),    # RepoBench retrieve vs truncate
    (9, 6, 0.607),     # RepoBench gold vs retrieve k=1
    (8, 2, 0.109),     # Qwen 4K vs 8K
])
def test_mcnemar_matches_published_values(b, c, p):
    assert round(mcnemar_exact(b, c), 3) == p


def test_mcnemar_edge_cases():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(37, 7) < 0.0001
    assert mcnemar_exact(5, 5) == 1.0


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and round(hi, 4) == 0.2775
    lo, hi = wilson(5, 10)
    assert round(lo, 4) == 0.2366 and round(hi, 4) == 0.7634
    assert wilson(0, 0) == (0.0, 0.0)


def test_paired_ci_contains_the_estimate_and_stays_in_range():
    for a, b, c, d in [(30, 10, 5, 18), (0, 3, 0, 60), (63, 0, 0, 0), (10, 0, 12, 41)]:
        diff, lo, hi = paired_diff_ci(a, b, c, d)
        n = a + b + c + d
        assert diff == pytest.approx((b - c) / n)
        assert -1.0 <= lo <= diff <= hi <= 1.0


@pytest.mark.parametrize("cells,interval", [
    # Newcombe (1998), Stat Med 17:2873-2890, Tables II-III, method 10.
    ((36, 12, 2, 0), (0.0569, 0.3404)),
    ((36, 14, 0, 0), (0.1528, 0.4167)),
    ((2, 97, 1, 0), (0.8721, 0.9854)),
    ((0, 30, 0, 0), (0.8395, 1.0)),
    ((54, 0, 0, 0), (-0.0664, 0.0664)),
])
def test_paired_ci_reproduces_newcombe_1998(cells, interval):
    _, lo, hi = paired_diff_ci(*cells)
    assert (round(lo, 4), round(hi, 4)) == interval


def test_paired_ci_reduces_to_the_independent_interval_when_uncorrelated():
    """With ad == bc (phi = 0) method 10 is Newcombe's independent hybrid
    score interval; the values were checked against statsmodels'
    confint_proportions_2indep(method="newcomb")."""
    assert tuple(round(x, 4) for x in paired_diff_ci(4, 2, 6, 3)[1:]) == (-0.5381, 0.0813)
    assert tuple(round(x, 4) for x in paired_diff_ci(20, 5, 8, 2)[1:]) == (-0.2783, 0.1149)


def test_paired_ci_excludes_zero_only_for_a_clear_difference():
    _, lo, _ = paired_diff_ci(20, 15, 1, 27)
    assert lo > 0
    _, lo, hi = paired_diff_ci(20, 5, 4, 34)
    assert lo < 0 < hi
