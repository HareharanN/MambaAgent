"""Small-sample statistics for paired binary outcomes, dependency-free.

Every model comparison in this project is paired: both arms attempt the same
tasks. The right test is therefore McNemar's on the discordant pairs, and the
right interval for the difference is one built for paired proportions.

``wilson``
    Score interval for one proportion. Unlike the Wald interval it stays
    inside [0, 1] and keeps its coverage at the sample sizes used here.
``mcnemar_exact``
    Two-sided exact test: under the null the discordant pairs split 50/50.
``paired_diff_ci``
    Newcombe's (1998) method 10 interval for the difference of two paired
    proportions, built from the two Wilson intervals and the correlation
    between arms. It is the interval Newcombe recommends and does not need
    the discordant counts to be large.
"""

from __future__ import annotations

import math

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_diff_ci(a: int, b: int, c: int, d: int,
                   z: float = Z95) -> tuple[float, float, float]:
    """Difference p1 - p2 and its Newcombe method-10 interval.

    ``a`` both succeed, ``b`` only arm 1, ``c`` only arm 2, ``d`` neither.
    """
    n = a + b + c + d
    if n == 0:
        return (0.0, 0.0, 0.0)
    p1, p2 = (a + b) / n, (a + c) / n
    diff = p1 - p2
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom == 0:
        phi = 0.0
    else:
        num: float = a * d - b * c
        if num > 0:
            num = max(num - n / 2, 0.0)
        phi = num / denom
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)
                          + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)
                        + (p2 - l2) ** 2))
    return (diff, max(-1.0, diff - delta), min(1.0, diff + eps))
