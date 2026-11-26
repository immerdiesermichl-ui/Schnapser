"""Elo ratings: batch fit (Bradley-Terry) for the league, incremental update for humans."""
from __future__ import annotations

import math


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400))


def update(ra: float, rb: float, score_a: float, k: float = 32) -> float:
    """New rating of A after a game against B (score_a: 1 win, 0 loss)."""
    return ra + k * (score_a - expected(ra, rb))


def fit(names: list[str], results: list[tuple[str, str, int, int]], anchor: str,
        anchor_elo: float = 1000.0, prior: float = 0.5, iters: int = 2000) -> dict[str, float]:
    """Maximum-likelihood Elo from (a, b, wins_a, wins_b) results via the MM algorithm.

    `prior` adds that many virtual wins each way per pairing so a 200:0 result does
    not push a rating to infinity.
    """
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    wins = [0.0] * k
    games: dict[tuple[int, int], float] = {}
    for a, b, wa, wb in results:
        i, j = idx[a], idx[b]
        wins[i] += wa + prior
        wins[j] += wb + prior
        key = (min(i, j), max(i, j))
        games[key] = games.get(key, 0.0) + wa + wb + 2 * prior
    gamma = [1.0] * k
    for _ in range(iters):
        denom = [0.0] * k
        for (i, j), n in games.items():
            s = n / (gamma[i] + gamma[j])
            denom[i] += s
            denom[j] += s
        new = [wins[i] / denom[i] if denom[i] > 0 else gamma[i] for i in range(k)]
        g = math.exp(sum(math.log(x) for x in new) / k)
        delta = max(abs(math.log(new[i] / g) - math.log(gamma[i])) for i in range(k))
        gamma = [x / g for x in new]
        if delta < 1e-9:
            break
    elo = [400 * math.log10(x) for x in gamma]
    off = anchor_elo - elo[idx[anchor]]
    return {n: elo[idx[n]] + off for n in names}
