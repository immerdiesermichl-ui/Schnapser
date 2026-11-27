"""Bummerl win probability for every match score.

A deal ends with one player winning 1, 2 or 3 game points. Given how often that
happens for the forehand and the dealer between two equal players, dynamic
programming yields W[a][b][f] = probability that a player who still needs `a`
points beats an opponent who needs `b`, when the player is forehand (f=1) or
dealer (f=0) in the next deal. Forehand alternates every deal.

The AI uses W to value a deal outcome by its effect on winning the Bummerl
instead of by raw game points (e.g. at 1:6 a safe point beats a risky three).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models",
                    "match_table.json")

# default outcome distribution (overwritten by models/match_table.json if present)
# keys: "forehand"/"dealer" -> {"win1","win2","win3","lose1","lose2","lose3"}
_DIST = None
_TABLE = None


def _load():
    global _DIST, _TABLE
    if _TABLE is not None:
        return
    if os.path.exists(PATH):
        with open(PATH) as f:
            data = json.load(f)
        _DIST = data["outcomes"]
    else:
        even = {"win1": 0.18, "win2": 0.22, "win3": 0.10, "lose1": 0.18, "lose2": 0.22, "lose3": 0.10}
        _DIST = {"forehand": even, "dealer": even}
    _TABLE = build_table(_DIST)


def build_table(dist) -> dict:
    @lru_cache(maxsize=None)
    def w(a: int, b: int, f: int) -> float:
        d = dist["forehand" if f else "dealer"]
        total = 0.0
        for k in (1, 2, 3):
            pw, pl = d[f"win{k}"], d[f"lose{k}"]
            total += pw * (1.0 if a - k <= 0 else w(a - k, b, 1 - f))
            total += pl * (0.0 if b - k <= 0 else w(a, b - k, 1 - f))
        return total

    return {(a, b, f): w(a, b, f) for a in range(1, 8) for b in range(1, 8) for f in (0, 1)}


def win_prob(a: int, b: int, forehand_next: bool) -> float:
    """P(win Bummerl) needing `a` vs opponent needing `b` before the next deal."""
    if a <= 0:
        return 1.0
    if b <= 0:
        return 0.0
    _load()
    return _TABLE[(a, b, int(forehand_next))]


def deal_utility(winner: int, game_points: int, p: int, remaining, deal_forehand: int) -> float:
    """Bummerl win probability for player p after a finished deal (remaining = before the deal)."""
    rem = list(remaining)
    rem[winner] -= game_points
    return win_prob(rem[p], rem[1 - p], forehand_next=(1 - deal_forehand) == p)


def estimate(agent, pairs: int = 2000, seed: int = 31_000) -> dict:
    """Measure the deal outcome distribution by forehand/dealer from self-play."""
    from .engine import Bummerl

    counts = {"forehand": {}, "dealer": {}}
    games = [Bummerl(seed=seed + i, first_forehand=i % 2) for i in range(pairs)]
    for g in games:
        while not g.done:
            d = g.deal
            while not d.done:
                d.step(agent.act_batch([(d, d.to_move, g.remaining)])[0])
            fh = d.forehand
            key = f"win{d.game_points}" if d.winner == fh else f"lose{d.game_points}"
            counts["forehand"][key] = counts["forehand"].get(key, 0) + 1
            key = f"win{d.game_points}" if d.winner != fh else f"lose{d.game_points}"
            counts["dealer"][key] = counts["dealer"].get(key, 0) + 1
            g.advance()
    out = {}
    for role, c in counts.items():
        n = sum(c.values())
        out[role] = {k: c.get(k, 0) / n for k in ("win1", "win2", "win3", "lose1", "lose2", "lose3")}
    return out
