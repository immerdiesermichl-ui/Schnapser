"""Run many Bummerls in parallel between two agents (batched for the network)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import Bummerl
from .match_value import deal_utility


@dataclass
class Trajectories:
    """Decisions made by one learning agent, plus the deal reward they led to."""
    obs: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    action: list = field(default_factory=list)
    prob: list = field(default_factory=list)
    reward: list = field(default_factory=list)


def play_bummerls(agent_a, agent_b, n_pairs: int, seed: int, learner=None,
                  max_deals: int | None = None, reward: str = "points"):
    """Play 2*n_pairs Bummerls; each seed is played twice with seats swapped
    (duplicate format), which removes most of the card luck from comparisons.

    Returns (wins_a, wins_b, trajectories or None, deal_stats).
    If `learner` is one of the agents (a NetBot), its decisions are recorded.
    reward: "points" = signed game points / 3; "bummerl" = 2 * P(win Bummerl after the deal) - 1.
    """
    games, seats = [], []
    for k in range(n_pairs):
        for swap in (False, True):
            games.append(Bummerl(seed=seed + k, first_forehand=0, max_deals=max_deals))
            seats.append((agent_b, agent_a) if swap else (agent_a, agent_b))
    traj = Trajectories() if learner is not None else None
    pending: dict[tuple[int, int], list[int]] = {}  # (game, player) -> indices in traj for current deal
    stats = {"deals": 0, "game_points_a": 0, "game_points_b": 0}
    active = list(range(len(games)))
    while active:
        groups: dict[int, list[int]] = {}
        for gi in active:
            g = games[gi]
            agent = seats[gi][g.deal.to_move]
            groups.setdefault(id(agent), []).append(gi)
        for _, gis in groups.items():
            agent = seats[gis[0]][games[gis[0]].deal.to_move]
            items = [(games[gi].deal, games[gi].deal.to_move, games[gi].remaining) for gi in gis]
            acts = agent.act_batch(items)
            record = agent is learner
            if record:
                obs, mask, probs = agent.last
            for j, (gi, a) in enumerate(zip(gis, acts)):
                d = games[gi].deal
                p = d.to_move
                if record and mask[j].sum() > 1:
                    pending.setdefault((gi, p), []).append(len(traj.action))
                    traj.obs.append(obs[j]); traj.mask.append(mask[j])
                    traj.action.append(a); traj.prob.append(probs[j, a])
                    traj.reward.append(0.0)
                d.step(a)
        still = []
        for gi in active:
            g = games[gi]
            d = g.deal
            if d.done:
                stats["deals"] += 1
                winner_agent = seats[gi][d.winner]
                if winner_agent is agent_a:
                    stats["game_points_a"] += d.game_points
                else:
                    stats["game_points_b"] += d.game_points
                for p in (0, 1):
                    idxs = pending.pop((gi, p), None)
                    if idxs:
                        if reward == "bummerl":
                            r = 2 * deal_utility(d.winner, d.game_points, p, g.remaining, d.forehand) - 1
                        else:
                            r = (d.game_points if d.winner == p else -d.game_points) / 3.0
                        for i in idxs:
                            traj.reward[i] = r
                g.advance()
            if not g.done:
                still.append(gi)
        active = still
    wins_a = wins_b = 0
    for gi, g in enumerate(games):
        if g.winner is None:
            continue
        if seats[gi][g.winner] is agent_a:
            wins_a += 1
        else:
            wins_b += 1
    return wins_a, wins_b, traj, stats
