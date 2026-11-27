"""Lookahead search for the AI.

* While the talon is open (hidden cards exist): determinized Monte-Carlo search.
  Sample `worlds` deals consistent with everything the AI knows (own hand, played
  cards, shown marriages/turn-up, voids proven by forced following), play every
  legal move in every world, finish each game with the trained network for both
  sides, and pick the move with the best average result in game points.
* Once the talon is exhausted every card is known: solve the rest of the deal
  exactly with alpha-beta minimax.
"""
from __future__ import annotations

import random

import numpy as np

from .encode import encode, legal_mask
from .engine import N_CARDS, Deal, MELD, value, suit
from .match_value import deal_utility
from .inference import resample, world_weights
from .net import PolicyValueNet


def sample_world(d: Deal, p: int, rng: random.Random) -> Deal:
    """A copy of d with the opponent's hand and the talon order re-sampled."""
    o = 1 - p
    known = set(d.known[o])
    excluded = set(d.hands[p]) | d.played | known
    if d.lead_card is not None:
        excluded.add(d.lead_card)
    if d.trump_card is not None:
        excluded.add(d.trump_card)
    unknown = [c for c in range(N_CARDS) if c not in excluded]
    need = len(d.hands[o]) - len(known)
    allowed = [c for c in unknown if c not in d.forbidden[o]]
    if len(allowed) < need:  # should not happen; fall back to ignoring inferences
        allowed = unknown
    rng.shuffle(allowed)
    opp = list(known) + allowed[:need]
    rest = allowed[need:] + [c for c in unknown if c not in allowed]
    rng.shuffle(rest)
    w = d.clone()
    w.hands[o] = opp
    w.stock = rest
    assert len(w.stock) == len(d.stock)
    return w


def outcome(d: Deal, p: int) -> int:
    return d.game_points if d.winner == p else -d.game_points


def _order(d: Deal, acts):
    # strong cards and melds first -> earlier alpha-beta cutoffs
    return sorted(acts, key=lambda a: -(value(a % 20) + (30 if MELD <= a < 40 else 0)))


def minimax(d: Deal, p: int, alpha: float = -4, beta: float = 4, util=None,
            lo: float = -3, hi: float = 3) -> float:
    """Exact value of a perfect-information position for player p.

    `util(d)` scores a finished deal (default: signed game points); lo/hi are its bounds.
    """
    if d.done:
        return outcome(d, p) if util is None else util(d)
    acts = _order(d, d.legal_actions())
    if d.to_move == p:
        best = -1e9
        for a in acts:
            c = d.clone(); c.step(a)
            v = minimax(c, p, alpha, beta, util, lo, hi)
            if v > best:
                best = v
            alpha = max(alpha, v)
            if alpha >= beta or best >= hi:
                break
        return best
    best = 1e9
    for a in acts:
        c = d.clone(); c.step(a)
        v = minimax(c, p, alpha, beta, util, lo, hi)
        if v < best:
            best = v
        beta = min(beta, v)
        if alpha >= beta or best <= lo:
            break
    return best


def rollout(net: PolicyValueNet, sims: list[tuple[Deal, list[int]]]) -> None:
    """Play all simulated deals to the end with the greedy network (batched)."""
    active = [i for i, (d, _) in enumerate(sims) if not d.done]
    while active:
        obs = np.stack([encode(sims[i][0], sims[i][0].to_move, sims[i][1]) for i in active])
        mask = np.stack([legal_mask(sims[i][0]) for i in active])
        probs, _ = net.forward(obs, mask)
        acts = probs.argmax(axis=1)
        nxt = []
        for i, a in zip(active, acts):
            d = sims[i][0]
            d.step(int(a))
            if not d.done:
                nxt.append(i)
        active = nxt


class SearchBot:
    """Network + lookahead. `worlds` = sampled deals per decision."""

    def __init__(self, net: PolicyValueNet, name: str = "Search", worlds: int = 32, seed: int = 0,
                 exact_endgame: bool = True, objective: str = "points", inference: int = 0):
        """objective: "points" maximises expected game points per deal;
        "bummerl" maximises the probability of winning the Bummerl (match score aware)."""
        self.net = net
        self.objective = objective
        self.inference = inference  # >0: draw inference*worlds candidates, weight by opponent's play
        self.name = name
        self.worlds = worlds
        self.rng = random.Random(seed)
        self.exact_endgame = exact_endgame
        self.record = False
        self.last = None

    def analyze(self, d: Deal, p: int, rem, worlds: int | None = None) -> dict:
        """Evaluate every legal move for player p, using only p's information.

        Returns {"policy": {a: prob}, "values": {a: expected game points}, "method": ...}.
        """
        acts = d.legal_actions()
        prior = self._prior(d, p, rem)
        policy = {a: float(prior[a]) for a in acts}
        values: dict[int, float] = {}
        util, lo, hi = self._util(p, rem, d.forehand)
        if d.talon_size() == 0:
            w = sample_world(d, p, self.rng)
            for a in acts:
                c = w.clone(); c.step(a)
                values[a] = float(minimax(c, p, -1e9, 1e9, util, lo, hi))
            top = max(values.values())
            winners = [a for a in acts if values[a] == top]
            best = {a: (1 / len(winners) if a in winners else 0.0) for a in acts}
            return {"policy": policy, "values": values, "best_share": best, "confidence": best,
                    "method": "exact – all cards known", "objective": self.objective}
        n = worlds or self.worlds
        sims = []
        for w in self._worlds(d, p, rem, n):
            for a in acts:
                c = w.clone(); c.step(a)
                sims.append((c, rem))
        rollout(self.net, sims)
        res = np.array([util(s) for s, _ in sims], dtype=float).reshape(n, len(acts))
        is_best = res == res.max(axis=1, keepdims=True)
        share = (is_best / is_best.sum(axis=1, keepdims=True)).mean(axis=0)
        values = {a: float(res[:, i].mean()) for i, a in enumerate(acts)}
        best = {a: float(share[i]) for i, a in enumerate(acts)}
        # confidence: how often each move has the best average when the sampled
        # deals are re-drawn (bootstrap); close calls come out near 50:50
        brng = np.random.default_rng(self.rng.randrange(1 << 30))
        idx = brng.integers(0, n, size=(500, n))
        means = res[idx].mean(axis=1)  # (500, moves)
        top = means >= means.max(axis=1, keepdims=True) - 1e-9
        conf_arr = (top / top.sum(axis=1, keepdims=True)).mean(axis=0)
        conf = {a: float(conf_arr[i]) for i, a in enumerate(acts)}
        return {"policy": policy, "values": values, "best_share": best, "confidence": conf,
                "method": f"{n} sampled deals", "objective": self.objective}

    def _worlds(self, d: Deal, p: int, rem, n: int) -> list[Deal]:
        if self.inference <= 0:
            return [sample_world(d, p, self.rng) for _ in range(n)]
        cands = [sample_world(d, p, self.rng) for _ in range(n * self.inference)]
        w = world_weights(self.net, d, p, cands, rem, self.rng)
        return resample(cands, w, n, self.rng)

    def _util(self, p, rem, forehand):
        """Scoring function for finished deals from p's view, and its bounds."""
        if self.objective == "points":
            return (lambda d: outcome(d, p)), -3.0, 3.0
        rem = list(rem)
        table = {}
        for w in (0, 1):
            for k in (1, 2, 3):
                table[(w, k)] = deal_utility(w, k, p, rem, forehand)
        return (lambda d: table[(d.winner, d.game_points)]), min(table.values()), max(table.values())

    def _prior(self, d, p, rem):
        probs, _ = self.net.forward(encode(d, p, rem)[None], legal_mask(d)[None])
        return probs[0]

    def act_batch(self, items):
        out: list[int | None] = [None] * len(items)
        sims, owners = [], []  # owners: (item index, action, player)
        utils = {}
        for k, (d, p, rem) in enumerate(items):
            acts = d.legal_actions()
            if len(acts) == 1:
                out[k] = acts[0]
                continue
            if self.exact_endgame and d.talon_size() == 0:
                w = sample_world(d, p, self.rng)  # the only consistent world
                prior = self._prior(d, p, rem)
                util, ulo, uhi = self._util(p, rem, d.forehand)
                best = None
                # best net-prior move first; later moves only need to beat it strictly
                for a in sorted(acts, key=lambda a: -prior[a]):
                    c = w.clone(); c.step(a)
                    alpha = -1e9 if best is None else best[0]
                    v = minimax(c, p, alpha, 1e9, util, ulo, uhi)
                    if best is None or v > best[0]:
                        best = (v, a)
                    if v >= uhi:
                        break
                out[k] = best[1]
                continue
            for w in self._worlds(d, p, rem, self.worlds):
                for a in acts:
                    c = w.clone(); c.step(a)
                    sims.append((c, rem))
                    owners.append((k, a, p))
                if k not in utils:
                    utils[k] = self._util(p, rem, d.forehand)[0]
        if sims:
            rollout(self.net, sims)
            totals: dict[int, dict[int, float]] = {}
            for (k, a, p), (d, _) in zip(owners, sims):
                totals.setdefault(k, {}).setdefault(a, 0.0)
                totals[k][a] += utils[k](d)
            for k, t in totals.items():
                d, p, rem = items[k]
                prior = self._prior(d, p, rem)
                out[k] = max(t, key=lambda a: t[a] + 1e-6 * prior[a])  # prior only breaks ties
        if self.record:
            # expose decisions like NetBot does, so play_bummerls can record them
            obs = np.stack([encode(d, p, rem) for d, p, rem in items])
            mask = np.stack([legal_mask(d) for d, _, _ in items])
            onehot = np.zeros(mask.shape, dtype=np.float32)
            onehot[np.arange(len(items)), out] = 1.0
            self.last = (obs, mask, onehot)
        return out


class OracleBot(SearchBot):
    """Cheating reference player: same search, but it sees the true deal.

    Not a fair opponent; used only to measure how much strength is lost to
    hidden information (an upper bound for this kind of search).
    """

    def act_batch(self, items):
        out = [None] * len(items)
        sims, owners, utils = [], [], {}
        for k, (d, p, rem) in enumerate(items):
            acts = d.legal_actions()
            if len(acts) == 1:
                out[k] = acts[0]
                continue
            prior = self._prior(d, p, rem)
            util, ulo, uhi = self._util(p, rem, d.forehand)
            if d.strict():  # no more draws: the true position can be solved exactly
                best = None
                for a in sorted(acts, key=lambda a: -prior[a]):
                    c = d.clone(); c.step(a)
                    alpha = -1e9 if best is None else best[0]
                    v = minimax(c, p, alpha, 1e9, util, ulo, uhi)
                    if best is None or v > best[0]:
                        best = (v, a)
                    if v >= uhi:
                        break
                out[k] = best[1]
                continue
            utils[k] = (util, prior)
            for a in acts:
                c = d.clone(); c.step(a)
                sims.append((c, rem)); owners.append((k, a))
        if sims:
            rollout(self.net, sims)
            vals: dict[int, dict[int, float]] = {}
            for (k, a), (s, _) in zip(owners, sims):
                vals.setdefault(k, {})[a] = utils[k][0](s)
            for k, v in vals.items():
                prior = utils[k][1]
                out[k] = max(v, key=lambda a: v[a] + 1e-6 * prior[a])
        return out
