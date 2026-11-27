"""Opponent-model inference: which of the possible hidden hands fit the opponent's play?

For every candidate world (a full guess of the opponent's cards and the talon), we
reconstruct one plausible *past* — which of the opponent's cards were dealt and which
were drawn when — replay the deal, and ask the network how likely the opponent's
actual moves were with that hand. Worlds where the opponent's play makes sense get a
high weight; e.g. if they threw away a Zehner instead of winning a trick, worlds in
which they held the Daus of that suit become unlikely.

Only information the searching player legally has is used: their own initial hand
and draws, the public move history, and who drew when (not what the opponent drew).
"""
from __future__ import annotations

import math
import random

import numpy as np

from .encode import encode, legal_mask
from .engine import EXCHANGE, JACK, MELD, QUEEN, Deal, rank
from .net import PolicyValueNet


def sample_past(d: Deal, p: int, w: Deal, rng: random.Random) -> list[int] | None:
    """A full deck consistent with world w and everything p has seen, or None."""
    o = 1 - p
    deadline: dict[int, int] = {}  # card -> first history index where opponent used it
    used: set[int] = set()
    for i, (q, a) in enumerate(d.history):
        if q != o:
            continue
        if a == EXCHANGE:
            jack = d.trump * 5 + JACK
            deadline.setdefault(jack, i); used.add(jack)
        elif MELD <= a < EXCHANGE:
            c = a - MELD
            partner = c + 1 if rank(c) == QUEEN else c - 1
            deadline.setdefault(c, i); deadline.setdefault(partner, i)
            used.add(c)
        elif a < MELD:
            deadline.setdefault(a, i); used.add(a)
    # cards the opponent got from the face-up turn-up (public), with the time received
    received = {rec: t for (t, q, _, rec) in d.exchanges if q == o}
    received.update({c: t for (t, q, c, turnup) in d.draw_log if q == o and turnup})
    # a card given away (exchanged Unter) before it was received back was originally dealt/drawn
    given = {jack: t for (t, q, jack, _) in d.exchanges if q == o}
    not_from_slots = {c for c, t in received.items() if not (c in given and given[c] < t)}
    pool = (set(w.hands[o]) | used) - not_from_slots
    # opponent draw slots (time = history index after which the card arrived)
    opp_slots = [t for (t, q, _, turnup) in d.draw_log if q == o and not turnup]
    if len(pool) != 5 + len(opp_slots):
        return None
    assign: dict[int, int] = {}
    remaining = list(pool)
    # latest slot first: candidate sets are nested, so this greedy fill never dead-ends
    for k in sorted(range(len(opp_slots)), key=lambda k: -opp_slots[k]):
        s = opp_slots[k]
        cand = [c for c in remaining if deadline.get(c, math.inf) > s]
        if not cand:
            return None
        c = rng.choice(cand)
        assign[k] = c
        remaining.remove(c)
    opp_initial = remaining
    # draw sequence from the stock (turn-up draws come from deck[6], not the stock)
    past = []
    k = 0
    for (t, q, c, turnup) in d.draw_log:
        if turnup:
            continue
        if q == o:
            past.append(assign[k]); k += 1
        else:
            past.append(c)
    init = [None, None]
    init[p] = list(d.initial_hands[p])
    init[o] = opp_initial
    fh = d.forehand
    deck = (init[fh][:3] + init[1 - fh][:3] + [d.initial_turnup] + init[fh][3:5] + init[1 - fh][3:5]
            + list(w.stock) + past[::-1])
    if len(deck) != 20 or len(set(deck)) != 20:
        return None
    return deck


def world_weights(net: PolicyValueNet, d: Deal, p: int, worlds: list[Deal], rem,
                  rng: random.Random, uniform_mix: float = 0.2) -> np.ndarray:
    """Likelihood of the opponent's observed moves in each world (unnormalised)."""
    o = 1 - p
    opp_moves = sum(1 for q, _ in d.history if q == o)
    weights = np.zeros(len(worlds))
    if opp_moves == 0:
        return np.ones(len(worlds))
    obs, masks, acts, owner = [], [], [], []
    for wi, w in enumerate(worlds):
        deck = sample_past(d, p, w, rng)
        if deck is None:
            continue
        r = Deal(rng, d.forehand, deck=deck)
        ok = True
        rows = []
        for q, a in d.history:
            if q == o:
                legal = r.legal_actions()
                if a not in legal:
                    ok = False
                    break
                if len(legal) > 1:
                    rows.append((encode(r, o, rem), legal_mask(r), a))
            try:
                r.step(a)
            except AssertionError:
                ok = False
                break
        if not ok:
            continue
        weights[wi] = 1.0  # valid; multiplied by move likelihoods below
        for x, m, a in rows:
            obs.append(x); masks.append(m); acts.append(a); owner.append(wi)
    if obs:
        probs, _ = net.forward(np.stack(obs), np.stack(masks))
        m = np.stack(masks)
        pa = probs[np.arange(len(acts)), acts]
        lik = (1 - uniform_mix) * pa + uniform_mix / m.sum(axis=1)
        logw = np.zeros(len(worlds))
        np.add.at(logw, np.array(owner), np.log(lik))
        weights = weights * np.exp(logw - logw[weights > 0].max()) if (weights > 0).any() else weights
    return weights


def resample(worlds: list[Deal], weights: np.ndarray, n: int, rng: random.Random) -> list[Deal]:
    """Draw n worlds proportional to weight (systematic resampling)."""
    total = weights.sum()
    if total <= 0:
        return [worlds[rng.randrange(len(worlds))] for _ in range(n)]
    cum = np.cumsum(weights / total)
    u0 = rng.random() / n
    idx = np.searchsorted(cum, u0 + np.arange(n) / n)
    return [worlds[min(i, len(worlds) - 1)] for i in idx]
