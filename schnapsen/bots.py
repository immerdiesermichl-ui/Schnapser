"""Players: random, rule-based heuristic, and the neural-network agent.

Every agent implements act_batch(items) -> list[int], where items is a list of
(deal, player, remaining) tuples. Batching lets the network evaluate many games
in one matrix multiply.
"""
from __future__ import annotations

import random

import numpy as np

from .encode import encode, legal_mask
from .engine import (ACE, CLOSE, EXCHANGE, KING, MELD, QUEEN, TEN, Deal, beats, rank,
                     suit, value)
from .net import PolicyValueNet


class RandomBot:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act_batch(self, items):
        return [self.rng.choice(d.legal_actions()) for d, _, _ in items]


class HeuristicBot:
    """A sensible club player's rules of thumb."""

    name = "Heuristic"

    def act_batch(self, items):
        return [self.act(d, p) for d, p, _ in items]

    def act(self, d: Deal, p: int) -> int:
        acts = d.legal_actions()
        hand = d.hands[p]
        trump = d.trump

        def in_marriage(c):
            if rank(c) not in (KING, QUEEN):
                return False
            partner = c + 1 if rank(c) == QUEEN else c - 1
            return partner in hand

        if d.lead_card is None:
            if EXCHANGE in acts:
                return EXCHANGE
            melds = [a for a in acts if MELD <= a < EXCHANGE]
            if melds:
                # trump marriage first, lead the Ober (cheaper)
                melds.sort(key=lambda a: (suit(a - MELD) != trump, rank(a - MELD) != QUEEN))
                return melds[0]
            if CLOSE in acts and d.score(p) >= 46:
                sure = sum(value(c) for c in hand if suit(c) == trump and rank(c) >= TEN)
                if d.score(p) + sure >= 66:
                    return CLOSE
            cards = [a for a in acts if a < MELD]
            if d.strict():
                unseen = set(range(20)) - d.played - set(hand)
                winners = [c for c in cards
                           if not any(suit(u) == suit(c) and value(u) > value(c) for u in unseen)
                           and (suit(c) == trump or not any(suit(u) == trump for u in unseen))]
                if winners:
                    return max(winners, key=value)
                return min(cards, key=lambda c: (suit(c) == trump, value(c)))
            safe = [c for c in cards if suit(c) != trump and not in_marriage(c) and rank(c) < TEN]
            if safe:
                return min(safe, key=value)
            nontrump = [c for c in cards if suit(c) != trump and not in_marriage(c)]
            if nontrump:
                return min(nontrump, key=value)
            return min(cards, key=lambda c: (in_marriage(c), value(c)))

        lead = d.lead_card
        winning = [c for c in acts if beats(lead, c, trump)]
        losing = [c for c in acts if not beats(lead, c, trump)]
        if d.strict():
            if winning:
                return min(winning, key=value)
            return min(acts, key=value)
        # free play while talon is open
        same_win = [c for c in winning if suit(c) == suit(lead)]
        if same_win and (value(lead) >= 10 or any(rank(c) >= TEN for c in same_win)):
            return max(same_win, key=value)
        if value(lead) >= 10 and suit(lead) != trump:
            trumps = [c for c in winning if suit(c) == trump and not in_marriage(c)]
            if trumps:
                return min(trumps, key=value)
        if d.score(p) + value(lead) >= 56 and winning:
            # close to 66: take it
            return min(winning, key=value)
        discards = [c for c in losing if not in_marriage(c) and suit(c) != trump]
        if discards:
            return min(discards, key=value)
        return min(acts, key=lambda c: (in_marriage(c), suit(c) == trump, value(c)))


class NetBot:
    def __init__(self, net: PolicyValueNet, name: str = "Net", greedy: bool = True, seed: int = 0):
        self.net = net
        self.name = name
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)
        self.last = None  # (obs, mask, probs) of the last batch, used by training

    def act_batch(self, items):
        obs = np.stack([encode(d, p, rem) for d, p, rem in items])
        mask = np.stack([legal_mask(d) for d, _, _ in items])
        probs, _ = self.net.forward(obs, mask)
        if self.greedy:
            acts = probs.argmax(axis=1)
        else:
            cum = probs.cumsum(axis=1)
            r = self.rng.random((len(items), 1)) * cum[:, -1:]
            acts = (cum < r).sum(axis=1)
            acts = np.minimum(acts, probs.shape[1] - 1)
            bad = ~mask[np.arange(len(items)), acts]
            if bad.any():
                acts[bad] = probs[bad].argmax(axis=1)
        self.last = (obs, mask, probs)
        return [int(a) for a in acts]
