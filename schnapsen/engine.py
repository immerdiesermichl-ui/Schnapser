"""Schnapsen game engine (20-card Austrian Schnapsen), following rules.md.

Cards are integers 0..19: card = suit * 5 + rank.
Ranks (weakest to strongest): Unter/Jack, Ober/Queen, King, Ten, Ace.

Actions are integers:
    0..19   play card c (lead or follow)
    20..39  meld the marriage containing card c and lead c   (action = MELD + c)
    40      exchange the trump Unter for the turn-up card (on lead)
    41      close the talon (on lead)

Going out ("Ich habe genug") is automatic: it is always optimal to go out as soon
as a player reaches 66, because waiting can never improve the outcome.
Revoking is impossible because only legal actions are offered.
"""
from __future__ import annotations

import random

SUITS = ["H", "B", "L", "A"]  # Herz, Schelle (Bells), Laub (Leaves), Eichel (Acorns)
SUIT_NAMES = ["Herz", "Schelle", "Laub", "Eichel"]
SUIT_SYMBOLS = ["♥", "♦", "♠", "♣"]
RANKS = ["U", "O", "K", "Z", "A"]
RANK_NAMES = ["Unter", "Ober", "König", "Zehner", "Daus"]
VALUES = [2, 3, 4, 10, 11]
JACK, QUEEN, KING, TEN, ACE = range(5)

PLAY = 0
MELD = 20
EXCHANGE = 40
CLOSE = 41
N_ACTIONS = 42
N_CARDS = 20


def suit(c: int) -> int:
    return c // 5


def rank(c: int) -> int:
    return c % 5


def value(c: int) -> int:
    return VALUES[c % 5]


def card_name(c: int) -> str:
    return f"{SUIT_NAMES[suit(c)]}-{RANK_NAMES[rank(c)]}"


def card_short(c: int) -> str:
    return SUIT_SYMBOLS[suit(c)] + ["U", "O", "K", "10", "A"][rank(c)]


def action_name(a: int) -> str:
    if a < MELD:
        return f"play {card_short(a)}"
    if a < EXCHANGE:
        return f"meld+play {card_short(a - MELD)}"
    return "exchange trump" if a == EXCHANGE else "close talon"


def beats(lead: int, follow: int, trump: int) -> bool:
    """True if `follow` wins against `lead`."""
    if suit(follow) == suit(lead):
        return value(follow) > value(lead)
    return suit(follow) == trump


class Deal:
    """One hand of Schnapsen between player 0 and player 1."""

    def __init__(self, rng: random.Random, forehand: int = 0, deck: list[int] | None = None):
        if deck is None:
            deck = list(range(N_CARDS))
            rng.shuffle(deck)
        self.forehand = forehand
        dealer = 1 - forehand
        self.hands: list[list[int]] = [[], []]
        # 3 to forehand, 3 to dealer, turn-up, 2 to forehand, 2 to dealer
        self.hands[forehand] = deck[0:3] + deck[7:9]
        self.hands[dealer] = deck[3:6] + deck[9:11]
        self.trump_card: int | None = deck[6]  # the turn-up; None once drawn
        self.trump = suit(deck[6])
        self.stock: list[int] = deck[11:]  # 9 face-down cards, drawn from the end
        self.trick_points = [0, 0]
        self.marriage_points = [0, 0]
        self.tricks = [0, 0]
        self.won_cards: list[list[int]] = [[], []]
        self.played: set[int] = set()  # cards gone in tricks
        self.known: list[set[int]] = [set(), set()]  # cards of player p known to the opponent
        self.known_why: list[dict[int, str]] = [{}, {}]  # card -> "turn-up" / "marriage"
        # cards player p provably does not hold (inferred from forced following)
        self.forbidden: list[set[int]] = [set(), set()]
        self.marriages: list[list[int]] = [[], []]  # suits melded
        self.leader = forehand
        self.to_move = forehand
        self.lead_card: int | None = None
        self.closed_by: int | None = None
        self.close_opp_score = 0
        self.close_opp_tricks = 0
        self.done = False
        self.winner: int | None = None
        self.game_points = 0
        self.end_reason = ""
        self.log: list[dict] = []
        self.last_trick: tuple | None = None  # (leader, lead_card, follow_card, winner)
        # For inference (replaying the deal under a hypothesis). An agent may only use
        # initial_hands[own seat]; for the opponent's entries in draw_log only who/when.
        self.history: list[tuple[int, int]] = []  # (player, action)
        self.initial_hands = [list(self.hands[0]), list(self.hands[1])]
        self.initial_turnup = deck[6]
        self.draw_log: list[tuple[int, int, int, bool]] = []  # (history index, player, card, from turn-up)
        self.exchanges: list[tuple[int, int, int, int]] = []  # (history index, player, jack, received)

    # ------------------------------------------------------------------ queries
    def score(self, p: int) -> int:
        """Card points that count right now (marriages count only after a trick)."""
        return self.trick_points[p] + (self.marriage_points[p] if self.tricks[p] > 0 else 0)

    def talon_size(self) -> int:
        return len(self.stock) + (1 if self.trump_card is not None else 0)

    def strict(self) -> bool:
        """Farbzwang + Stichzwang apply once the talon is closed or exhausted."""
        return self.closed_by is not None or self.talon_size() == 0

    def can_exchange(self) -> bool:
        p = self.to_move
        return (
            self.lead_card is None
            and self.closed_by is None
            and self.trump_card is not None
            and len(self.stock) >= 2
            and (self.trump * 5 + JACK) in self.hands[p]
        )

    def can_close(self) -> bool:
        return (
            self.lead_card is None
            and self.closed_by is None
            and self.trump_card is not None
            and len(self.stock) >= 2
        )

    def legal_actions(self) -> list[int]:
        if self.done:
            return []
        hand = self.hands[self.to_move]
        if self.lead_card is None:
            acts = list(hand)
            for c in hand:
                if rank(c) in (KING, QUEEN):
                    partner = c + 1 if rank(c) == QUEEN else c - 1
                    if partner in hand:
                        acts.append(MELD + c)
            if self.can_exchange():
                acts.append(EXCHANGE)
            if self.can_close():
                acts.append(CLOSE)
            return acts
        if not self.strict():
            return list(hand)
        lead = self.lead_card
        same = [c for c in hand if suit(c) == suit(lead)]
        higher = [c for c in same if value(c) > value(lead)]
        if higher:
            return higher
        if same:
            return same
        trumps = [c for c in hand if suit(c) == self.trump]
        if trumps:
            return trumps
        return list(hand)

    # ------------------------------------------------------------------ actions
    def step(self, a: int) -> None:
        assert not self.done, "deal is over"
        p = self.to_move
        self.history.append((p, a))
        if a == EXCHANGE:
            assert self.can_exchange()
            jack = self.trump * 5 + JACK
            old = self.trump_card
            self.hands[p].remove(jack)
            self.hands[p].append(old)
            self.known[p].add(old)
            self.known_why[p][old] = "turn-up"
            self.trump_card = jack
            self.exchanges.append((len(self.history) - 1, p, jack, old))
            self.log.append({"type": "exchange", "player": p, "card": old})
            return
        if a == CLOSE:
            assert self.can_close()
            self.closed_by = p
            self.close_opp_score = self.score(1 - p)
            self.close_opp_tricks = self.tricks[1 - p]
            self.log.append({"type": "close", "player": p})
            return
        if MELD <= a < EXCHANGE:
            c = a - MELD
            assert self.lead_card is None
            partner = c + 1 if rank(c) == QUEEN else c - 1
            assert rank(c) in (KING, QUEEN) and c in self.hands[p] and partner in self.hands[p]
            pts = 40 if suit(c) == self.trump else 20
            self.marriage_points[p] += pts
            self.marriages[p].append(suit(c))
            self.known[p].add(partner)
            self.known_why[p][partner] = "marriage"
            self.log.append({"type": "meld", "player": p, "suit": suit(c), "points": pts})
            if self.tricks[p] > 0 and self.score(p) >= 66:
                self._go_out(p)
                return
            a = c
        # play a card
        c = a
        assert c in self.hands[p], f"card {c} not in hand"
        if self.lead_card is not None:
            assert c in self.legal_actions(), "revoke"
            if self.strict():
                self._infer(p, self.lead_card, c)
        self.hands[p].remove(c)
        self.known[p].discard(c)
        self.known_why[p].pop(c, None)
        if self.lead_card is None:
            self.lead_card = c
            self.to_move = 1 - p
            self.log.append({"type": "lead", "player": p, "card": c})
            return
        self.log.append({"type": "follow", "player": p, "card": c})
        self._resolve_trick(self.lead_card, c)

    def _infer(self, p: int, lead: int, c: int) -> None:
        """Public deductions from a forced follow (no more draws happen in strict play)."""
        ls = suit(lead)
        f = self.forbidden[p]
        if suit(c) == ls:
            if value(c) < value(lead):  # could not head the trick
                f.update(x for x in range(ls * 5, ls * 5 + 5) if value(x) > value(lead))
        else:
            f.update(range(ls * 5, ls * 5 + 5))  # void in the led suit
            if suit(c) != self.trump:
                f.update(range(self.trump * 5, self.trump * 5 + 5))  # and out of trumps

    def clone(self) -> "Deal":
        d = Deal.__new__(Deal)
        d.forehand = self.forehand
        d.hands = [list(self.hands[0]), list(self.hands[1])]
        d.trump_card = self.trump_card
        d.trump = self.trump
        d.stock = list(self.stock)
        d.trick_points = list(self.trick_points)
        d.marriage_points = list(self.marriage_points)
        d.tricks = list(self.tricks)
        d.won_cards = [list(self.won_cards[0]), list(self.won_cards[1])]
        d.played = set(self.played)
        d.known = [set(self.known[0]), set(self.known[1])]
        d.known_why = [dict(self.known_why[0]), dict(self.known_why[1])]
        d.forbidden = [set(self.forbidden[0]), set(self.forbidden[1])]
        d.marriages = [list(self.marriages[0]), list(self.marriages[1])]
        d.leader = self.leader
        d.to_move = self.to_move
        d.lead_card = self.lead_card
        d.closed_by = self.closed_by
        d.close_opp_score = self.close_opp_score
        d.close_opp_tricks = self.close_opp_tricks
        d.done = self.done
        d.winner = self.winner
        d.game_points = self.game_points
        d.end_reason = self.end_reason
        d.log = []
        d.last_trick = self.last_trick
        d.history = list(self.history)
        d.initial_hands = self.initial_hands
        d.initial_turnup = self.initial_turnup
        d.draw_log = list(self.draw_log)
        d.exchanges = list(self.exchanges)
        return d

    def _resolve_trick(self, lead: int, follow: int) -> None:
        leader = self.leader
        w = 1 - leader if beats(lead, follow, self.trump) else leader
        self.trick_points[w] += value(lead) + value(follow)
        self.tricks[w] += 1
        self.won_cards[w] += [lead, follow]
        self.played.update((lead, follow))
        self.last_trick = (leader, lead, follow, w)
        self.lead_card = None
        self.leader = w
        self.to_move = w
        self.log.append({"type": "trick", "winner": w, "cards": [lead, follow]})
        if self.score(w) >= 66:
            self._go_out(w)
            return
        if self.closed_by is None and self.talon_size() > 0:
            self._draw(w)
            self._draw(1 - w)
        if not self.hands[0] and not self.hands[1]:
            if self.closed_by is not None:
                self._closer_failed()
            else:
                self._finish(w, 1, "last trick")

    def _draw(self, p: int) -> None:
        if self.stock:
            c = self.stock.pop()
            self.hands[p].append(c)
            self.draw_log.append((len(self.history) - 1, p, c, False))
        else:
            c = self.trump_card
            self.trump_card = None
            self.hands[p].append(c)
            self.draw_log.append((len(self.history) - 1, p, c, True))
            self.known[p].add(c)  # everybody saw the turn-up
            self.known_why[p][c] = "turn-up"

    # ------------------------------------------------------------------ scoring
    def _go_out(self, w: int) -> None:
        o = 1 - w
        if self.closed_by is None:
            if self.tricks[o] == 0:
                gp = 3
            elif self.score(o) <= 32:
                gp = 2
            else:
                gp = 1
            self._finish(w, gp, "66 reached")
        elif self.closed_by == w:
            if self.close_opp_tricks == 0:
                gp = 3
            elif self.close_opp_score <= 32:
                gp = 2
            else:
                gp = 1
            self._finish(w, gp, "66 reached after closing")
        else:
            self._closer_failed()

    def _closer_failed(self) -> None:
        w = 1 - self.closed_by
        gp = 3 if self.close_opp_tricks == 0 else 2
        self._finish(w, gp, "closer failed")

    def _finish(self, w: int, gp: int, reason: str) -> None:
        self.done = True
        self.winner = w
        self.game_points = gp
        self.end_reason = reason
        self.log.append({"type": "end", "winner": w, "game_points": gp, "reason": reason})


class Bummerl:
    """A match to 7 game points ("von Sieben herunter")."""

    def __init__(self, seed: int, first_forehand: int = 0, max_deals: int | None = None,
                 remaining: tuple[int, int] = (7, 7)):
        self.seed = seed
        self.forehand = first_forehand
        self.remaining = list(remaining)
        self.deal_idx = 0
        self.max_deals = max_deals
        self.results: list[tuple[int, int]] = []
        self.done = False
        self.winner: int | None = None
        self.bummerls = 0  # bummerls chalked up for the loser (2 = Schneider)
        self._new_deal()

    def _new_deal(self) -> None:
        rng = random.Random(self.seed * 1_000_003 + self.deal_idx)
        self.deal = Deal(rng, self.forehand)

    def advance(self) -> None:
        """Call after self.deal is done."""
        d = self.deal
        assert d.done
        self.results.append((d.winner, d.game_points))
        self.remaining[d.winner] -= d.game_points
        if self.remaining[d.winner] <= 0:
            self.remaining[d.winner] = 0
            self.done = True
            self.winner = d.winner
            self.bummerls = 2 if self.remaining[1 - d.winner] == 7 else 1
            return
        self.deal_idx += 1
        if self.max_deals is not None and self.deal_idx >= self.max_deals:
            self.done = True
            return
        self.forehand = 1 - self.forehand
        self._new_deal()
