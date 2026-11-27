import random

import pytest

from schnapsen.engine import (ACE, CLOSE, EXCHANGE, JACK, KING, MELD, QUEEN, TEN,
                              Bummerl, Deal, beats, value)


def C(s, r):
    return s * 5 + r


def make_deal(hand0, hand1, turnup, stock, forehand=0):
    """Build a deck so that the deal produces exactly these hands (player 0 = forehand)."""
    fh, dl = (hand0, hand1) if forehand == 0 else (hand1, hand0)
    deck = fh[:3] + dl[:3] + [turnup] + fh[3:5] + dl[3:5] + stock
    assert sorted(deck) == list(range(20))
    return Deal(random.Random(0), forehand, deck=deck)


def test_card_values_and_deck():
    assert [value(C(0, r)) for r in range(5)] == [2, 3, 4, 10, 11]
    assert sum(value(c) for c in range(20)) == 120


def test_beats():
    trump = 1
    assert beats(C(0, TEN), C(0, ACE), trump)
    assert not beats(C(0, ACE), C(0, TEN), trump)
    assert beats(C(0, ACE), C(1, JACK), trump)  # any trump beats non-trump
    assert not beats(C(0, JACK), C(2, ACE), trump)  # discard of other suit loses


def test_deal_shape():
    d = Deal(random.Random(1), 0)
    assert len(d.hands[0]) == len(d.hands[1]) == 5
    assert len(d.stock) == 9 and d.trump_card is not None
    assert d.talon_size() == 10


def test_full_random_games_terminate_and_conserve_points():
    rng = random.Random(3)
    for i in range(3000):
        d = Deal(random.Random(i), i % 2)
        while not d.done:
            d.step(rng.choice(d.legal_actions()))
        assert d.game_points in (1, 2, 3)
        assert sum(d.trick_points) <= 120
        if d.closed_by is None and d.end_reason == "last trick":
            assert sum(d.trick_points) == 120


def test_free_play_before_talon_exhausted():
    d = Deal(random.Random(5), 0)
    lead = d.hands[0][0]
    d.step(lead)
    assert sorted(d.legal_actions()) == sorted(d.hands[1])


def test_strict_following_after_close():
    # trump = suit 3 (Eichel). Hearts = suit 0.
    h0 = [C(0, KING), C(1, JACK), C(1, QUEEN), C(2, JACK), C(2, QUEEN)]
    h1 = [C(0, JACK), C(0, ACE), C(3, ACE), C(2, KING), C(1, KING)]
    turnup = C(3, JACK)
    rest = [c for c in range(20) if c not in h0 + h1 + [turnup]]
    d = make_deal(h0, h1, turnup, rest)
    d.step(CLOSE)
    d.step(C(0, KING))
    # must head with the higher heart (ace), not the lower jack, not a trump
    assert d.legal_actions() == [C(0, ACE)]


def test_strict_trump_if_cannot_follow():
    h0 = [C(0, KING), C(1, JACK), C(1, QUEEN), C(2, JACK), C(2, QUEEN)]
    h1 = [C(1, ACE), C(2, ACE), C(3, ACE), C(3, KING), C(1, KING)]
    turnup = C(3, JACK)
    rest = [c for c in range(20) if c not in h0 + h1 + [turnup]]
    d = make_deal(h0, h1, turnup, rest)
    d.step(CLOSE)
    d.step(C(0, KING))
    assert sorted(d.legal_actions()) == sorted([C(3, ACE), C(3, KING)])


def test_marriage_counts_only_after_trick_and_must_lead_pair():
    trump = 3
    h0 = [C(0, KING), C(0, QUEEN), C(1, JACK), C(2, JACK), C(2, QUEEN)]
    h1 = [C(0, ACE), C(1, ACE), C(3, ACE), C(3, KING), C(1, KING)]
    turnup = C(trump, TEN)
    rest = [c for c in range(20) if c not in h0 + h1 + [turnup]]
    d = make_deal(h0, h1, turnup, rest)
    acts = d.legal_actions()
    assert MELD + C(0, KING) in acts and MELD + C(0, QUEEN) in acts
    d.step(MELD + C(0, QUEEN))
    assert d.marriage_points[0] == 20
    assert d.score(0) == 0  # no trick yet
    d.step(C(0, ACE))  # opponent wins the trick
    assert d.score(0) == 0
    assert d.score(1) == 14


def test_trump_marriage_is_40_and_can_go_out():
    trump = 0
    h0 = [C(0, KING), C(0, QUEEN), C(1, ACE), C(2, ACE), C(2, TEN)]
    h1 = [C(1, JACK), C(1, QUEEN), C(2, JACK), C(2, QUEEN), C(1, KING)]
    turnup = C(trump, JACK)
    rest = [c for c in range(20) if c not in h0 + h1 + [turnup]]
    d = make_deal(h0, h1, turnup, rest)
    d.step(C(2, ACE)); d.step(C(2, JACK))      # 13
    d.step(C(2, TEN)); d.step(C(2, QUEEN))     # 26
    # re-shape hand deterministically: put marriage cards back if drawn otherwise
    assert d.score(0) == 26
    assert C(0, KING) in d.hands[0]
    d.step(MELD + C(0, KING))
    assert d.marriage_points[0] == 40
    assert d.done and d.winner == 0 and d.score(0) == 66
    # opponent has no trick -> 3 game points
    assert d.game_points == 3


def test_exchange_trump_jack():
    trump = 2
    h0 = [C(trump, JACK), C(0, QUEEN), C(1, JACK), C(1, ACE), C(0, TEN)]
    h1 = [C(0, ACE), C(1, QUEEN), C(3, ACE), C(3, KING), C(1, KING)]
    turnup = C(trump, ACE)
    rest = [c for c in range(20) if c not in h0 + h1 + [turnup]]
    d = make_deal(h0, h1, turnup, rest)
    assert EXCHANGE in d.legal_actions()
    d.step(EXCHANGE)
    assert d.trump_card == C(trump, JACK)
    assert C(trump, ACE) in d.hands[0] and C(trump, JACK) not in d.hands[0]
    assert d.to_move == 0 and EXCHANGE not in d.legal_actions()


def test_no_close_or_exchange_with_one_card_on_turnup():
    rng = random.Random(9)
    seen = False
    for i in range(500):
        d = Deal(random.Random(i), 0)
        while not d.done:
            if d.lead_card is None and len(d.stock) == 1 and d.trump_card is not None:
                acts = d.legal_actions()
                assert CLOSE not in acts and EXCHANGE not in acts
                seen = True
            acts = [a for a in d.legal_actions() if a not in (CLOSE,)]
            d.step(rng.choice(acts))
    assert seen


def _play_lowest(d):
    acts = [a for a in d.legal_actions() if a < MELD]
    d.step(min(acts, key=value))


def test_closer_failing_gives_opponent_points():
    rng = random.Random(0)
    for i in range(2000):
        d = Deal(random.Random(i), 0)
        d.step(CLOSE)
        while not d.done:
            _play_lowest(d)
        if d.winner == 1:
            assert d.game_points == 3  # opponent had no tricks when closed
            return
    pytest.fail("no failed close found")


def test_last_trick_wins_one_point():
    rng = random.Random(1)
    for i in range(3000):
        d = Deal(random.Random(i), 0)
        while not d.done:
            acts = [a for a in d.legal_actions() if a < MELD]
            d.step(rng.choice(acts))
        if d.end_reason == "last trick":
            assert d.game_points == 1
            assert d.winner == d.last_trick[3]
            return
    pytest.fail("no last-trick deal found")


def test_bummerl_to_seven_and_alternating_forehand():
    rng = random.Random(2)
    b = Bummerl(seed=4, first_forehand=0)
    forehands = []
    while not b.done:
        forehands.append(b.deal.forehand)
        while not b.deal.done:
            b.deal.step(rng.choice(b.deal.legal_actions()))
        b.advance()
    assert 0 in b.remaining
    assert all(forehands[i] != forehands[i + 1] for i in range(len(forehands) - 1))
    assert b.bummerls in (1, 2)


def test_inferences_never_contradict_real_hands():
    rng = random.Random(11)
    for i in range(2000):
        d = Deal(random.Random(i), i % 2)
        while not d.done:
            acts = d.legal_actions()
            if CLOSE in acts and rng.random() < 0.15:
                d.step(CLOSE)
                continue
            d.step(rng.choice([a for a in acts if a != CLOSE]))
            for p in (0, 1):
                assert not (set(d.hands[p]) & d.forbidden[p])


def test_sampled_worlds_are_consistent():
    from schnapsen.search import sample_world
    rng = random.Random(5)
    for i in range(500):
        d = Deal(random.Random(i), 0)
        while not d.done:
            p = d.to_move
            w = sample_world(d, p, rng)
            assert w.hands[p] == d.hands[p]
            assert sorted(w.hands[1 - p] + w.stock) == sorted(d.hands[1 - p] + d.stock)
            assert d.known[1 - p] <= set(w.hands[1 - p])
            assert not (set(w.hands[1 - p]) & d.forbidden[1 - p])
            if d.talon_size() == 0:
                assert sorted(w.hands[1 - p]) == sorted(d.hands[1 - p])
            d.step(rng.choice(d.legal_actions()))


def test_sample_past_replays_to_current_state():
    from schnapsen.inference import sample_past
    from schnapsen.search import sample_world
    rng = random.Random(8)
    checked = 0
    for i in range(400):
        d = Deal(random.Random(i), i % 2)
        while not d.done:
            p = d.to_move
            w = sample_world(d, p, rng)
            deck = sample_past(d, p, w, rng)
            assert deck is not None
            r = Deal(rng, d.forehand, deck=deck)
            for q, a in d.history:
                r.step(a)
            assert sorted(r.hands[1 - p]) == sorted(w.hands[1 - p])
            assert sorted(r.hands[p]) == sorted(d.hands[p])
            assert r.stock == w.stock and r.trump_card == d.trump_card
            checked += 1
            acts = d.legal_actions()
            if CLOSE in acts and rng.random() < 0.1:
                d.step(CLOSE)
            else:
                d.step(rng.choice([a for a in acts if a != CLOSE]))
    assert checked > 1000
