"""Turn a deal into the information one player legally has (no peeking)."""
from __future__ import annotations

import numpy as np

from .engine import CLOSE, EXCHANGE, MELD, N_ACTIONS, Deal

OBS_SIZE = 20 * 6 + 4 + 16


def encode(d: Deal, p: int, remaining: tuple[int, int] | list[int] = (7, 7)) -> np.ndarray:
    o = 1 - p
    x = np.zeros(OBS_SIZE, dtype=np.float32)
    for c in d.hands[p]:
        x[c] = 1.0
    if d.lead_card is not None:
        x[20 + d.lead_card] = 1.0
    if d.trump_card is not None:
        x[40 + d.trump_card] = 1.0
    for c in d.won_cards[p]:
        x[60 + c] = 1.0
    for c in d.won_cards[o]:
        x[80 + c] = 1.0
    for c in d.known[o]:
        x[100 + c] = 1.0
    x[120 + d.trump] = 1.0
    s = 124
    x[s + 0] = d.score(p) / 66
    x[s + 1] = d.score(o) / 66
    x[s + 2] = d.marriage_points[p] / 66
    x[s + 3] = d.marriage_points[o] / 66
    x[s + 4] = float(d.tricks[p] > 0)
    x[s + 5] = float(d.tricks[o] > 0)
    x[s + 6] = len(d.stock) / 9
    x[s + 7] = float(d.closed_by is not None)
    x[s + 8] = float(d.closed_by == p)
    x[s + 9] = float(d.strict())
    x[s + 10] = float(d.lead_card is None)
    x[s + 11] = remaining[p] / 7
    x[s + 12] = remaining[o] / 7
    x[s + 13] = d.close_opp_score / 66 if d.closed_by is not None else 0.0
    x[s + 14] = float(d.closed_by is not None and d.close_opp_tricks == 0)
    x[s + 15] = len(d.hands[o]) / 5
    return x


def legal_mask(d: Deal) -> np.ndarray:
    m = np.zeros(N_ACTIONS, dtype=bool)
    m[d.legal_actions()] = True
    return m
