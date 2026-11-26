"""Elo league: rate every training checkpoint against fixed bots and each other.

Usage:  .venv/bin/python evaluate.py [--pairs 100]
Writes models/elo.json (used by the app for the Elo chart and opponent list).
"""
from __future__ import annotations

import argparse
import json
import os

from schnapsen.bots import HeuristicBot, NetBot, RandomBot
from schnapsen.elo import fit
from schnapsen.net import PolicyValueNet
from schnapsen.play import play_bummerls

MODELS = os.path.join(os.path.dirname(__file__), "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=100, help="duplicate Bummerl pairs per pairing")
    args = ap.parse_args()

    ckpts = sorted(f for f in os.listdir(MODELS) if f.startswith("ckpt_") and f.endswith(".npz"))
    agents = {"Random": RandomBot(1), "Heuristic": HeuristicBot()}
    meta = {"Random": {"iteration": None, "file": None}, "Heuristic": {"iteration": None, "file": None}}
    order = []
    for f in ckpts:
        it = int(f[5:9])
        name = f"AI-{it:04d}"
        agents[name] = NetBot(PolicyValueNet.load(os.path.join(MODELS, f)), name, greedy=True)
        meta[name] = {"iteration": it, "file": f}
        order.append(name)

    pairings = [("Heuristic", "Random")]
    for i, name in enumerate(order):
        pairings += [(name, "Random"), (name, "Heuristic")]
        for back in (1, 2, 4, 8):
            if i - back >= 0:
                pairings.append((name, order[i - back]))
    results = []
    for n, (a, b) in enumerate(pairings):
        wa, wb, _, _ = play_bummerls(agents[a], agents[b], args.pairs, seed=50_000 + 1000 * n)
        results.append((a, b, wa, wb))
        print(f"{a:>10} vs {b:<10} {wa:4d} : {wb:<4d}", flush=True)

    names = list(agents)
    ratings = fit(names, results, anchor="Random", anchor_elo=1000)
    out = {
        "anchor": "Random = 1000",
        "players": [{"name": n, "elo": round(ratings[n], 1), **meta[n]} for n in names],
        "results": [{"a": a, "b": b, "wins_a": wa, "wins_b": wb} for a, b, wa, wb in results],
    }
    with open(os.path.join(MODELS, "elo.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nRatings:")
    for n in sorted(names, key=lambda n: -ratings[n]):
        print(f"  {n:>10}  {ratings[n]:7.1f}")


if __name__ == "__main__":
    main()
