"""Elo league: rate every training checkpoint and the search AI against fixed bots.

Usage:  .venv/bin/python evaluate.py [--pairs 100] [--search-worlds 128]
Writes models/elo.json (used by the app for the Elo chart and opponent list).
Results already in elo.json are reused, so re-running only plays new pairings.
"""
from __future__ import annotations

import argparse
import json
import zlib
import os

from schnapsen.bots import HeuristicBot, NetBot, RandomBot
from schnapsen.elo import fit
from schnapsen.net import PolicyValueNet
from schnapsen.play import play_bummerls
from schnapsen.search import SearchBot

MODELS = os.path.join(os.path.dirname(__file__), "models")
ELO_PATH = os.path.join(MODELS, "elo.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=100, help="duplicate Bummerl pairs per pairing")
    ap.add_argument("--search-worlds", type=int, default=128, help="0 disables the search AI")
    ap.add_argument("--fresh", action="store_true", help="ignore cached results")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=PATH",
                    help="extra network to rate, path relative to models/ (repeatable)")
    args = ap.parse_args()

    old = {}
    early_players, early_results = [], []  # rated by levels.py; carried over unchanged
    prev_search = []  # earlier search players, kept as rated opponents
    if os.path.exists(ELO_PATH) and not args.fresh:
        with open(ELO_PATH) as f:
            prev = json.load(f)
        old = {(r["a"], r["b"]): (r["wins_a"], r["wins_b"]) for r in prev["results"]}
        early_players = [p for p in prev["players"] if p["name"].startswith("Early-")]
        early_results = [(r["a"], r["b"], r["wins_a"], r["wins_b"]) for r in prev["results"]
                         if r["a"].startswith("Early-") or r["b"].startswith("Early-")]
        prev_search = [p for p in prev["players"] if p.get("search")]

    ckpts = sorted(f for f in os.listdir(MODELS) if f.startswith("ckpt_") and f.endswith(".npz"))
    agents = {"Random": RandomBot(1), "Heuristic": HeuristicBot()}
    meta = {"Random": {"iteration": None, "file": None},
            "Heuristic": {"iteration": None, "file": None}}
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
    extras = []
    for e in args.extra:
        name, path = e.split("=", 1)
        agents[name] = NetBot(PolicyValueNet.load(os.path.join(MODELS, path)), name, greedy=True)
        meta[name] = {"iteration": None, "file": path}
        extras.append(name)
        pairings += [(name, "Random"), (name, "Heuristic")] + [(name, o) for o in order[-4:]]

    def run(pairs):
        res = []
        for n, (a, b) in enumerate(pairs):
            if (a, b) in old:
                wa, wb = old[(a, b)]
            else:
                seed = 50_000 + 1000 * (zlib.crc32(f"{a}|{b}".encode()) % 10_000)
                wa, wb, _, _ = play_bummerls(agents[a], agents[b], args.pairs, seed=seed)
                print(f"{a:>16} vs {b:<16} {wa:4d} : {wb:<4d}", flush=True)
            res.append((a, b, wa, wb))
        return res

    results = run(pairings) + early_results
    for p in early_players:
        meta[p["name"]] = {k: v for k, v in p.items() if k not in ("name", "elo")}
    names = list(agents) + [p["name"] for p in early_players]
    ratings = fit(names, results, anchor="Random", anchor_elo=1000)

    if args.search_worlds > 0:
        top = sorted(order + extras, key=lambda n: -ratings[n])[:2]
        best = top[0]
        sname = f"{best}+Search"
        agents[sname] = SearchBot(agents[best].net, sname, worlds=args.search_worlds, seed=3)
        meta[sname] = {"iteration": None, "file": meta[best]["file"], "search": args.search_worlds}
        new_pairs = [(sname, best), (sname, top[1]), (sname, "Heuristic")]
        for ps in prev_search:
            if ps["name"] == sname:
                continue
            agents[ps["name"]] = SearchBot(PolicyValueNet.load(os.path.join(MODELS, ps["file"])),
                                           ps["name"], worlds=ps["search"], seed=4)
            meta[ps["name"]] = {k: v for k, v in ps.items() if k not in ("name", "elo")}
            new_pairs += [(a, b) for (a, b) in old if ps["name"] in (a, b) and a in agents and b in agents]
            new_pairs.append((sname, ps["name"]))  # head-to-head between search generations
        results += run(list(dict.fromkeys(new_pairs)))
        names = list(agents) + [p["name"] for p in early_players]
        ratings = fit(names, results, anchor="Random", anchor_elo=1000)

    out = {
        "anchor": "Random = 1000",
        "players": [{"name": n, "elo": round(ratings[n], 1), **meta[n]} for n in names],
        "results": [{"a": a, "b": b, "wins_a": wa, "wins_b": wb} for a, b, wa, wb in results],
    }
    with open(ELO_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print("\nTop ratings:")
    for n in sorted(names, key=lambda n: -ratings[n])[:8]:
        print(f"  {n:>16}  {ratings[n]:7.1f}")
    print(f"  {'Heuristic':>16}  {ratings['Heuristic']:7.1f}")


if __name__ == "__main__":
    main()
