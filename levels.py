"""Pick and save up to 5 AI difficulty levels with well-spread Elo ratings.

Usage:  .venv/bin/python levels.py [--early models/early] [--targets 1250 1450 1650 1850 max]

Rates extra (early-training) checkpoints in the same league as models/elo.json,
chooses the model closest to each target Elo, copies it to models/levels/ and
writes models/levels.json, which the app shows as the difficulty levels.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zlib

from schnapsen.bots import HeuristicBot, NetBot, RandomBot
from schnapsen.elo import fit
from schnapsen.net import PolicyValueNet
from schnapsen.play import play_bummerls

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
LEVEL_DIR = os.path.join(MODELS, "levels")
NAMES = ["Anfänger", "Gelegenheitsspieler", "Vereinsspieler", "Experte", "Meister"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--early", default=os.path.join(MODELS, "early"))
    ap.add_argument("--targets", nargs="+", default=["1250", "1450", "1650", "1850", "max"])
    ap.add_argument("--pairs", type=int, default=100)
    args = ap.parse_args()

    with open(os.path.join(MODELS, "elo.json")) as f:
        league = json.load(f)
    # drop early checkpoints from a previous run; they are re-rated below
    results = [(r["a"], r["b"], r["wins_a"], r["wins_b"]) for r in league["results"]
               if not (r["a"].startswith("Early-") or r["b"].startswith("Early-"))]
    players = {p["name"]: p for p in league["players"] if not p["name"].startswith("Early-")}

    # rate early checkpoints against the league's anchors
    agents = {"Random": RandomBot(1), "Heuristic": HeuristicBot()}
    ref = "AI-0100"
    agents[ref] = NetBot(PolicyValueNet.load(os.path.join(MODELS, players[ref]["file"])), ref)
    if os.path.isdir(args.early):
        for f in sorted(os.listdir(args.early)):
            if not (f.startswith("ckpt_") and f.endswith(".npz")) or f == "ckpt_0000.npz":
                continue
            name = f"Early-{int(f[5:9]):04d}"
            agents[name] = NetBot(PolicyValueNet.load(os.path.join(args.early, f)), name)
            players[name] = {"name": name, "file": os.path.join("early", f), "iteration": None}
            for opp in ("Random", "Heuristic", ref):
                seed = 70_000 + 1000 * (zlib.crc32(f"{name}|{opp}".encode()) % 10_000)
                wa, wb, _, _ = play_bummerls(agents[name], agents[opp], args.pairs, seed=seed)
                results.append((name, opp, wa, wb))
                print(f"{name:>12} vs {opp:<10} {wa:4d} : {wb:<4d}", flush=True)
    ratings = fit(list(players), results, anchor="Random", anchor_elo=1000)

    candidates = [n for n in players if n not in ("Random", "Heuristic") and players[n].get("file")]
    top = max(candidates, key=lambda n: ratings[n])
    chosen = []
    for t in args.targets[:5]:
        if t == "max":
            pick = top
        else:
            pick = min((n for n in candidates if n not in chosen), key=lambda n: abs(ratings[n] - float(t)))
        chosen.append(pick)
    chosen = sorted(dict.fromkeys(chosen), key=lambda n: ratings[n])

    os.makedirs(LEVEL_DIR, exist_ok=True)
    levels = []
    for i, n in enumerate(chosen):
        level_name = f"Level {i + 1} – {NAMES[i] if i < len(NAMES) else n}"
        fname = f"level{i + 1}.npz"
        shutil.copyfile(os.path.join(MODELS, players[n]["file"]), os.path.join(LEVEL_DIR, fname))
        levels.append({"name": level_name, "source": n, "elo": round(ratings[n], 1),
                       "file": os.path.join("levels", fname), "search": players[n].get("search")})
        print(f"{level_name:<32} = {n:<16} Elo {ratings[n]:7.1f}")
    with open(os.path.join(MODELS, "levels.json"), "w") as f:
        json.dump({"anchor": "Random = 1000", "levels": levels}, f, indent=1)
    # keep one consistent rating scale: store the merged league back into elo.json
    league["players"] = [{**{k: v for k, v in p.items() if k != "elo"}, "elo": round(ratings[n], 1)}
                         for n, p in players.items()]
    league["results"] = [{"a": a, "b": b, "wins_a": wa, "wins_b": wb} for a, b, wa, wb in results]
    with open(os.path.join(MODELS, "elo.json"), "w") as f:
        json.dump(league, f, indent=1)


if __name__ == "__main__":
    main()
