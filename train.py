"""Train the Schnapsen AI by self-play (PPO) against a league of its past selves.

Usage:  .venv/bin/python train.py --iterations 400 --checkpoint-every 20
Checkpoints go to models/ckpt_XXXX.npz; run evaluate.py afterwards for Elo.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np

from schnapsen.bots import HeuristicBot, NetBot
from schnapsen.net import PolicyValueNet
from schnapsen.play import play_bummerls

MODELS = os.path.join(os.path.dirname(__file__), "models")


def main():
    global MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--pairs", type=int, default=128, help="Bummerl pairs per iteration")
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=MODELS, help="directory for checkpoints and log")
    ap.add_argument("--init", default=None, help="start from these weights instead of random")
    ap.add_argument("--reward", default="points", choices=["points", "bummerl"])
    args = ap.parse_args()
    MODELS = args.out

    os.makedirs(MODELS, exist_ok=True)
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)

    ckpts = sorted(f for f in os.listdir(MODELS) if f.startswith("ckpt_") and f.endswith(".npz"))
    if args.resume and ckpts:
        net = PolicyValueNet.load(os.path.join(MODELS, ckpts[-1]))
        start = int(ckpts[-1][5:9])
        print(f"resuming from {ckpts[-1]}")
    else:
        net = PolicyValueNet.load(args.init) if args.init else PolicyValueNet(hidden=args.hidden, seed=args.seed)
        start = 0
        net.save(os.path.join(MODELS, "ckpt_0000.npz"))  # untrained baseline for the Elo curve
    learner = NetBot(net, "learner", greedy=False, seed=args.seed)
    league = [PolicyValueNet.load(os.path.join(MODELS, f)) for f in ckpts[-8:]] if args.resume else [net.copy()]
    heuristic = HeuristicBot()
    log_path = os.path.join(MODELS, "train_log.jsonl")

    for it in range(start + 1, start + args.iterations + 1):
        t0 = time.time()
        # --- choose opponent: self-play / past self / heuristic
        r = rng.random()
        if r < 0.5:
            opp, opp_name = learner, "self"
        elif r < 0.8:
            opp = NetBot(rng.choice(league), "past", greedy=False, seed=it)
            opp_name = "past"
        else:
            opp, opp_name = heuristic, "heuristic"
        wa, wb, traj, stats = play_bummerls(learner, opp, args.pairs, seed=it * 100_000 + args.seed * 7,
                                            learner=learner, reward=args.reward)
        x = np.stack(traj.obs); m = np.stack(traj.mask)
        a = np.array(traj.action); old = np.array(traj.prob, dtype=np.float32)
        ret = np.array(traj.reward, dtype=np.float32)
        _, v = net.forward(x, m)
        adv = ret - v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(a)
        diag = {}
        for _ in range(args.epochs):
            perm = nrng.permutation(n)
            for s in range(0, n, args.minibatch):
                b = perm[s:s + args.minibatch]
                diag = net.train_step(x[b], m[b], a[b], ret[b], adv[b].astype(np.float32),
                                      old_probs=old[b], lr=args.lr)
        rec = {"iter": it, "opponent": opp_name, "samples": n,
               "win_rate": None if opp is learner else wa / (wa + wb),
               "sec": round(time.time() - t0, 2), **{k: round(v, 4) for k, v in diag.items()}}
        if it % args.checkpoint_every == 0:
            path = os.path.join(MODELS, f"ckpt_{it:04d}.npz")
            net.save(path)
            league.append(net.copy())
            league = league[-8:]
            greedy = NetBot(net, "eval", greedy=True)
            hw, hl, _, _ = play_bummerls(greedy, heuristic, 200, seed=999_000)
            rec["vs_heuristic"] = hw / (hw + hl)
            print(f"[{it}] checkpoint saved; greedy vs heuristic Bummerl win rate {rec['vs_heuristic']:.3f}",
                  flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % 5 == 0:
            print(f"it {it} opp={opp_name} n={n} wr={rec['win_rate']} ent={diag['entropy']:.3f} "
                  f"vloss={diag['value_loss']:.3f} {rec['sec']}s", flush=True)


if __name__ == "__main__":
    main()
