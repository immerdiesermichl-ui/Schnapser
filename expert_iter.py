"""Expert iteration: the network learns to imitate its own lookahead search.

Each round:
  1. the search AI (current network + determinized lookahead) plays Bummerls
     against itself in parallel worker processes, recording every decision;
  2. the network is trained (supervised) to predict the search's move and the
     deal outcome, starting from the current weights;
  3. the new network is measured against the starting network.

Usage:  .venv/bin/python expert_iter.py --start models/ckpt_2700.npz --rounds 6
Output: models/expert/round_XX.npz and models/expert/log.jsonl
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from schnapsen.bots import NetBot  # noqa: E402
from schnapsen.net import PolicyValueNet  # noqa: E402
from schnapsen.play import play_bummerls  # noqa: E402
from schnapsen.search import SearchBot  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "models", "expert")


def _agent(spec, seed):
    kind, path, worlds = spec[:3]
    objective = spec[3] if len(spec) > 3 else "points"
    inference = spec[4] if len(spec) > 4 else 0
    net = PolicyValueNet.load(path)
    if kind == "oracle":
        from schnapsen.search import OracleBot
        return OracleBot(net, seed=seed)
    if kind == "search":
        return SearchBot(net, worlds=worlds, seed=seed, objective=objective, inference=inference)
    return NetBot(net)


def _gen(job):
    """Worker: self-play with search, return recorded decisions."""
    path, worlds, pairs, seed = job
    bot = SearchBot(PolicyValueNet.load(path), worlds=worlds, seed=seed)
    bot.record = True
    _, _, traj, stats = play_bummerls(bot, bot, pairs, seed=seed, learner=bot)
    return (np.stack(traj.obs), np.stack(traj.mask), np.array(traj.action),
            np.array(traj.reward, dtype=np.float32), stats["deals"])


def _match(job):
    spec_a, spec_b, pairs, seed = job
    a, b = _agent(spec_a, seed), _agent(spec_b, seed + 1)
    wa, wb, _, _ = play_bummerls(a, b, pairs, seed=seed)
    return wa, wb


def parallel_match(pool, spec_a, spec_b, pairs, seed, workers):
    chunk = max(1, pairs // workers)
    jobs = [(spec_a, spec_b, chunk, seed + 10_000 * i) for i in range(max(1, pairs // chunk))]
    res = pool.map(_match, jobs)
    return sum(r[0] for r in res), sum(r[1] for r in res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=os.path.join(ROOT, "models", "ckpt_2700.npz"))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=360, help="self-play Bummerl pairs per round")
    ap.add_argument("--worlds", type=int, default=32, help="search worlds during data generation")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--keep", type=int, default=2, help="rounds of data kept in the replay buffer")
    ap.add_argument("--eval-pairs", type=int, default=400)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "log.jsonl")
    start = args.start
    current = start
    net = PolicyValueNet.load(start)
    buffer = []
    rng = np.random.default_rng(0)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for rnd in range(1, args.rounds + 1):
            t0 = time.time()
            per = max(1, args.pairs // args.workers)
            jobs = [(current, args.worlds, per, 1_000_000 * rnd + 7919 * i) for i in range(args.workers)]
            parts = pool.map(_gen, jobs)
            x = np.concatenate([p[0] for p in parts]); m = np.concatenate([p[1] for p in parts])
            a = np.concatenate([p[2] for p in parts]); r = np.concatenate([p[3] for p in parts])
            deals = sum(p[4] for p in parts)
            buffer.append((x, m, a, r))
            buffer = buffer[-args.keep:]
            t_gen = time.time() - t0

            X = np.concatenate([b[0] for b in buffer]); M = np.concatenate([b[1] for b in buffer])
            A = np.concatenate([b[2] for b in buffer]); R = np.concatenate([b[3] for b in buffer])
            T = np.zeros(M.shape, dtype=np.float32); T[np.arange(len(A)), A] = 1.0
            n = len(A)
            diag = {}
            for _ in range(args.epochs):
                perm = rng.permutation(n)
                for s in range(0, n, 1024):
                    b = perm[s:s + 1024]
                    diag = net.train_supervised(X[b], M[b], T[b], R[b], lr=args.lr)
            path = os.path.join(OUT, f"round_{rnd:02d}.npz")
            net.save(path)
            current = path

            wa, wb = parallel_match(pool, ("net", path, 0), ("net", start, 0), args.eval_pairs,
                                    seed=900_000 + rnd, workers=args.workers)
            rec = {"round": rnd, "samples_new": len(a), "buffer": n, "deals": deals,
                   "gen_sec": round(t_gen, 1), "sec": round(time.time() - t0, 1),
                   "net_vs_start": round(wa / (wa + wb), 4), "wins": [wa, wb],
                   **{k: round(v, 4) for k, v in diag.items()}}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"round {rnd}: {len(a)} new decisions from {deals} deals ({t_gen:.0f}s); "
                  f"imitation acc {diag['accuracy']:.3f}; new net vs start net "
                  f"{wa}:{wb} ({wa / (wa + wb):.1%})", flush=True)


if __name__ == "__main__":
    main()
