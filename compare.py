"""Head-to-head comparison of two agents in parallel duplicate Bummerls.

Usage:  .venv/bin/python compare.py search:models/expert/round_08.npz:128 search:models/ckpt_2700.npz:128 --pairs 360
Agent spec: oracle:<path> (cheats, for measurement)  or  net:<path>  or  search:<path>:<worlds>[:points|bummerl[:inference factor]]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

from expert_iter import parallel_match  # noqa: E402


def spec(s: str):
    parts = s.split(":")
    if parts[0] == "search":
        return ("search", parts[1], int(parts[2]) if len(parts) > 2 else 128,
                parts[3] if len(parts) > 3 else "points", int(parts[4]) if len(parts) > 4 else 0)
    if parts[0] == "oracle":
        return ("oracle", parts[1], 0)
    return ("net", parts[1], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--pairs", type=int, default=360)
    ap.add_argument("--seed", type=int, default=123_456)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        wa, wb = parallel_match(pool, spec(args.a), spec(args.b), args.pairs, args.seed, args.workers)
    n = wa + wb
    p = wa / n
    se = math.sqrt(p * (1 - p) / n)
    elo = -400 * math.log10(1 / min(max(p, 1e-3), 1 - 1e-3) - 1)
    print(f"{args.a}  vs  {args.b}: {wa}:{wb} = {p:.1%} ± {1.96 * se:.1%} (95%)  ≈ {elo:+.0f} Elo  "
          f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
