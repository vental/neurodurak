"""Where the time goes when a network plays: decisions per second, the caller's time
(waiting for games, choosing moves, stepping) and the pool's time by kind of work.

    python -m durak_train.bench runs/B-suits/last.pt --seconds 60 --opponents net:8,bot1:1,bot4:1 [--solve-at-empty]
"""

import argparse
import time

import numpy as np
import torch

import durak_rs

from .dmc import parse_opponents
from .model import load
from .play import choose


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--games", type=int, default=1024)
    p.add_argument("--opponents", default="net:8,bot1:1,bot4:1")
    p.add_argument("--solve-at-empty", action="store_true")
    p.add_argument("--solve-budget", type=int, default=300_000)
    p.add_argument("--net-endgame", action="store_true")
    p.add_argument("--solve-vs-bot1", action="store_true")
    p.add_argument("--retry-solve", action="store_true")
    p.add_argument("--epsilon", type=float, default=0.01)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    model, _ = load(args.checkpoint)
    model.eval()
    rng = np.random.default_rng(args.seed)
    env = durak_rs.VecEnv(
        games=args.games,
        seed=args.seed,
        opponents=parse_opponents(args.opponents),
        solve_at_empty=args.solve_at_empty,
        solve_budget=args.solve_budget,
        net_endgame=args.net_endgame,
        solve_vs_bot1=args.solve_vs_bot1,
        retry_solve=args.retry_solve,
    )
    # Warm up: the first decisions of every game are cheap and not typical.
    for _ in range(20):
        obs = env.observe(min=args.games // 2)
        env.step(obs["ids"], choose(model, obs, "cpu", args.epsilon, rng))
    env.take_stats(), env.take_outcomes(), env.take_samples()

    waiting = choosing = stepping = 0.0
    decisions = games = samples = 0
    start = time.time()
    while time.time() - start < args.seconds:
        t = time.time()
        obs = env.observe(min=args.games // 2)
        t1 = time.time()
        choice = choose(model, obs, "cpu", args.epsilon, rng)
        t2 = time.time()
        env.step(obs["ids"], choice)
        t3 = time.time()
        waiting, choosing, stepping = waiting + t1 - t, choosing + t2 - t1, stepping + t3 - t2
        decisions += len(obs["ids"])
        games += len(env.take_outcomes()["result"])
        samples += len(env.take_samples()["reward"])
    wall = time.time() - start
    s = env.take_stats()

    print(f"{args.checkpoint}, opponents {args.opponents}, solve_at_empty={args.solve_at_empty} budget {args.solve_budget:,} net_endgame={args.net_endgame} solve_vs_bot1={args.solve_vs_bot1} retry_solve={args.retry_solve}")
    print(f"  {decisions / wall:,.0f} decisions/s, {games / wall:,.1f} games/s, {samples / wall:,.0f} samples/s")
    print(
        f"  caller: waiting for games {100 * waiting / wall:.0f}%, choosing (network) {100 * choosing / wall:.0f}%, "
        f"step {100 * stepping / wall:.0f}%"
    )
    busy = s["busy_ns"] / 1e9
    print(
        f"  pool: {busy:.0f} thread-seconds busy ({busy / wall:.1f} threads on average), "
        f"{1e6 * busy / max(1, decisions):.0f} µs per decision"
    )
    other = s["busy_ns"] - s["endgame_ns"] - s["bot_ns"] - s["solve_ns"]
    for name, ns, n in [
        ("endgame moves (network seat)", s["endgame_ns"], s["endgame_moves"]),
        ("bot moves", s["bot_ns"], s["bot_moves"]),
        ("one-off solves", s["solve_ns"], s["solves"]),
        ("rules, encoding, the rest", other, None),
    ]:
        per = f", {ns / n / 1e6:.2f} ms each × {n:,}" if n else ""
        print(f"    {name}: {100 * ns / max(1, s['busy_ns']):.0f}%{per}")
    if s["solves"]:
        print(f"    solves out of budget: {s['solves_failed']} of {s['solves']}")


if __name__ == "__main__":
    main()
