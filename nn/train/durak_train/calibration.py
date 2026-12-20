"""How well does a network know where the game is heading? For the moves it plays, compare
its value of the move with the result the game then got, by cards left in the deck.

    python -m durak_train.calibration runs/a/last.pt [runs/b/last.pt ...] --opponent net --samples 300000

The network plays without exploring (self-play by default) and its seat plays the endgame
exactly; with the deck empty the game ends with the solver's exact result. So a move made
with 1-2 cards in the deck is labelled with how the endgame it led to came out under best
play. Per deck size: R² (1 - mean squared error / variance of the results: 0 is no better
than always guessing the average, 1 is perfect), and how often the sign of the value
matches the result in games that were won or lost.
"""

import argparse

import numpy as np
import torch

import durak_rs

from .model import load
from .play import choose

DECK = 8 * 36 + 4  # state index of deck size / 24
BINS = [(1, 2), (3, 4), (5, 6), (7, 10), (11, 16), (17, 24)]


@torch.no_grad()
def collect(model, opponent: str, samples: int, games: int, seed: int, threads: int):
    env = durak_rs.VecEnv(games=games, seed=seed, opponents=[opponent], solve_at_empty=True)
    deck, value, reward = [], [], []
    have = 0
    while have < samples:
        obs = env.observe(min=max(1, games // 4))
        env.step(obs["ids"], choose(model, obs, "cpu"))
        env.take_outcomes()
        s = env.take_samples()
        if not len(s["reward"]):
            continue
        state = torch.from_numpy(s["state"])
        out, _, _ = model(state, torch.from_numpy(s["hist"]), torch.from_numpy(s["action"]))
        deck.append(np.rint(s["state"][:, DECK] * 24).astype(int))
        value.append(model.value(out).numpy())
        reward.append(s["reward"])
        have += len(s["reward"])
    return np.concatenate(deck), np.concatenate(value), np.concatenate(reward)


def report(deck, value, reward) -> list[dict]:
    rows = []
    for lo, hi in BINS:
        m = (deck >= lo) & (deck <= hi)
        v, r = value[m], reward[m]
        var = r.var()
        mse = ((v - r) ** 2).mean()
        decided = r != 0
        rows.append(
            {
                "deck": f"{lo}-{hi}",
                "n": int(m.sum()),
                "mean_result": float(r.mean()),
                "r2": float(1 - mse / var) if var > 0 else float("nan"),
                "sign": float((np.sign(v[decided]) == r[decided]).mean()),
                "mean_value": float(v.mean()),
            }
        )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--opponent", default="net")
    p.add_argument("--samples", type=int, default=300_000)
    p.add_argument("--games", type=int, default=512)
    p.add_argument("--seed", type=int, default=9_000_001)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    for path in args.checkpoints:
        model, ckpt = load(path)
        model.eval()
        deck, value, reward = collect(model, args.opponent, args.samples, args.games, args.seed, args.threads)
        print(f"{path} (step {ckpt.get('step', '?')}) vs {args.opponent}: {len(reward):,} moves")
        print("  deck   moves     result  value    R²     sign right")
        for r in report(deck, value, reward):
            print(
                f"  {r['deck']:>5} {r['n']:>8,}  {r['mean_result']:+.3f}  {r['mean_value']:+.3f}  "
                f"{r['r2']:.3f}  {100 * r['sign']:.1f}%"
            )


if __name__ == "__main__":
    main()
