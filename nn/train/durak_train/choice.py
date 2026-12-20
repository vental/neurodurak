"""Does the network pick good moves, not just value positions well? With one or two cards
in the deck the exact value of every move is known (each deal the player cannot rule out
solved and averaged, as bot5 plays), so compare the network's choice with it.

    python -m durak_train.choice runs/a/step20126.pt runs/a/last.pt --positions 4000

The network plays itself without exploring. For its decisions with 1-2 cards in the deck
where the moves do not all have the same value: how often it picks a best move, how much
it loses on average (best value minus the value of its move, on the -1..+1 scale), and,
for reference, what a random legal move would get. Also the spread of the network's
values across the moves of one decision, near the end of the deck and earlier.
"""

import argparse

import numpy as np
import torch

import durak_rs

from .calibration import DECK
from .model import load
from .play import choose
from .search import to_torch


@torch.no_grad()
def measure(model, positions: int, games: int, seed: int, opponent: str) -> dict:
    env = durak_rs.VecEnv(games=games, seed=seed, opponents=[opponent], solve_at_empty=True)
    best = regret = rand_best = rand_regret = same = 0
    n = 0
    spread_late, spread_early = [], []
    rank_corr = []
    while n < positions:
        obs = env.observe(min=max(1, games // 4))
        state, hist, actions, offsets = to_torch(obs, "cpu")
        values = model.moves(state, hist, actions, offsets).numpy()
        off = obs["offsets"]
        choice = choose(model, obs, "cpu")
        deck = np.rint(obs["state"][:, DECK] * 24).astype(int)
        for k in range(len(obs["ids"])):
            v = values[off[k] : off[k + 1]]
            if len(v) > 1:
                (spread_late if deck[k] <= 2 else spread_early).append(v.std())
        late = np.nonzero((deck >= 1) & (deck <= 2))[0]
        if len(late):
            exact = env.late_values(obs["ids"][late])
            for k, e in zip(late, exact):
                if e is None:
                    continue
                e = np.asarray(e)
                if e.max() - e.min() < 1e-6:
                    same += 1
                    continue
                n += 1
                top = e.max()
                c = choice[k]
                best += e[c] >= top - 1e-6
                regret += top - e[c]
                rand_best += (e >= top - 1e-6).mean()
                rand_regret += (top - e).mean()
                v = values[off[k] : off[k + 1]]
                rv, re = v.argsort().argsort(), e.argsort().argsort()
                if rv.std() > 0 and re.std() > 0:
                    rank_corr.append(np.corrcoef(rv, re)[0, 1])
        env.step(obs["ids"], choice)
        env.take_samples()
        env.take_outcomes()
    return {
        "positions": n,
        "all_equal": same,
        "best": best / n,
        "regret": regret / n,
        "random_best": rand_best / n,
        "random_regret": rand_regret / n,
        "rank_corr": float(np.mean(rank_corr)),
        "spread_late": float(np.mean(spread_late)),
        "spread_early": float(np.mean(spread_early)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--positions", type=int, default=4000)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--opponent", default="net")
    p.add_argument("--seed", type=int, default=9_100_001)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    for path in args.checkpoints:
        model, ckpt = load(path)
        model.eval()
        r = measure(model, args.positions, args.games, args.seed, args.opponent)
        print(
            f"{path} (step {ckpt.get('step', '?')}): {r['positions']:,} late decisions where the move matters "
            f"({r['all_equal']:,} where it does not)\n"
            f"  best move {100 * r['best']:.1f}% (random {100 * r['random_best']:.1f}%), "
            f"loss per move {r['regret']:.3f} (random {r['random_regret']:.3f}), rank correlation {r['rank_corr']:.2f}\n"
            f"  spread of the network's values across moves: deck 1-2 {r['spread_late']:.3f}, deck 3+ {r['spread_early']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
