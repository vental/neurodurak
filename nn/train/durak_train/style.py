"""How a network plays, in a few numbers: how often it takes when it could beat, passes
when it could throw in, spends trumps, and how long its games are. To compare checkpoints
when the strength changes and the reason is not clear.

    python -m durak_train.style runs/a/step20126.pt runs/a/last.pt --vs bot1 --games 2048
"""

import argparse

import numpy as np
import torch

import durak_rs

from .calibration import DECK
from .model import load
from .play import choose

TRUMP = 8 * 36  # one-hot trump suit
ATTACK, BEAT, TAKE, PASS = 1, 2, 3, 4
PHASE = DECK + 4  # attack, defend, throw flags: after deck size, both hand sizes and the attacker flag


@torch.no_grad()
def measure(model, opponent: str, games: int, seed: int) -> dict:
    env = durak_rs.VecEnv(games=256, seed=seed, opponents=[opponent], solve_at_empty=True)
    c = {k: 0 for k in ("decisions", "defend", "take", "throw", "pass", "attack", "attack_trump",
                        "beat", "beat_trump", "beat_trump_avoidable", "early_take", "early_defend")}
    results = []
    while len(results) < games:
        obs = env.observe(min=64)
        choice = choose(model, obs, "cpu")
        off, acts, st = obs["offsets"], obs["actions"], obs["state"]
        for k in range(len(obs["ids"])):
            a = acts[off[k] : off[k + 1]]
            kind, card = a[choice[k]]
            trump = int(np.argmax(st[k, TRUMP : TRUMP + 4]))
            is_trump = lambda x: x > 0 and (x - 1) // 9 == trump
            phase_throw = st[k, PHASE + 2] > 0
            early = st[k, DECK] * 24 > 12
            c["decisions"] += 1
            kinds = set(a[:, 0])
            if TAKE in kinds and BEAT in kinds:
                c["defend"] += 1
                c["take"] += kind == TAKE
                c["early_defend"] += early
                c["early_take"] += early and kind == TAKE
            if kind == BEAT:
                c["beat"] += 1
                if is_trump(card):
                    c["beat_trump"] += 1
                    c["beat_trump_avoidable"] += any(x == BEAT and not is_trump(y) for x, y in a)
            if phase_throw and PASS in kinds:
                c["throw"] += 1
                c["pass"] += kind == PASS
            if kind == ATTACK and not phase_throw:
                c["attack"] += 1
                c["attack_trump"] += is_trump(card)
        env.step(obs["ids"], choice)
        env.take_samples()
        results += list(env.take_outcomes()["result"])
    r = np.array(results[:games])
    return {**c, "games": len(r), "durak": float((r == -1).mean()), "results": len(results)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--vs", default="bot1")
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--seed", type=int, default=9_200_001)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    for path in args.checkpoints:
        model, ckpt = load(path)
        model.eval()
        c = measure(model, args.vs, args.games, args.seed)
        pct = lambda a, b: 100 * c[a] / max(1, c[b])
        print(
            f"{path} (step {ckpt.get('step', '?')}) vs {args.vs}: durak {100 * c['durak']:.1f}%, "
            f"{c['decisions'] / c['results']:.1f} decisions per game\n"
            f"  takes when it could beat {pct('take', 'defend'):.1f}% (deck > 12: {pct('early_take', 'early_defend'):.1f}%), "
            f"passes when it could throw in {pct('pass', 'throw'):.1f}%\n"
            f"  leads a trump {pct('attack_trump', 'attack'):.1f}%, beats with a trump {pct('beat_trump', 'beat'):.1f}% "
            f"(with a plain card possible {pct('beat_trump_avoidable', 'beat'):.1f}% of beats)",
            flush=True,
        )


if __name__ == "__main__":
    main()
