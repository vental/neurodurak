"""Measure saved networks against the bots, on the same deals for every network.

    python -m durak_train.evaluate runs/a/last.pt runs/b/last.pt --vs bot1:10,bot5:10

`bot1:10` is 10 rounds of 256 games: 2560 games. By default every deal is played twice
with the seats swapped (`--no-mirror` for unrelated deals), so rounds are even. Every
network after the first is also compared with the first, deal by deal, with the interval
of that difference. Pairs and shared deals narrow the intervals by a few percent only
(RESULTS.md): for a difference known to ±1 p.p. against bot5 play about 16,500 games a
network (`bot5:64`). Results go to stdout and, as JSON lines, to --out if given.

`+late` after a checkpoint (or --late-search for all of them) measures the hybrid: with
one or two cards in the deck the network's seat plays bot5's search over every possible
deal. To see what the search adds, name the checkpoint twice:

    python -m durak_train.evaluate runs/a/last.pt runs/a/last.pt+late --vs bot1:64,bot5:64

`+search` chooses the network's moves by rollouts while the deck is not empty (see
`search.py`); its settings may follow: `+search:deals=32,top=3,z=2`. Both together, the
strongest and slowest: `runs/a/last.pt+search+late`.
"""

import argparse
import json
import time

import durak_rs
import torch

from .model import load
from .play import describe, difference, play_rounds, summarize
from .search import Search


def parse_spec(spec: str, late: bool) -> tuple[str, bool, Search | None]:
    """`PATH[+late][+search[:settings]]`, the additions in any order: the path, whether the
    last deck cards are played by search, and the rollouts' settings if any."""
    path, *extras = spec.split("+")
    search = None
    while extras and (extras[-1] == "late" or extras[-1].partition(":")[0] == "search"):
        extra = extras.pop()
        if extra == "late":
            late = True
        else:
            search = Search.parse(extra.partition(":")[2])
    return "+".join([path, *extras]), late, search


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "checkpoints",
        nargs="+",
        help="saved networks; PATH+late plays the last deck cards by search, PATH+search[:deals=16,top=4,bouts=1,z=1] "
        "chooses moves by rollouts",
    )
    p.add_argument("--vs", default="bot1:10,bot5:10", help="opponent:rounds,... (rounds of --games games)")
    p.add_argument("--games", type=int, default=256, help="games played at once")
    p.add_argument("--seed", type=int, default=7_000_001)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu", help="where the network runs; cuda pays off with +search")
    p.add_argument("--out", help="append JSON lines here")
    p.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="play every deal twice with the seats swapped (rounds must be even)",
    )
    p.add_argument(
        "--late-search",
        action="store_true",
        help="with one or two cards in the deck the network's seat plays bot5's search (for every checkpoint)",
    )
    p.add_argument(
        "--late-budget",
        type=int,
        default=durak_rs.LATE_SEARCH_BUDGET,
        help="positions that search may visit in one deal (bot5's own limit is 200000)",
    )
    p.add_argument(
        "--endgame",
        choices=("auto", "net", "solver"),
        default="auto",
        help="who plays the network's endgame: as in training (auto), the network, or bot4's exact play",
    )
    args = p.parse_args(argv)
    vs = [(name, int(rounds or 1)) for name, _, rounds in (part.partition(":") for part in args.vs.split(","))]
    if args.mirror and any(rounds % 2 for _, rounds in vs):
        p.error("mirrored deals come in pairs: give even rounds or --no-mirror")
    if args.threads:
        torch.set_num_threads(args.threads)
    out = open(args.out, "a") if args.out else None
    first = {}  # opponent -> (results of the first checkpoint, who played its endgame)
    for spec in args.checkpoints:
        path, late, search = parse_spec(spec, args.late_search)
        model, ckpt = load(path)
        model.to(args.device)
        how = (", last deck cards by search" if late else "") + (f", rollouts: {search.describe()}" if search else "")
        print(f"{path} (step {ckpt.get('step')}, {ckpt.get('samples', 0):,} samples{how})", flush=True)
        for name, rounds in vs:
            net_endgame = ckpt.get("net_endgame", False) if args.endgame == "auto" else args.endgame == "net"
            t = time.time()
            tally = {}
            results = play_rounds(
                model, name, rounds, args.device, args.games, args.seed, net_endgame, args.mirror, late, args.late_budget,
                search, tally,
            )
            r = summarize(results, name, net_endgame, args.mirror, time.time() - t, late, search)
            print(f"  {describe(r)}", flush=True)
            if search:
                r.update({f"search_{k}": v for k, v in tally.items()})
                n, searched = max(r["games"], 1), max(tally["searched"], 1)
                print(
                    f"    rollouts: {tally['searched'] / n:.1f} of {tally['decisions'] / n:.1f} decisions a game, "
                    f"another move than the network's in {100 * tally['switched'] / searched:.1f}% of them, "
                    f"{tally['rows'] / searched:.0f} positions a decision",
                    flush=True,
                )
            if name in first:
                diff, ci, units = difference(results, first[name], args.mirror)
                r.update(vs_first=diff, vs_first_ci=ci, vs_first_units=units)
                print(f"    against the first network on the same deals: {100 * diff:+.1f} ± {100 * ci:.1f} p.p.", flush=True)
            else:
                first[name] = results
            if out:
                out.write(json.dumps({"checkpoint": spec, "step": ckpt.get("step"), "samples": ckpt.get("samples"), **r}) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
