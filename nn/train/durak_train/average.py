"""Average the weights of several checkpoints of one run into a new checkpoint.

    python -m durak_train.average runs/a --last 5          # the run's newest five -> runs/a/avg5.pt
    python -m durak_train.average runs/a/step100.pt runs/a/step200.pt --out runs/a/mean.pt

Training goes with a constant step size, so the last checkpoints of a run wander around
a point instead of settling in it, and their plain mean may play better than any of
them. Whether it does is a thing to measure (`nn/core/examples/netbot.rs`), not to assume.

A checkpoint of `dmc.py` holds the network's config, its weights, the optimizer's state
and the run's counters. What becomes of each:
- the weights are averaged tensor by tensor, every checkpoint counting the same. They
  are all floats: the network has no normalization layers, so there are no running
  statistics to treat apart. A tensor that is not of floats must be the same in every
  checkpoint and is kept as it is;
- the config and `net_endgame` must be the same in every checkpoint;
- the optimizer's state is left out: Adam's moments belong to one point of the run, and
  their mean is not the moments of the mean. `dmc.py --resume` starts such a checkpoint
  with a fresh optimizer;
- the counters (step, samples, decisions, session, minutes) and anything else are the
  newest checkpoint's, and `averaged` lists the steps of what went in.
"""

import argparse
import re
from pathlib import Path

import torch

LEFT_OUT = ("weights", "optimizer")


def newest(run: Path, count: int) -> list[Path]:
    """The last `count` checkpoints of a run, oldest first: `step<N>.pt` by N, then `last.pt`
    unless it is the newest of those saved once more."""
    steps = sorted((int(m[1]), p) for p in run.iterdir() if (m := re.fullmatch(r"step(\d+)\.pt", p.name)))
    paths = [p for _, p in steps]
    last = run / "last.pt"
    if last.exists():
        at = torch.load(last, map_location="cpu", weights_only=False).get("step")
        if not steps or at != steps[-1][0]:
            paths.append(last)
    if count < 1 or count > len(paths):
        raise ValueError(f"{run}: {len(paths)} checkpoints, not {count}")
    return paths[-count:]


def average(checkpoints: list[dict]) -> dict:
    """A checkpoint with the mean of the weights of `checkpoints` (oldest first)."""
    if not checkpoints:
        raise ValueError("nothing to average")
    last = checkpoints[-1]
    for c in checkpoints:
        if c["config"] != last["config"] or c.get("net_endgame", False) != last.get("net_endgame", False):
            raise ValueError("the checkpoints are of different networks: their configs differ")
        if {k: v.shape for k, v in c["weights"].items()} != {k: v.shape for k, v in last["weights"].items()}:
            raise ValueError("the checkpoints are of different networks: their tensors differ")
    weights = {}
    for name, tensor in last["weights"].items():
        every = torch.stack([c["weights"][name] for c in checkpoints])
        if tensor.is_floating_point():
            weights[name] = every.double().mean(0).to(tensor.dtype)
        elif (every == tensor).all():
            weights[name] = tensor.clone()
        else:
            raise ValueError(f"{name} is not of floats and differs between the checkpoints: nothing to average")
    kept = {k: v for k, v in last.items() if k not in LEFT_OUT}
    return {**kept, "weights": weights, "averaged": [c.get("step") for c in checkpoints]}


def distance(a: dict, b: dict) -> float:
    """How far the weights of `a` are from those of `b`, as a share of the length of `b`'s."""
    floats = [k for k, v in b.items() if v.is_floating_point()]
    gap = sum(float(((a[k].double() - b[k].double()) ** 2).sum()) for k in floats)
    return (gap / sum(float((b[k].double() ** 2).sum()) for k in floats)) ** 0.5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", help="saved networks of one run, or the run's folder with --last")
    p.add_argument("--last", type=int, default=0, help="of a run's folder: its newest so many checkpoints, last.pt counted")
    p.add_argument("--out", help="where to save (by default avg<K>.pt in the run's folder)")
    args = p.parse_args(argv)
    paths = [Path(c) for c in args.checkpoints]
    out = Path(args.out) if args.out else None
    if args.last:
        if len(paths) != 1 or not paths[0].is_dir():
            p.error("--last goes with one folder of a run")
        out = out or paths[0] / f"avg{args.last}.pt"
        try:
            paths = newest(paths[0], args.last)
        except ValueError as e:
            p.error(str(e))
    elif out is None or any(c.is_dir() for c in paths):
        p.error("checkpoints and --out, or a run's folder and --last")
    loaded = [torch.load(c, map_location="cpu", weights_only=False) for c in paths]
    try:
        mean = average(loaded)
    except ValueError as e:
        p.error(str(e))
    torch.save(mean, out)
    print(f"{out}: the mean of {len(paths)} checkpoints, the optimizer's state left out")
    for path, c in zip(paths, loaded):
        minutes = f", minute {c['minutes']:.0f}" if "minutes" in c else ""
        apart = 100 * distance(mean["weights"], c["weights"])
        print(f"  {path}: step {c.get('step')}{minutes}; the mean is {apart:.2f}% of its length away")


if __name__ == "__main__":
    main()
