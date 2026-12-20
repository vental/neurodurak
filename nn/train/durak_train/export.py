"""Take a saved network out of PyTorch: its weights in one plain file that the Rust
forward pass reads (`nn/core/src/net.rs`), and decisions with PyTorch's answers to check
that forward pass against, natively and in the browser.

    python -m durak_train.export runs/a/last.guess.pt --out runs/a/last.net --cases runs/a/last.cases

The weights file, little-endian:
    8 bytes   "DURAKNN1"
    8 x u32   hidden, layers, lstm, card_dim, kind_dim, canonical, outcomes, guess
    u32 + bytes   a note (UTF-8): where the weights come from
    u32       the number of tensors, then for each:
        u32 + bytes   its name in the PyTorch module
        u32, then as many u32   its shape
        f32 ...   the values, row-major

The cases file, little-endian:
    8 bytes   "DURAKCS1"
    4 x u32   decisions B, moves A, 1 with guesses, STATE_DIM
    f32 [B, STATE_DIM]   states
    u8  [B, HIST_LEN, 4] histories
    u32 [B + 1]          offsets of the decisions' moves
    u8  [A, 2]           moves
    f32 [A]              PyTorch's values of the moves
    f32 [B, 36]          PyTorch's guess logits (with guesses)
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

import durak_rs

from .model import QNet, load
from .play import choose_by
from .search import move_values, to_torch

CONFIG = ("hidden", "layers", "lstm", "card_dim", "kind_dim", "canonical", "outcomes", "guess")


def _text(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<I", len(b)) + b


def weights_bytes(model: QNet, note: str = "") -> bytes:
    """The weights file of a network."""
    out = [b"DURAKNN1", struct.pack("<8I", *(int(model.config[k]) for k in CONFIG)), _text(note)]
    tensors = model.state_dict()
    out.append(struct.pack("<I", len(tensors)))
    for name, t in tensors.items():
        a = t.detach().cpu().numpy().astype("<f4")
        out += [_text(name), struct.pack(f"<I{a.ndim}I", a.ndim, *a.shape), a.tobytes()]
    return b"".join(out)


@torch.no_grad()
def decisions(model: QNet, count: int, seed: int = 20_261_216, games: int = 64) -> dict:
    """`count` decisions of games the network plays against itself and bot5, the endgame
    included, picked evenly from all it met on the way: an observation of them."""
    model.eval()
    env = durak_rs.VecEnv(games=games, seed=seed, opponents=["net", "bot5"], net_endgame=True)
    rng = np.random.default_rng(seed)
    met = {"state": [], "hist": [], "moves": []}
    seen = 0
    while seen < 4 * count:
        obs = env.observe(min=games // 2)
        values = move_values(model, obs, "cpu")
        env.step(obs["ids"], choose_by(values, obs, 0.05, rng))
        env.take_samples()
        env.take_outcomes()
        met["state"].append(obs["state"])
        met["hist"].append(obs["hist"])
        met["moves"] += np.split(obs["actions"], obs["offsets"][1:-1])
        seen += len(obs["ids"])
    keep = np.sort(rng.choice(seen, count, replace=False))
    moves = [met["moves"][i] for i in keep]
    return {
        "state": np.concatenate(met["state"])[keep],
        "hist": np.concatenate(met["hist"])[keep],
        "actions": np.concatenate(moves),
        "offsets": np.concatenate([[0], np.cumsum([len(m) for m in moves])]).astype(np.int64),
    }


@torch.no_grad()
def answers(model: QNet, obs: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """PyTorch's values of an observation's moves and, with a guess head, its guess logits."""
    model.eval()
    state, hist, actions, offsets = to_torch(obs, "cpu")
    values = model.moves(state, hist, actions, offsets).float().numpy()
    guess = model.guess(state, hist).float().numpy() if model.guesser is not None else None
    return values, guess


def cases_bytes(obs: dict, values: np.ndarray, guess: np.ndarray | None) -> bytes:
    """The cases file of an observation and PyTorch's answers to it."""
    b, a = len(obs["state"]), len(obs["actions"])
    return b"".join(
        [
            b"DURAKCS1",
            struct.pack("<4I", b, a, int(guess is not None), durak_rs.STATE_DIM),
            obs["state"].astype("<f4").tobytes(),
            obs["hist"].astype(np.uint8).tobytes(),
            obs["offsets"].astype("<u4").tobytes(),
            obs["actions"].astype(np.uint8).tobytes(),
            values.astype("<f4").tobytes(),
            guess.astype("<f4").tobytes() if guess is not None else b"",
        ]
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="a saved network")
    p.add_argument("--out", help="the weights file (by default the checkpoint's name with .net)")
    p.add_argument("--cases", help="also write decisions with PyTorch's answers here")
    p.add_argument("--count", type=int, default=2000, help="decisions in the cases file")
    p.add_argument("--seed", type=int, default=20_261_216)
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    model, ckpt = load(args.checkpoint)
    out = Path(args.out) if args.out else Path(args.checkpoint).with_suffix(".net")
    step, samples = ckpt.get("step"), ckpt.get("samples")
    note = f"{args.checkpoint}" + (f", step {step}" if step is not None else "") + (f", {samples} samples" if samples else "")
    data = weights_bytes(model, note)
    out.write_bytes(data)
    print(f"{out}: {len(data):,} bytes, {sum(t.numel() for t in model.state_dict().values()):,} values; {note}")
    if args.cases:
        obs = decisions(model, args.count, args.seed)
        values, guess = answers(model, obs)
        data = cases_bytes(obs, values, guess)
        Path(args.cases).write_bytes(data)
        how = "values and guesses" if guess is not None else "values"
        print(f"{args.cases}: {len(data):,} bytes, {len(obs['state'])} decisions with {len(values)} moves, PyTorch's {how}")


if __name__ == "__main__":
    main()
