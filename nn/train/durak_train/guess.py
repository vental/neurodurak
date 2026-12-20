"""Teach a saved network to guess the opponent's hand: a second head on its frozen body.

    python -m durak_train.guess runs/a/step100.pt --minutes 10

The network plays as in training; from every decision the head learns which of the cards
the player has not seen the opponent holds. Nothing else in the network changes, so it
plays exactly as before. The guess is for dealing the hidden cards in rollouts
(`search.py`, `+search:guess=1`). The result is saved next to the checkpoint as
NAME.guess.pt. (`dmc.py --guess` trains the head together with the network instead.)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import durak_rs

from .dmc import Buffer, parse_opponents
from .model import UNSEEN, hand_bits, load, save, with_guess
from .play import choose


@torch.no_grad()
def measure(model, batch) -> dict:
    """On a batch of samples, per card the player has not seen: the cross-entropy of the
    guess (nats), of knowing only how many cards the opponent hides, and how well the
    chances add up to that number."""
    state, hist, _, _, opp_hand = batch
    unseen = state[:, UNSEEN * 36 : (UNSEEN + 1) * 36]
    target = hand_bits(opp_hand) * unseen  # the hidden part of the hand
    logits = model.guess(state, hist)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    cards = unseen.sum(1).clamp(min=1)
    even = (target.sum(1) / cards).clamp(1e-6, 1 - 1e-6)
    even_bce = -(even.log() * target.sum(1) + (1 - even).log() * (cards - target.sum(1)))
    return {
        "guess": float((bce * unseen).sum() / unseen.sum()),
        "even": float(even_bce.sum() / unseen.sum()),
        "expected_cards": float((logits.sigmoid() * unseen).sum(1).mean()),
        "hidden_cards": float(target.sum(1).mean()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--out", help="where to save (default: NAME.guess.pt next to the checkpoint)")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--steps", type=int, default=0, help="stop after this many training steps if that comes first (0: by time only)")
    p.add_argument("--opponents", default="net:8,bot1:1,bot5:1", help="who the network plays while the head learns")
    p.add_argument("--games", type=int, default=1024, help="games played at once")
    p.add_argument("--epsilon", type=float, default=0.01, help="share of random moves, as in training")
    p.add_argument("--buffer", type=int, default=200_000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--report-every", type=float, default=30, help="seconds between progress lines")
    p.add_argument("--seed", type=int, default=5_000_011)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    model, ckpt = load(args.checkpoint)
    model = with_guess(model).to(args.device)
    for q in model.parameters():
        q.requires_grad_(False)
    for q in model.guesser.parameters():
        q.requires_grad_(True)
    opt = torch.optim.Adam(model.guesser.parameters(), lr=args.lr)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = durak_rs.VecEnv(
        games=args.games, seed=args.seed, opponents=parse_opponents(args.opponents), solve_at_empty=True,
        net_endgame=ckpt.get("net_endgame", False), retry_solve=True,
    )
    buf = Buffer(args.buffer)
    shuffle = model.canonical  # the three plain suits are interchangeable, as in training
    start = last = time.time()
    seen, steps, owed, loss_sum, loss_n = 0, 0, 0.0, 0.0, 0
    print(f"{args.checkpoint}: the guess head learns for {args.minutes:g} min on {args.device}", flush=True)
    while time.time() - start < args.minutes * 60 and not (args.steps and steps >= args.steps):
        obs = env.observe(min=max(1, args.games // 2))
        env.step(obs["ids"], choose(model, obs, args.device, args.epsilon, rng))
        samples = env.take_samples()
        env.take_outcomes()
        n = len(samples["reward"])
        if n:
            buf.add(samples)
            seen += n
            owed += n / args.batch  # every sample is used about once
        while owed >= 1 and buf.filled >= min(args.buffer, 20 * args.batch):
            owed -= 1
            state, hist, action, _, opp_hand = buf.batch(args.batch, rng, args.device)
            _, guess, relabel = model(state, hist, action, shuffle)
            loss = model.guess_loss(guess, relabel, state, opp_hand)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            loss_sum += loss.item()
            loss_n += 1
        if time.time() - last > args.report_every and loss_n:
            m = measure(model, buf.batch(8 * args.batch, rng, args.device))
            print(
                f"  {(time.time() - start) / 60:5.1f} min  step {steps}  samples {seen:,}  loss {loss_sum / loss_n:.4f}  "
                f"(knowing only the number of cards: {m['even']:.4f})",
                flush=True,
            )
            last, loss_sum, loss_n = time.time(), 0.0, 0
    # Fresh positions for the final word: the buffer's newest are not trained on much.
    m = measure(model, buf.batch(min(buf.filled, 32 * args.batch), rng, args.device))
    print(
        f"per unseen card: guess {m['guess']:.4f} nats, knowing only the number of hidden cards {m['even']:.4f}; "
        f"the chances add up to {m['expected_cards']:.2f} cards, the opponent hides {m['hidden_cards']:.2f}",
        flush=True,
    )
    out = Path(args.out) if args.out else Path(args.checkpoint).with_suffix(".guess.pt")
    extra = {k: v for k, v in ckpt.items() if k not in ("config", "weights", "optimizer")}
    save(model.cpu(), out, **extra, guess_samples=seen, guess_steps=steps, guess=m)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
