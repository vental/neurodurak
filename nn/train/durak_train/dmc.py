"""Deep Monte Carlo training, as in DouZero: the network plays many games at once
(`durak_rs.VecEnv`), every move it made is labelled with the final result of its game,
and the network's value of that move is fitted to the result (mean squared error).

    python -m durak_train.dmc --run first --minutes 30 [--resume auto]

Writes runs/<run>/: log.jsonl (one line per report and per evaluation), last.pt (every
--checkpoint-every minutes and at the end) and a checkpoint at every evaluation.

SIGTERM or SIGINT (a Kubernetes Job being stopped, Ctrl-C) ends the run cleanly: the
loop stops, last.pt is written and the final evaluation is skipped to stay within the
grace period. `--resume auto` continues from runs/<run>/last.pt when it exists; the
replay buffer is not saved and refills, and the games are dealt from a new seed.

`--search-time 0.5` adds a search's values to the results of games: for that share of the
loop's time, some of the pending decisions are searched (`search.try_moves`, the settings
in `--search`), and every move tried becomes one more training row, with the rollouts'
average as what its value is fitted to. A batch gets `--search-batch` such rows for every
played one. The games themselves go on as without it, unless `--search-act`.
"""

import argparse
import json
import os
import signal
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import durak_rs

from .model import QNet, load, save
from .play import choose_by, describe, evaluate
from .search import Search, move_values, search_rows, searchable, try_moves


def time_split(stats: dict, caller: dict, seconds: float) -> dict:
    """Where a report window's time went.

    pool: the Rust thread pool playing the games, as shares of its busy time, and how many
    threads were busy on average; caller: this loop's wall time (waiting for games,
    choosing moves with the network, training), as shares of the window."""
    busy = stats["busy_ns"]
    known = stats["endgame_ns"] + stats["bot_ns"] + stats["solve_ns"]
    pool = {
        "threads": busy / 1e9 / seconds,
        "solve": stats["solve_ns"] / max(1, busy),
        "endgame_moves": stats["endgame_ns"] / max(1, busy),
        "bots": stats["bot_ns"] / max(1, busy),
        "rest": (busy - known) / max(1, busy),
        "solves": stats["solves"],
        "solves_failed": stats["solves_failed"],
        "endgame_move_count": stats["endgame_moves"],
        "bot_move_count": stats["bot_moves"],
    }
    return {"pool": pool, "caller": {k: v / seconds for k, v in caller.items()}}


# Search rows wait for this many before batches take them, so that the first few are not
# drawn over and over.
SEARCH_ROWS_BEFORE_USE = 20_000


def describe_time(t: dict) -> str:
    p, c = t["pool"], t["caller"]
    failed = p["solves_failed"] / max(1, p["solves"])
    return (
        f"pool {p['threads']:.1f} threads: solve {100 * p['solve']:.0f}%, endgame moves {100 * p['endgame_moves']:.0f}%, "
        f"bots {100 * p['bots']:.0f}%, rest {100 * p['rest']:.0f}% (solves out of budget {100 * failed:.1f}%); "
        f"loop: wait {100 * c['wait']:.0f}%, choose {100 * c['choose']:.0f}%, train {100 * c['train']:.0f}%"
        + (f", search {100 * c['search']:.0f}%" if c.get("search") else "")
    )


class Buffer:
    """The latest `size` samples; batches are drawn at random."""

    def __init__(self, size: int):
        self.size = size
        self.state = np.zeros((size, durak_rs.STATE_DIM), np.float32)
        self.hist = np.zeros((size, durak_rs.HIST_LEN, durak_rs.TOKEN_DIM), np.int64)
        self.action = np.zeros((size, durak_rs.ACTION_DIM), np.int64)
        self.reward = np.zeros(size, np.float32)
        self.opp_hand = np.zeros(size, np.int64)
        self.next = 0
        self.filled = 0

    def add(self, s: dict):
        n = len(s["reward"])
        i = 0
        while i < n:  # in chunks that do not wrap around
            m = min(n - i, self.size - self.next)
            j = self.next
            self.state[j : j + m] = s["state"][i : i + m]
            self.hist[j : j + m] = s["hist"][i : i + m]
            self.action[j : j + m] = s["action"][i : i + m]
            self.reward[j : j + m] = s["reward"][i : i + m]
            self.opp_hand[j : j + m] = s["opp_hand"][i : i + m]
            self.next = (j + m) % self.size
            self.filled = min(self.size, self.filled + m)
            i += m

    def batch(self, n: int, rng: np.random.Generator, device) -> tuple:
        idx = rng.integers(0, self.filled, n)
        arrays = (self.state, self.hist, self.action, self.reward, self.opp_hand)
        return tuple(torch.from_numpy(a[idx]).to(device) for a in arrays)


def parse_opponents(text: str) -> list[str]:
    """"net:8,bot1:1" -> ["net"] * 8 + ["bot1"]"""
    out = []
    for part in text.split(","):
        name, _, weight = part.partition(":")
        out += [name] * int(weight or 1)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="name of the run: files go to runs/<run>/")
    p.add_argument("--runs", default="runs", help="directory for runs")
    p.add_argument("--resume", help="checkpoint to start from (weights and optimizer), or auto: runs/<run>/last.pt if any")
    p.add_argument("--minutes", type=float, default=30, help="stop after this long (this session)")
    p.add_argument("--checkpoint-every", type=float, default=10, help="minutes between saves of last.pt")
    p.add_argument("--games", type=int, default=1024, help="games played at once")
    p.add_argument("--opponents", default="net:8,bot1:1,bot4:1", help="opponent:weight,...; net is self-play")
    p.add_argument("--epsilon", type=float, default=0.01, help="share of random moves while training")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--buffer", type=int, default=200_000, help="samples kept to draw batches from")
    p.add_argument("--reuse", type=float, default=1.0, help="batches drawn per batch of new samples")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--canonical", action="store_true", help="rename suits so trumps are always suit 0")
    p.add_argument("--shuffle", action="store_true", help="shuffle the plain suits of training samples (needs --canonical)")
    p.add_argument("--outcomes", type=int, choices=(1, 3), default=1, help="1: value by MSE; 3: durak/draw/win")
    p.add_argument("--guess", type=float, default=0.0, help="weight of guessing the opponent's hand (0: no guess head)")
    p.add_argument(
        "--net-endgame",
        action="store_true",
        help="the network plays the endgame too (default: its seat plays bot4's exact endgame)",
    )
    p.add_argument(
        "--solve-vs-bot1",
        action="store_true",
        help="end training games against bot1 at the empty deck too, with the exact result against best play "
        "(default: play them out); evaluations still play out",
    )
    p.add_argument(
        "--retry-solve",
        action="store_true",
        help="when the one-off endgame solve runs out of budget, play to the end of the bout without search "
        "and solve again (default: play the game out, searching on every move)",
    )
    p.add_argument(
        "--search-time",
        type=float,
        default=0.0,
        help="share of the loop's time for searching decisions: the moves tried become training rows (0: none)",
    )
    p.add_argument("--search", default="guess=1", help="settings of that search, as after +search: in evaluate")
    p.add_argument("--search-roots", type=int, default=128, help="decisions searched at once")
    p.add_argument("--search-batch", type=float, default=0.25, help="search rows in a batch, for one played row")
    p.add_argument("--search-weight", type=float, default=1.0, help="weight of a search row, in played rows")
    p.add_argument("--search-buffer", type=int, default=1_000_000, help="search rows kept to draw batches from")
    p.add_argument("--search-act", action="store_true", help="play the search's move where a decision was searched")
    p.add_argument("--eval-every", type=float, default=10, help="minutes between evaluations")
    p.add_argument("--eval", default="bot1:10,bot5:10", help="opponent:rounds,... (rounds of 256 games each)")
    p.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluations play every deal twice with the seats swapped (rounds must be even)",
    )
    p.add_argument("--report-every", type=float, default=30, help="seconds between progress lines")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch default)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.shuffle and not args.canonical:
        p.error("--shuffle needs --canonical")
    evals = [(name, int(rounds or 1)) for name, _, rounds in (e.partition(":") for e in args.eval.split(",") if e)]
    if args.mirror and any(rounds % 2 for _, rounds in evals):
        p.error("--eval: mirrored deals come in pairs, give even rounds or --no-mirror")

    try:
        searching = Search.parse(args.search) if args.search_time > 0 else None
    except (ValueError, TypeError) as e:
        p.error(f"--search: {e}")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out = Path(args.runs) / args.run
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")
    if args.resume == "auto":
        args.resume = str(out / "last.pt") if (out / "last.pt").exists() else None

    def write(record: dict):
        log.write(json.dumps(record) + "\n")
        log.flush()

    step, seen, decisions = 0, 0, 0
    if args.resume:
        model, ckpt = load(args.resume)
        if ckpt.get("net_endgame", False) != args.net_endgame:
            p.error(f"{args.resume} was trained with net_endgame={ckpt.get('net_endgame', False)}; pass the same --net-endgame")
        step, seen, decisions = ckpt.get("step", 0), ckpt.get("samples", 0), ckpt.get("decisions", 0)
        print(f"resuming from {args.resume}: step {step}, {seen:,} samples", flush=True)
    else:
        config = dict(canonical=args.canonical, outcomes=args.outcomes, guess=args.guess > 0)
        model, ckpt = QNet(hidden=args.hidden, layers=args.layers, **config), {}
    if searching and model.outcomes != 1:
        p.error("--search-time: a search's values need a network with one outcome")
    if searching and searching.guess and model.guesser is None:
        p.error("--search: guess=1 needs a network with the guess head (--guess, or guess.py for a saved one)")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if "optimizer" in ckpt:
        opt.load_state_dict(ckpt["optimizer"])
    # Each session deals new games: a resumed run does not replay the games it has seen.
    session = ckpt.get("session", -1) + 1
    prior_minutes = ckpt.get("minutes", 0.0)
    seed = args.seed + 1_000_003 * session
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = sum(p.numel() for p in model.parameters())
    write({"event": "start", "args": vars(args), "params": params, "step": step, "session": session})
    print(f"{params:,} parameters on {device}; run {out}, session {session}", flush=True)

    opponents = parse_opponents(args.opponents)
    # Solving the endgame once: the same results and samples as playing it out, less work.
    env = durak_rs.VecEnv(
        games=args.games, seed=seed, opponents=opponents, solve_at_empty=True, net_endgame=args.net_endgame,
        solve_vs_bot1=args.solve_vs_bot1,
        retry_solve=args.retry_solve,
    )
    buf = Buffer(args.buffer)
    found = Buffer(args.search_buffer if searching else 1)  # moves valued by the search
    search_rows_in_batch = round(args.batch * args.search_batch) if searching else 0

    def total_minutes():
        return prior_minutes + (time.time() - start) / 60

    def checkpoint(path):
        # Written to a temporary file and renamed, so a stop halfway never leaves a broken checkpoint.
        tmp = path.with_suffix(".tmp")
        state = dict(step=step, samples=seen, decisions=decisions, session=session, minutes=total_minutes())
        save(model, tmp, optimizer=opt.state_dict(), net_endgame=args.net_endgame, **state)
        os.replace(tmp, path)

    stop = []

    def on_signal(signum, frame):
        stop.append(signal.Signals(signum).name)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_signal)

    def run_evals(tag):
        for name, rounds in evals:
            r = evaluate(model, name, rounds, device, net_endgame=args.net_endgame, mirror=args.mirror)
            print(f"  [{tag}] {describe(r)}", flush=True)
            write({"event": "eval", "step": step, "samples": seen, "minutes": total_minutes(), **r})

    start = time.time()
    next_report = start + args.report_every
    next_eval = start + 60 * args.eval_every
    next_save = start + 60 * args.checkpoint_every
    owed = 0.0  # batches to train on
    losses, results = defaultdict(list), defaultdict(list)
    window_t, window_decisions = start, 0
    caller = {"wait": 0.0, "choose": 0.0, "train": 0.0}
    looped, searched_for = 0.0, 0.0  # seconds in this loop so far, and of them in the search
    tally = defaultdict(float)  # the search in a report window
    env.take_stats()
    while time.time() - start < 60 * args.minutes and not stop:
        t0 = time.time()
        obs = env.observe(min=max(1, args.games // 2))
        t1 = time.time()
        model.eval()
        values = move_values(model, obs, device)
        moves = choose_by(values, obs, args.epsilon, rng)
        t2 = time.time()
        spent = 0.0  # on the search, in this turn of the loop
        if searching and searched_for < args.search_time * looped:
            wanted = searchable(obs, searching)
            if len(wanted) > args.search_roots:
                wanted = np.sort(rng.choice(wanted, args.search_roots, replace=False))
            if len(wanted):
                tried = try_moves(model, env, obs, values, wanted, device, searching, tally)
                rows = search_rows(obs, tried)
                found.add(rows)
                pick = tried.pick(searching.z)
                if args.search_act:
                    moves[wanted] = tried.order[np.arange(len(wanted)), pick]
                tally["decisions"] += len(wanted)
                tally["switched"] += int((pick > 0).sum())
                tally["moves"] += len(rows["reward"])
                tally["apart"] += float(np.nansum(np.abs(tried.mean() - tried.net)[tried.rank]))
            spent = time.time() - t2
        env.step(obs["ids"], moves)
        model.train()
        caller["wait"] += t1 - t0
        caller["choose"] += time.time() - t1 - spent
        if searching:
            caller["search"] = caller.get("search", 0.0) + spent
            searched_for += spent
        decisions += len(obs["ids"])
        window_decisions += len(obs["ids"])

        s = env.take_samples()
        n = len(s["reward"])
        if n:
            buf.add(s)
            seen += n
            owed += args.reuse * n / args.batch
        o = env.take_outcomes()
        for opp, r, a in zip(o["opponent"], o["result"], o["abandoned"]):
            results[opponents[opp]].append("abandoned" if a else int(r))

        t4 = time.time()
        while owed >= 1 and buf.filled >= args.batch:
            batch = buf.batch(args.batch, rng, device)
            extra = search_rows_in_batch if found.filled >= min(SEARCH_ROWS_BEFORE_USE, found.size) else 0
            if extra:
                batch = tuple(torch.cat(pair) for pair in zip(batch, found.batch(extra, rng, device)))
            state, hist, action, reward, opp_hand = batch
            loss, parts = model.loss(
                state, hist, action, reward, opp_hand, args.shuffle, args.guess,
                searched=extra, search_weight=args.search_weight,
            )  # fmt: skip
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 40.0)
            opt.step()
            for k, v in parts.items():
                losses[k].append(v)
            step += 1
            owed -= 1
        if device.type == "cuda":
            torch.cuda.synchronize()  # count the GPU's training work here, not in the next step
        caller["train"] += time.time() - t4

        now = time.time()
        looped += now - t0
        if now >= next_report:
            shares = {}
            for name, rs in results.items():
                played = [r for r in rs if r != "abandoned"]
                if played:
                    shares[name] = {"games": len(played), "durak": float(np.mean([r == -1 for r in played]))}
            rec = {
                "event": "report",
                "minutes": total_minutes(),
                "step": step,
                "samples": seen,
                "decisions": decisions,
                "decisions_per_s": window_decisions / (now - window_t),
                "loss": {k: float(np.mean(v)) for k, v in losses.items()},
                "training_games": shares,
                "time": time_split(env.take_stats(), caller, now - window_t),
            }
            if searching:
                rec["search"] = {
                    "decisions": int(tally["decisions"]),
                    "decisions_per_s": tally["decisions"] / (now - window_t),
                    "positions": int(tally["rows"]),  # valued by the network in the rollouts
                    # The search's move is not the network's.
                    "switched": tally["switched"] / max(1.0, tally["decisions"]),
                    # How far the rollouts' value of a move is from the network's, on average.
                    "apart": tally["apart"] / max(1.0, tally["moves"]),
                    "kept": found.filled,
                }
            write(rec)
            games = ", ".join(f"{k} durak {100 * v['durak']:.0f}% of {v['games']}" for k, v in shares.items())
            loss = " ".join(f"{k} {v:.4f}" for k, v in rec["loss"].items()) or "-"
            print(
                f"{rec['minutes']:6.1f} min  step {step}  samples {seen:,}  "
                f"{rec['decisions_per_s']:,.0f} decisions/s  loss {loss}  [{games}]",
                flush=True,
            )
            print(f"         {describe_time(rec['time'])}", flush=True)
            if searching:
                f = rec["search"]
                print(
                    f"         search: {f['decisions_per_s']:,.0f} decisions/s, "
                    f"{f['positions'] / max(1, f['decisions']):,.0f} positions each, "
                    f"another move than the network's in {100 * f['switched']:.1f}%, "
                    f"values {f['apart']:.3f} apart from the network's, {f['kept']:,} rows kept",
                    flush=True,
                )
                tally = defaultdict(float)
            losses, results = defaultdict(list), defaultdict(list)
            window_t, window_decisions = now, 0
            caller = {"wait": 0.0, "choose": 0.0, "train": 0.0}
            next_report = now + args.report_every
        if now >= next_save:
            checkpoint(out / "last.pt")
            next_save = now + 60 * args.checkpoint_every
        if now >= next_eval and not stop:
            checkpoint(out / f"step{step}.pt")
            run_evals(f"step {step}")
            next_eval = time.time() + 60 * args.eval_every

    checkpoint(out / "last.pt")
    if stop:
        print(f"stopped by {stop[0]} at step {step}; saved {out / 'last.pt'}", flush=True)
    else:
        run_evals("final")
    reason = f"signal {stop[0]}" if stop else "time"
    write({"event": "end", "step": step, "samples": seen, "minutes": total_minutes(), "reason": reason})


if __name__ == "__main__":
    main()
