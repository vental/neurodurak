"""Playing with the network: choosing moves for a batch of decisions, and measuring
against the bots."""

import math
import time

import numpy as np
import torch

import durak_rs

from .model import QNet, segment_argmax
from .search import Search, move_values, search_moves


@torch.no_grad()
def choose(model: QNet, obs: dict, device, epsilon: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """The move index for every decision of an observation: the best by the network or,
    with probability `epsilon`, a random legal move."""
    return choose_by(move_values(model, obs, device), obs, epsilon, rng)


def choose_by(values: np.ndarray, obs: dict, epsilon: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """`choose` with the network's values of the moves already known (`search.move_values`)."""
    choice = segment_argmax(torch.from_numpy(values), torch.from_numpy(obs["offsets"])).numpy()
    if epsilon > 0:
        counts = np.diff(obs["offsets"])
        explore = rng.random(len(counts)) < epsilon
        choice[explore] = (rng.random(explore.sum()) * counts[explore]).astype(np.int64)
    return choice.astype(np.int64)


ABANDONED = -9  # in results: a game that cycled and was dropped


def play_rounds(
    model: QNet,
    opponent: str,
    rounds: int,
    device,
    games: int = 256,
    seed: int = 7_000_001,
    net_endgame: bool = False,
    mirror: bool = False,
    late_search: bool = False,
    late_budget: int = durak_rs.LATE_SEARCH_BUDGET,
    search: Search | None = None,
    tally: dict | None = None,
) -> np.ndarray:
    """The network plays without exploring against `opponent`: the first `rounds` games of
    each of `games` slots (all started at once, so short games are not favoured).
    Returns results [games, rounds]: +1 win, 0 draw, -1 durak, or ABANDONED.

    The deals depend only on `seed`, so two networks measured with the same seed, games
    and rounds meet the same deals from the same seats. `mirror`: every deal is played
    twice, the second time with the seats swapped (columns 2k and 2k + 1; `rounds` is even).
    `net_endgame`: the network plays the endgame too; otherwise its seat plays bot4's
    exact endgame. `late_search`: with one or two cards in the deck its seat plays bot5's
    move, every possible deal solved (the hybrid: network, then search, then solver);
    `late_budget` is how many positions that search may visit in one deal. `search`: while
    the deck is not empty the network's moves are chosen by rollouts (`search.search_moves`,
    which fills `tally`); with `late_search` that leaves it the deck above two cards and
    the few decisions the late search gives up on."""
    if mirror and rounds % 2:
        raise ValueError(f"mirrored deals come in pairs: {rounds} rounds is odd")
    model.eval()
    # Solving the endgame once gives the same results as playing it out (both sides play it exactly).
    env = durak_rs.VecEnv(
        games=games, seed=seed, opponents=[opponent], solve_at_empty=True, net_endgame=net_endgame, mirror=mirror,
        late_search=late_search, late_budget=late_budget,
    )
    results = np.full((games, rounds), ABANDONED, np.int8)
    done = np.zeros((games, rounds), bool)
    while not done.all():
        obs = env.observe(min=max(1, games // 4))
        moves = search_moves(model, env, obs, device, search, tally) if search else choose(model, obs, device)
        env.step(obs["ids"], moves)
        out = env.take_outcomes()
        keep = out["round"] < rounds
        game, rnd = out["game"][keep], out["round"][keep]
        results[game, rnd] = np.where(out["abandoned"][keep], ABANDONED, out["result"][keep])
        done[game, rnd] = True
        env.take_samples()
    model.train()
    return results


def durak_units(results: np.ndarray, mirror: bool) -> np.ndarray:
    """How often the network was the durak in every unit of `results`, flattened: a game
    (0 or 1) or, with `mirror`, the two games of one deal (0, 0.5 or 1). NaN for a unit
    with an abandoned game."""
    durak = np.where(results == ABANDONED, np.nan, results == -1)
    if mirror:
        durak = durak.reshape(len(durak), -1, 2).mean(2)
    return durak.reshape(-1)


def summarize(
    results: np.ndarray,
    opponent: str,
    net_endgame: bool = False,
    mirror: bool = False,
    seconds: float = 0.0,
    late_search: bool = False,
    search: Search | None = None,
) -> dict:
    """Counts and the durak share of `play_rounds` results with a 95% interval. With
    `mirror` the interval comes from the spread between pairs, where the luck of the deal
    partly cancels; `durak_ci_independent` is what as many unrelated games would give
    (measured: 0-5% wider)."""
    units = durak_units(results, mirror)
    whole = ~np.isnan(units)  # units played out in full
    played = results[np.repeat(whole, 2).reshape(results.shape) if mirror else whole.reshape(results.shape)]
    n = len(played)
    durak = float(np.mean(played == -1))
    won = float(np.mean(played == 1))
    independent = 1.96 * math.sqrt(durak * (1 - durak) / n)
    r = {
        "opponent": opponent,
        "endgame": "net" if net_endgame else "solver",
        "late_search": late_search,
        "search": search.describe() if search else None,
        "games": n,
        "abandoned": results.size - n,
        "durak": durak,
        "won": won,
        "draw": 1 - durak - won,
        "durak_ci": independent,
        "mirror": mirror,
        "seconds": seconds,
    }
    if mirror:
        pairs = units[whole]
        r["pairs"] = len(pairs)
        r["durak_ci"] = 1.96 * float(pairs.std(ddof=1)) / math.sqrt(len(pairs))
        r["durak_ci_independent"] = independent
    return r


def difference(a: np.ndarray, b: np.ndarray, mirror: bool) -> tuple[float, float, int]:
    """How much more often network A was the durak than network B on the same deals
    (`play_rounds` with the same opponent, seed, games, rounds and mirror): the mean
    difference over the units both played out, its 95% interval and the number of units."""
    d = durak_units(a, mirror) - durak_units(b, mirror)
    d = d[~np.isnan(d)]
    return float(d.mean()), 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d)), len(d)


def evaluate(
    model: QNet,
    opponent: str,
    rounds: int,
    device,
    games: int = 256,
    seed: int = 7_000_001,
    net_endgame: bool = False,
    mirror: bool = False,
    late_search: bool = False,
    search: Search | None = None,
) -> dict:
    """`play_rounds` and `summarize` in one call."""
    t = time.time()
    results = play_rounds(model, opponent, rounds, device, games, seed, net_endgame, mirror, late_search, search=search)
    return summarize(results, opponent, net_endgame, mirror, time.time() - t, late_search, search)


def describe(r: dict) -> str:
    count = f"{r['pairs']} mirrored pairs" if r.get("mirror") else f"{r['games']} games"
    how = f"endgame: {r.get('endgame', 'solver')}" + (", last deck cards: search" if r.get("late_search") else "")
    how += ", rollouts" if r.get("search") else ""
    return (
        f"vs {r['opponent']} ({how}): durak {100 * r['durak']:.1f}% ± {100 * r['durak_ci']:.1f}, "
        f"won {100 * r['won']:.1f}%, draws {100 * r['draw']:.1f}% ({count}, {r['seconds']:.0f} s)"
    )
