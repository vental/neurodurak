"""Search before the last cards of the deck: rollouts of the network's best moves.

For a decision the network's best few moves are each tried in the same random deals of the
cards its seat cannot see, and played on by the network for both seats (each seat from what
it sees) to the seat's first move after the bout; there the network values the position
for it (once the deck is gone, the exact solver does). The move with the best average over
the deals is played.

The deals are uniform over what the seat cannot rule out: nothing is read into how the
opponent has played. Measured in self-play (RESULTS.md): that makes the opponent's hand
weaker than it really is, and the rollouts too hopeful by 0.03 on average, 0.10 with 3-6
cards in the deck. With `guess` the cards are dealt by the network's guess of the
opponent's hand, which does read the play (`guess.py` teaches a saved network to guess).
"""

import warnings
from dataclasses import asdict, dataclass

import numpy as np
import torch

import durak_rs

from .model import QNet, segment_argmax

DECK = durak_rs.STATE_DIM - 10  # in a state: the deck's size / 24


@dataclass(frozen=True)
class Search:
    # Deals of the hidden cards tried for a decision. 0 is for diagnostics, it peeks: one
    # deal, the cards as they really lie.
    deals: int = 16
    top: int = 4  # moves tried: the network's best `top`
    bouts: int = 1  # a rollout ends when this many bouts are over, counting the current one
    # Leave the network's move unless another is better by `z` standard errors of the
    # difference, deal by deal. 0: the best average. Measured against bot5 (RESULTS.md):
    # 1 and 2 are about as good, 0 and 3 are worse.
    z: float = 1.0
    min_deck: int = 1  # search while the deck has at least this many cards
    # Deal the hidden cards by the network's guess of the opponent's hand (it needs the
    # guess head, see guess.py) instead of evenly.
    guess: bool = False
    seed: int = 1

    @classmethod
    def parse(cls, text: str) -> "Search":
        """`deals=32,top=3` and so on; an empty string is the defaults."""
        fields = cls.__dataclass_fields__
        given = {}
        for part in filter(None, text.split(",")):
            key, _, value = part.partition("=")
            if key not in fields or not value:
                raise ValueError(f"search setting {part!r}: one of {', '.join(fields)} with a value")
            kind = fields[key].type
            given[key] = value not in ("0", "false", "no") if kind is bool else kind(value)
        return cls(**given)

    def describe(self) -> str:
        return ", ".join(f"{k} {v:g}" for k, v in asdict(self).items() if k != "seed")


# Positions given to the network at once. The LSTM over the history takes about 0.3 MB of a
# GPU's memory for a position: 32768 at once did not fit in 24 GB.
ROWS = 8192


def to_torch(obs: dict, device) -> tuple:
    return tuple(torch.from_numpy(obs[k]).to(device) for k in ("state", "hist", "actions", "offsets"))


@torch.no_grad()
def best_moves(model: QNet, batch: dict, device, rows: int = ROWS) -> tuple[np.ndarray, np.ndarray]:
    """For every row of a batch of positions (state, hist, actions, offsets): the index of
    the network's best move among the row's moves, and its value."""
    offsets = batch["offsets"]
    best, value = [], []
    for a in range(0, len(offsets) - 1, rows):
        b = min(a + rows, len(offsets) - 1)
        part = {
            "state": batch["state"][a:b],
            "hist": batch["hist"][a:b],
            "actions": batch["actions"][offsets[a] : offsets[b]],
            "offsets": offsets[a : b + 1] - offsets[a],
        }
        v = model.moves(*to_torch(part, device)).cpu().float()
        off = torch.from_numpy(part["offsets"])
        pick = segment_argmax(v, off)
        best.append(pick.numpy())
        value.append(v[off[:-1] + pick].numpy())
    return np.concatenate(best), np.concatenate(value)


@torch.no_grad()
def move_values(model: QNet, obs: dict, device) -> np.ndarray:
    """The network's values [A] of all the moves of an observation."""
    return model.moves(*to_torch(obs, device)).cpu().float().numpy()


def ranked(values: np.ndarray, obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every decision's moves by the network's values, best first: the values [B, most
    moves] (-inf past a decision's last move) and the moves' indices in that order."""
    counts = np.diff(obs["offsets"])
    grid = np.full((len(counts), counts.max()), -np.inf, np.float32)
    row = np.repeat(np.arange(len(counts)), counts)
    grid[row, np.arange(len(values)) - np.repeat(obs["offsets"][:-1], counts)] = values
    return grid, np.argsort(-grid, axis=1, kind="stable")


def searchable(obs: dict, search: Search) -> np.ndarray:
    """The decisions of an observation with something to search: a choice of moves and
    enough cards in the deck."""
    deck = np.rint(obs["state"][:, DECK] * 24)
    return np.flatnonzero((np.diff(obs["offsets"]) > 1) & (deck >= search.min_deck))


@dataclass
class Tried:
    """What the rollouts say about the decisions `wanted` of an observation."""

    wanted: np.ndarray  # [W] indices of the decisions in the observation
    order: np.ndarray  # [W, top] their moves, the network's best first
    rank: np.ndarray  # [W, top] which of those moves were tried (a decision may have fewer)
    net: np.ndarray  # [W, top] the network's own values of the moves
    value: np.ndarray  # [W, top, deals] a move's value in a deal; NaN: not tried, not dealt

    def mean(self) -> np.ndarray:
        """[W, top] a move's value over the deals; NaN for a move that was not tried."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # moves that were not tried: all NaN
            return np.nanmean(self.value, 2)

    def pick(self, z: float) -> np.ndarray:
        """[W] the place (in `order`) of the move to play: the best by the deals' average
        among the network's best and the moves better than it by `z` standard errors of
        the difference, deal by deal."""
        deals = (~np.isnan(self.value[:, 0])).sum(1)  # fewer than asked where nothing is left to guess
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            gain = self.value - self.value[:, :1]
            better = np.nanmean(gain, 2)
            spread = np.nanstd(gain, 2, ddof=1) / np.sqrt(np.maximum(deals, 1))[:, None]
        error = np.where(deals[:, None] > 1, spread, 0.0)
        allowed = self.rank & (better > z * error)
        allowed[:, 0] = True
        return np.where(allowed, self.mean(), -np.inf).argmax(1)  # ties: the network's order


@torch.no_grad()
def try_moves(
    model: QNet, env, obs: dict, values: np.ndarray, wanted: np.ndarray, device, search: Search, tally: dict | None = None
) -> Tried:
    """Rollouts of the network's best `search.top` moves of the decisions `wanted` of an
    observation of `env`; `values` are the network's values of the observation's moves
    (`move_values`). `tally["rows"]` counts the positions the network valued on the way."""
    counts = np.diff(obs["offsets"])
    grid, order = ranked(values, obs)
    top = min(search.top, grid.shape[1])
    tried = np.minimum(counts[wanted], top)
    rank = np.arange(top)[None, :] < tried[:, None]  # [W, top]: which of the best moves are tried
    tries = order[wanted, :top][rank]
    offsets = np.concatenate([[0], np.cumsum(tried)])
    guess = None
    if search.guess:
        state, hist = (torch.from_numpy(obs[k][wanted]).to(device) for k in ("state", "hist"))
        guess = model.guess(state, hist).cpu().float().numpy()
    rollouts = env.rollouts(obs["ids"][wanted], tries, offsets, search.deals, search.bouts, search.seed, guess)
    while len((batch := rollouts.observe())["leaf"]):
        rollouts.step(*best_moves(model, batch, device))
        if tally is not None:
            tally["rows"] = tally.get("rows", 0) + len(batch["leaf"])
    out = rollouts.values()

    # value[w, k, d]: the k-th best move of decision w in deal d.
    place = np.zeros((len(wanted), counts.max()), np.int64)
    place[np.nonzero(rank)[0], tries] = np.nonzero(rank)[1]
    value = np.full((len(wanted), top, max(search.deals, 1)), np.nan, np.float32)
    value[out["root"], place[out["root"], out["action"]], out["deal"]] = out["value"]
    net = np.take_along_axis(grid[wanted], order[wanted, :top], 1)
    return Tried(wanted, order[wanted, :top], rank, net, value)


@torch.no_grad()
def search_moves(model: QNet, env, obs: dict, device, search: Search, tally: dict | None = None) -> np.ndarray:
    """The move index for every decision of an observation of `env`: the network's best
    where there is nothing to search (one legal move, the deck below `search.min_deck`),
    elsewhere the best of its `search.top` moves by rollouts. `tally` counts decisions,
    searched (decisions), switched (the search played another move than the network's
    best), rows (positions the network valued on the way)."""
    values = move_values(model, obs, device)
    choice = ranked(values, obs)[1][:, 0].astype(np.int64)
    wanted = searchable(obs, search)
    if tally is not None:
        for key in ("decisions", "searched", "switched", "rows"):
            tally.setdefault(key, 0)
        tally["decisions"] += len(choice)
        tally["searched"] += len(wanted)
    if len(wanted) == 0:
        return choice
    tried = try_moves(model, env, obs, values, wanted, device, search, tally)
    pick = tried.pick(search.z)
    choice[wanted] = tried.order[np.arange(len(wanted)), pick]
    if tally is not None:
        tally["switched"] += int((pick > 0).sum())
    return choice


def search_rows(obs: dict, tried: Tried) -> dict:
    """Training samples out of a search: one row for every move tried, with the rollouts'
    average as its `reward` (a value between -1 and 1 instead of a game's result). The
    opponent's hand is not known here: `opp_hand` is 0, and such rows must be kept out of
    the guess loss."""
    w, k = np.nonzero(tried.rank & np.isfinite(tried.mean()))
    decision = tried.wanted[w]
    return {
        "state": obs["state"][decision],
        "hist": obs["hist"][decision],
        "action": obs["actions"][obs["offsets"][decision] + tried.order[w, k]],
        "reward": np.clip(tried.mean()[w, k], -1.0, 1.0).astype(np.float32),
        "opp_hand": np.zeros(len(w), np.int64),
    }
