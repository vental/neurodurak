"""The Q network: for a position, the recent moves and one candidate move, the expected
result of the game for the player to move (+1 win, 0 draw, -1 durak) if they play it.

Inputs come from `durak_rs` (see nn/core/src/encode.rs):
- state [B, STATE_DIM] f32: 8 card sets of 36 (card = suit * 9 + rank), the trump suit
  (4 values), then scalars;
- hist [B, HIST_LEN, 4] int: tokens [who, kind, card, new_bout], newest last, zero padding;
- action [A, 2] int: [kind, card] of a candidate move. Cards in tokens and moves are
  card index + 1, 0 for none.

A decision has several candidate moves. The position part of the first layer is computed
once per decision and added to the move part of every candidate (the same as feeding
the concatenation, without repeating the position for each move).

Options (all off reproduces the first network):
- `canonical`: suits are renamed so that trumps are always suit 0 and the other three
  keep their order. Positions that differ only by the trump suit become the same input.
- training may also shuffle the three plain suits (`relabel(..., shuffle=True)`): they
  are interchangeable in the game, so this gives six versions of every sample.
- `outcomes` 3: the head gives probabilities of durak / draw / win (cross-entropy);
  the value of a move is P(win) - P(durak). With 1 the head is the value itself (MSE).
- `guess`: a second head guesses the opponent's hidden cards from the position and
  history (36 logits), trained on the true hand; it shapes what the network learns.
"""

import torch
from torch import nn

import durak_rs

KINDS = 5  # 0 padding, 1 attack, 2 beat, 3 take, 4 pass
CARDS = 37  # 0 none, 1..36 card index + 1
WHO = 3  # 0 padding, 1 me, 2 the opponent
SETS = 8  # card sets at the start of the state
TRUMP = SETS * 36  # the 4 values of the trump suit
UNSEEN = 2  # the set of cards the player has not seen


class Relabel:
    """New names for the suits, per row: `cards` [B, 37] maps a card code (index + 1, 0 for
    none) to its new code."""

    def __init__(self, state: torch.Tensor, shuffle: bool = False, generator=None):
        b, dev = len(state), state.device
        trump = state[:, TRUMP : TRUMP + 4].argmax(1)
        # Plain suits keep their order: new name 1 + how many plain suits come before.
        suits = torch.arange(4, device=dev).expand(b, 4)
        plain = suits != trump[:, None]
        order = plain.long().cumsum(1)  # 1..3 for plain suits
        if shuffle:
            perm = torch.argsort(torch.rand(b, 3, device=dev, generator=generator), 1) + 1  # [B, 3] values 1..3
            order = torch.where(plain, perm.gather(1, (order - 1).clamp(min=0)), order)
        new_suit = torch.where(plain, order, torch.zeros_like(order))  # [B, 4]
        ranks = torch.arange(9, device=dev)
        new_index = (new_suit[:, :, None] * 9 + ranks).reshape(b, 36)  # old index -> new index
        self.index = new_index
        self.cards = torch.cat([torch.zeros(b, 1, dtype=torch.long, device=dev), new_index + 1], 1)

    def card_sets(self, sets: torch.Tensor) -> torch.Tensor:
        """[B, K, 36] card sets in the new names."""
        idx = self.index[:, None, :].expand_as(sets)
        return torch.zeros_like(sets).scatter_(2, idx, sets)

    def state(self, state: torch.Tensor) -> torch.Tensor:
        b = len(state)
        sets = self.card_sets(state[:, :TRUMP].reshape(b, SETS, 36)).reshape(b, TRUMP)
        trump = torch.zeros_like(state[:, TRUMP : TRUMP + 4])
        trump[:, 0] = 1
        return torch.cat([sets, trump, state[:, TRUMP + 4 :]], 1)

    def hist(self, hist: torch.Tensor) -> torch.Tensor:
        card = self.cards.gather(1, hist[..., 2])
        return torch.cat([hist[..., :2], card[..., None], hist[..., 3:]], -1)

    def actions(self, actions: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Moves [A, 2]; `rows` [A] says which decision each belongs to."""
        card = self.cards[rows].gather(1, actions[:, 1:2])
        return torch.cat([actions[:, :1], card], 1)


def hand_bits(masks: torch.Tensor) -> torch.Tensor:
    """[N] bit masks (bit c = card c) -> [N, 36] floats."""
    return ((masks[:, None] >> torch.arange(36, device=masks.device)) & 1).float()


class QNet(nn.Module):
    def __init__(
        self,
        hidden: int = 512,
        layers: int = 4,
        lstm: int = 128,
        card_dim: int = 32,
        kind_dim: int = 16,
        canonical: bool = False,
        outcomes: int = 1,
        guess: bool = False,
    ):
        super().__init__()
        assert outcomes in (1, 3)
        self.config = dict(
            hidden=hidden,
            layers=layers,
            lstm=lstm,
            card_dim=card_dim,
            kind_dim=kind_dim,
            canonical=canonical,
            outcomes=outcomes,
            guess=guess,
        )
        self.canonical, self.outcomes = canonical, outcomes
        self.card = nn.Embedding(CARDS, card_dim)
        self.kind = nn.Embedding(KINDS, kind_dim)
        self.who = nn.Embedding(WHO, kind_dim)
        self.bout = nn.Embedding(2, kind_dim)
        self.lstm = nn.LSTM(card_dim + 3 * kind_dim, lstm, batch_first=True)
        self.context = nn.Linear(durak_rs.STATE_DIM + lstm, hidden)
        self.move = nn.Linear(card_dim + kind_dim, hidden, bias=False)
        body = []
        for _ in range(layers - 1):
            body += [nn.ReLU(), nn.Linear(hidden, hidden)]
        self.body = nn.Sequential(*body, nn.ReLU(), nn.Linear(hidden, outcomes))
        self.guesser = nn.Sequential(nn.ReLU(), nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, 36)) if guess else None

    def encode(self, state: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        """The position part of the first layer, [B, hidden]."""
        who, kind, card, bout = hist.unbind(-1)
        tokens = torch.cat([self.who(who), self.kind(kind), self.card(card), self.bout(bout)], -1)
        out, _ = self.lstm(tokens)
        return self.context(torch.cat([state, out[:, -1]], -1))

    def head(self, context: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Raw outputs [A, outcomes] of moves `action` [A, 2], each with its row of `context`."""
        kind, card = action.unbind(-1)
        return self.body(context + self.move(torch.cat([self.kind(kind), self.card(card)], -1)))

    def value(self, out: torch.Tensor) -> torch.Tensor:
        """Expected result [A] from raw outputs."""
        if self.outcomes == 1:
            return out.squeeze(-1)
        p = out.softmax(-1)
        return p[:, 2] - p[:, 0]

    def forward(self, state, hist, action, shuffle: bool = False, generator=None):
        """Training: one move per row. Returns (raw outputs [B, outcomes], guess logits
        [B, 36] or None, the relabelling used or None)."""
        assert self.canonical or not shuffle, "shuffling suits needs canonical suits"
        relabel = None
        if self.canonical:
            relabel = Relabel(state, shuffle, generator)
            rows = torch.arange(len(state), device=state.device)
            state, hist, action = relabel.state(state), relabel.hist(hist), relabel.actions(action, rows)
        context = self.encode(state, hist)
        guess = self.guesser(context) if self.guesser is not None else None
        return self.head(context, action), guess, relabel

    def moves(self, state, hist, actions, offsets) -> torch.Tensor:
        """Values [A] of all legal moves of a batch of decisions (an observation of `durak_rs.VecEnv`)."""
        counts = offsets[1:] - offsets[:-1]
        if self.canonical:
            relabel = Relabel(state)
            rows = torch.repeat_interleave(torch.arange(len(state), device=state.device), counts)
            state, hist, actions = relabel.state(state), relabel.hist(hist), relabel.actions(actions, rows)
        context = self.encode(state, hist).repeat_interleave(counts, 0)
        return self.value(self.head(context, actions))

    def loss(
        self, state, hist, action, reward, opp_hand, shuffle=False, guess_weight=0.0, generator=None,
        searched: int = 0, search_weight: float = 1.0,
    ):  # fmt: skip
        """Training loss and its parts. `reward` [B] in {-1, 0, 1}; `opp_hand` [B] bit masks.

        The last `searched` rows are moves valued by a search (`search.search_rows`): their
        `reward` is that value, anywhere in [-1, 1], and their `opp_hand` is not known.
        Such a row weighs `search_weight` times a played one; the played rows' part of the
        loss is the same with and without them."""
        out, guess, relabel = self(state, hist, action, shuffle, generator)
        played = len(reward) - searched
        if self.outcomes == 1:
            errors = (out.squeeze(-1) - reward) ** 2
        else:
            assert searched == 0, "a search's values need a network with one outcome"
            errors = nn.functional.cross_entropy(out, (reward.round().long() + 1), reduction="none")
        value_loss = errors[:played].mean()
        parts = {"value": value_loss.item()}
        total = value_loss
        if searched:
            parts["search"] = errors[played:].mean().item()
            total = total + search_weight * errors[played:].sum() / played
        if guess is not None and guess_weight > 0:
            guess_loss = self.guess_loss(guess, relabel, state, opp_hand, played)
            parts["guess"] = guess_loss.item()
            total = total + guess_weight * guess_loss
        return total, parts

    @staticmethod
    def guess_loss(guess, relabel, state, opp_hand, rows: int | None = None) -> torch.Tensor:
        """How far the guess logits [B, 36] of `forward` are from the opponent's hand
        `opp_hand` [B] (bit masks): cross-entropy per card the player has not seen, over
        the first `rows` rows (all of them by default)."""
        target = hand_bits(opp_hand)
        unseen = state[:, UNSEEN * 36 : (UNSEEN + 1) * 36]
        if relabel is not None:
            target = relabel.card_sets(target[:, None])[:, 0]
            unseen = relabel.card_sets(unseen[:, None])[:, 0]
        # Only the cards the player has not seen are a question; known ones are in the input.
        bce = nn.functional.binary_cross_entropy_with_logits(guess, target, reduction="none")
        return (bce * unseen)[:rows].sum() / unseen[:rows].sum().clamp(min=1)

    def guess(self, state, hist) -> torch.Tensor:
        """Logits [B, 36] of the chance that the opponent holds each card (card = suit * 9 +
        rank as in the state), for a batch of decisions; they mean something for the cards
        the player has not seen. Needs the guess head."""
        assert self.guesser is not None, "this network has no guess head (see guess.py)"
        if not self.canonical:
            return self.guesser(self.encode(state, hist))
        relabel = Relabel(state)
        logits = self.guesser(self.encode(relabel.state(state), relabel.hist(hist)))
        return logits.gather(1, relabel.index)  # back to the cards' own names


def segment_argmax(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """For each decision i, the index (within its moves) of the best of
    values[offsets[i]:offsets[i + 1]]."""
    counts = offsets[1:] - offsets[:-1]
    rows = torch.repeat_interleave(torch.arange(len(counts)), counts)
    cols = torch.arange(len(values)) - offsets[:-1].repeat_interleave(counts)
    grid = torch.full((len(counts), int(counts.max())), float("-inf"))
    grid[rows, cols] = values.float()
    return grid.argmax(1)


def save(model: QNet, path, **extra):
    torch.save({"config": model.config, "weights": model.state_dict(), **extra}, path)


def with_guess(model: QNet) -> QNet:
    """The same network with a guess head (untrained if it had none)."""
    if model.guesser is not None:
        return model
    new = QNet(**{**model.config, "guess": True})
    new.load_state_dict(model.state_dict(), strict=False)
    return new


def load(path) -> tuple[QNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = QNet(**ckpt["config"])
    model.load_state_dict(ckpt["weights"])
    return model, ckpt
