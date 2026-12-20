"""The Python side of the batched environment: arrays, legal moves, samples.

    cd nn/py && ../.venv/bin/maturin develop --release && ../.venv/bin/pytest -q tests
"""

import numpy as np
import pytest

import durak_rs

S, H, T, A = durak_rs.STATE_DIM, durak_rs.HIST_LEN, durak_rs.TOKEN_DIM, durak_rs.ACTION_DIM
# Layout of the state (see nn/core/src/encode.rs): 8 card sets of 36, 4 trump suit bits, scalars.
HAND = slice(0, 36)
SCALARS = 8 * 36 + 4
DECK, THEIR_CARDS = SCALARS, SCALARS + 2  # deck size / 24, the opponent's hand size / 12
PHASE_ATTACK, PHASE_DEFEND, PHASE_THROW = SCALARS + 4, SCALARS + 5, SCALARS + 6
ATTACK, BEAT, TAKE, PASS = 1, 2, 3, 4


def random_choices(obs, rng):
    counts = np.diff(obs["offsets"])
    return (rng.random(len(counts)) * counts).astype(np.int64)


def test_observation_arrays():
    env = durak_rs.VecEnv(games=64, seed=1, opponents=["net", "bot1"])
    obs = env.observe(min=64)
    b = len(obs["ids"])
    assert b == 64
    assert obs["state"].shape == (b, S) and obs["state"].dtype == np.float32
    assert obs["hist"].shape == (b, H, T) and obs["hist"].dtype == np.int64
    assert obs["actions"].shape == (obs["offsets"][-1], A)
    assert obs["offsets"][0] == 0 and np.all(np.diff(obs["offsets"]) >= 2)


def test_legal_moves_fit_the_position():
    env = durak_rs.VecEnv(games=128, seed=2, opponents=["net", "bot1", "bot3"])
    rng = np.random.default_rng(0)
    for _ in range(50):
        obs = env.observe(min=64)
        st, acts, off = obs["state"], obs["actions"], obs["offsets"]
        for i in range(len(obs["ids"])):
            moves = acts[off[i] : off[i + 1]]
            kinds = set(moves[:, 0])
            if st[i, PHASE_DEFEND]:
                assert kinds <= {BEAT, TAKE} and TAKE in kinds
            elif st[i, PHASE_THROW]:
                assert kinds <= {ATTACK, PASS} and PASS in kinds
            else:
                assert st[i, PHASE_ATTACK] and kinds == {ATTACK}
            for kind, card in moves:
                if kind in (ATTACK, BEAT):
                    assert st[i, HAND][card - 1] == 1, "a move with a card not in hand"
                else:
                    assert card == 0
        env.step(obs["ids"], random_choices(obs, rng))


def test_samples_are_the_decisions_made():
    env = durak_rs.VecEnv(games=64, seed=3, opponents=["net", "bot1"])
    rng = np.random.default_rng(1)
    made = set()
    for _ in range(300):
        obs = env.observe(min=32)
        choices = random_choices(obs, rng)
        rows = obs["offsets"][:-1] + choices
        for i, r in enumerate(rows):
            made.add((obs["state"][i].tobytes(), obs["hist"][i].tobytes(), obs["actions"][r].tobytes()))
        env.step(obs["ids"], choices)
    env.observe(min=64)  # let every game play on to its next decision
    s = env.take_samples()
    n = len(s["reward"])
    assert n > 1000
    assert s["state"].shape == (n, S) and s["hist"].shape == (n, H, T) and s["action"].shape == (n, A)
    assert set(np.unique(s["reward"])) <= {-1.0, 0.0, 1.0}
    # The opponent's hidden hand: apart from mine, holding every card I know they have.
    cards = 1 << np.arange(36, dtype=np.int64)
    mine = (s["state"][:, :36] > 0) @ cards
    known = (s["state"][:, 36:72] > 0) @ cards
    # Empty only when they hold nothing: about once in a million decisions the attacker
    # has thrown in their last card and the defender still has to answer.
    assert ((s["opp_hand"] != 0) == (s["state"][:, THEIR_CARDS] > 0)).all()
    assert (s["opp_hand"] & mine == 0).all()
    assert (s["opp_hand"] & known == known).all()
    for i in range(n):
        key = (s["state"][i].tobytes(), s["hist"][i].tobytes(), s["action"][i].tobytes())
        assert key in made, f"sample {i} is not a decision that was made"
    assert len(env.take_samples()["reward"]) == 0, "samples are handed out once"


def test_random_play_loses_to_bot1():
    env = durak_rs.VecEnv(games=256, seed=4, opponents=["bot1"])
    rng = np.random.default_rng(2)
    results = []
    while len(results) < 1000:
        obs = env.observe(min=128)
        env.step(obs["ids"], random_choices(obs, rng))
        results.extend(env.take_outcomes()["result"])
    results = np.array(results)
    durak = np.mean(results == -1)
    # About 72% ± 1.4 on these 1000 games (the seat still plays the endgame exactly), so
    # a limit of 70% failed one run in twelve.
    assert durak > 0.6, f"random play was durak in only {durak:.0%} of games"


def test_solving_at_empty_deck_and_stats():
    env = durak_rs.VecEnv(games=32, seed=6, opponents=["net"], solve_at_empty=True)
    rng = np.random.default_rng(3)
    for _ in range(100):
        obs = env.observe(min=16)
        env.step(obs["ids"], random_choices(obs, rng))
    s = env.take_stats()
    assert s["solves"] > 0 and s["decisions"] >= 1600 and s["busy_ns"] > s["solve_ns"] > 0
    assert env.take_stats()["solves"] == 0, "stats are handed out once"


def deals_played(mirror, choice_seed, rounds=4, games=32):
    """(slot, round) -> (deal, the network's seat, opponent) of the first rounds of every slot."""
    env = durak_rs.VecEnv(games=games, seed=8, opponents=["bot1", "bot4"], mirror=mirror)
    rng = np.random.default_rng(choice_seed)
    seen = {}
    while len(seen) < games * rounds:
        obs = env.observe(min=games // 2)
        env.step(obs["ids"], random_choices(obs, rng))
        o = env.take_outcomes()
        for g, r, deal, seat, opp in zip(o["game"], o["round"], o["deal"], o["seat"], o["opponent"]):
            if r < rounds:
                seen[(int(g), int(r))] = (int(deal), int(seat), int(opp))
    return seen


def test_deals_are_the_same_whatever_is_played():
    # bot4 draws random numbers as it plays; the deals must not move with them.
    assert deals_played(False, 1) == deals_played(False, 2)


def test_mirrored_deals_swap_the_seats():
    seen = deals_played(True, 1)
    for (g, r), (deal, seat, opp) in seen.items():
        if r % 2 == 0:
            assert seen[(g, r + 1)] == (deal, 1 - seat, opp)
    assert len({deal for deal, _, _ in seen.values()}) == 32 * 2


def test_late_search_plays_the_last_cards_of_the_deck():
    def late_decisions(late_search):
        env = durak_rs.VecEnv(games=32, seed=9, opponents=["bot1"], late_search=late_search)
        rng = np.random.default_rng(4)
        late = 0
        for _ in range(200):
            obs = env.observe(min=16)
            deck = np.rint(obs["state"][:, DECK] * 24)
            late += int(((deck >= 1) & (deck <= 2)).sum())
            env.step(obs["ids"], random_choices(obs, rng))
        return late, env.take_stats()

    late, stats = late_decisions(False)
    assert late > 100 and stats["late_searches"] == 0
    # With the search the network is asked only where it found nothing.
    late, stats = late_decisions(True)
    assert stats["late_moves"] > 100 and late * 4 < stats["late_moves"]


def play_rollouts(r, rng, value=0.25):
    """Random moves and one value everywhere; the number of batches."""
    batches = 0
    while len((b := r.observe())["leaf"]):
        rows = len(b["leaf"])
        assert b["state"].shape == (rows, S) and b["hist"].shape == (rows, H, T)
        assert b["leaf"].dtype == bool and len(b["offsets"]) == rows + 1
        r.step(random_choices(b, rng), np.full(rows, value, np.float32))
        batches += 1
    return batches


def test_rollouts_try_moves_in_random_deals():
    env = durak_rs.VecEnv(games=32, seed=4, opponents=["bot1"], solve_at_empty=True)
    rng = np.random.default_rng(0)
    for _ in range(6):
        obs = env.observe(min=32)
        env.step(obs["ids"], random_choices(obs, rng))
    obs = env.observe(min=32)
    counts = np.diff(obs["offsets"])
    deck = np.rint(obs["state"][:, DECK] * 24)
    assert (deck > 2).all(), "six moves in, the deck is still there"
    # Every legal move of every decision, in 5 deals.
    tries = np.concatenate([np.arange(c) for c in counts])
    r = env.rollouts(obs["ids"], tries, obs["offsets"], deals=5, bouts=1, seed=9)
    assert len(r) == 5 * counts.sum()
    assert play_rollouts(r, rng) > 0
    v = r.values()
    assert len(v["value"]) == len(r) and (np.abs(v["value"]) <= 1).all()
    assert (v["action"] < counts[v["root"]]).all() and set(v["deal"]) == set(range(5))
    assert len(set(zip(v["root"], v["action"], v["deal"]))) == len(r)
    # A rollout ends at its own seat's move after the bout and returns the value given there.
    assert np.isin(v["value"], [-1, 0, 1, 0.25]).all()
    assert (v["value"] == 0.25).mean() > 0.9
    # The games are where they were, and the same call gives the same deals.
    again = env.rollouts(obs["ids"][:3], tries[: obs["offsets"][3]], obs["offsets"][:4], deals=5, bouts=1, seed=9)
    assert len(again) == 5 * counts[:3].sum()
    env.step(obs["ids"], random_choices(obs, rng))

    with pytest.raises(ValueError):  # the games play on: nothing to try
        env.rollouts(obs["ids"][:1], np.array([0]), np.array([0, 1]), deals=5)
    obs = env.observe(min=32)
    with pytest.raises(ValueError):
        env.rollouts(obs["ids"][:1], np.array([99]), np.array([0, 1]), deals=5)
    with pytest.raises(ValueError):
        env.rollouts(obs["ids"][:2], np.array([0]), np.array([0, 1]), deals=5)
    with pytest.raises(ValueError):
        env.rollouts(obs["ids"][:1], np.array([0]), np.array([0, 1]), deals=5, bouts=0)
    # A guess of the opponent's hand, 36 logits a decision, deals the hidden cards.
    guess = np.zeros((4, 36), np.float32)
    assert len(env.rollouts(obs["ids"][:4], np.zeros(4, np.int64), np.arange(5), deals=5, guess=guess)) == 20
    with pytest.raises(ValueError):
        env.rollouts(obs["ids"][:4], np.zeros(4, np.int64), np.arange(5), deals=5, guess=guess[:3])
    # deals=0 peeks: one deal, the real one.
    assert len(env.rollouts(obs["ids"][:4], np.zeros(4, np.int64), np.arange(5), deals=0)) == 4


def test_bad_steps_are_refused():
    env = durak_rs.VecEnv(games=4, seed=5, opponents=["net"])
    obs = env.observe(min=4)
    with pytest.raises(ValueError):
        env.step(obs["ids"], np.full(4, 99, dtype=np.int64))  # no such move
    with pytest.raises(ValueError):
        env.step(obs["ids"][:2], np.zeros(1, dtype=np.int64))  # lengths differ
    env.step(obs["ids"], np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError):
        env.step(obs["ids"], np.zeros(4, dtype=np.int64))  # already played
    with pytest.raises(ValueError):
        durak_rs.VecEnv(games=4, seed=1, opponents=["bot2"])
