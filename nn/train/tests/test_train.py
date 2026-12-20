import numpy as np
import pytest
import torch

import durak_rs
from durak_train.dmc import Buffer, main, parse_opponents
from durak_train import average
from durak_train import guess as guess_head
from durak_train.model import QNet, Relabel, hand_bits, load, save, segment_argmax, with_guess
from durak_train.evaluate import parse_spec
from durak_train.play import ABANDONED, choose, describe, difference, durak_units, evaluate, play_rounds, summarize
from durak_train.search import Search, best_moves, move_values, search_moves, search_rows, searchable, try_moves


def observation(games=16, seed=1):
    env = durak_rs.VecEnv(games=games, seed=seed, opponents=["net"])
    return env, env.observe(min=games)


@pytest.mark.parametrize("cfg", [{}, {"canonical": True, "outcomes": 3}])
def test_moves_agree_with_one_move_per_row(cfg):
    torch.manual_seed(0)
    model = QNet(hidden=64, layers=2, lstm=32, **cfg).eval()
    _, obs = observation()
    state, hist = torch.from_numpy(obs["state"]), torch.from_numpy(obs["hist"])
    actions, offsets = torch.from_numpy(obs["actions"]), torch.from_numpy(obs["offsets"])
    batched = model.moves(state, hist, actions, offsets)
    counts = offsets[1:] - offsets[:-1]
    one = model.value(model(state.repeat_interleave(counts, 0), hist.repeat_interleave(counts, 0), actions)[0])
    assert torch.allclose(batched, one, atol=1e-5)


def test_segment_argmax():
    values = torch.tensor([0.1, 0.5, 0.2, -1.0, 3.0, 2.0, 2.5, 0.0])
    offsets = torch.tensor([0, 3, 4, 8])
    assert segment_argmax(values, offsets).tolist() == [1, 0, 0]


def test_choose_gives_legal_indices():
    model = QNet(hidden=64, layers=2, lstm=32)
    env, obs = observation()
    counts = np.diff(obs["offsets"])
    for eps in (0.0, 1.0):
        c = choose(model, obs, "cpu", eps, np.random.default_rng(0))
        assert c.dtype == np.int64 and ((0 <= c) & (c < counts)).all()
    env.step(obs["ids"], c)


def test_search_plays_one_of_the_best_moves():
    torch.manual_seed(0)
    model = QNet(hidden=64, layers=2, lstm=32).eval()
    env, obs = observation(games=32)
    counts = np.diff(obs["offsets"])
    net = choose(model, obs, "cpu")
    # The network's best moves and their values, whatever the size of the pieces it is asked in.
    best, value = best_moves(model, obs, "cpu")
    values = model.moves(*(torch.from_numpy(obs[k]) for k in ("state", "hist", "actions", "offsets"))).detach().numpy()
    assert (best == net).all() and np.allclose(value, values[obs["offsets"][:-1] + net], atol=1e-6)
    for rows in (1, 5, 32):
        b, v = best_moves(model, obs, "cpu", rows)
        assert (b == best).all() and np.allclose(v, value, atol=1e-5)
    tally = {}
    found = search_moves(model, env, obs, "cpu", Search(deals=4, top=3, z=0), tally)
    assert found.dtype == np.int64 and ((0 <= found) & (found < counts)).all()
    assert tally["decisions"] == 32 and tally["searched"] == (counts > 1).sum() and tally["rows"] > 0
    assert tally["switched"] == (found != net).sum() > 0
    # The same deals again: the same moves.
    assert (search_moves(model, env, obs, "cpu", Search(deals=4, top=3, z=0)) == found).all()
    # With a threshold no more moves are changed than without it.
    careful = search_moves(model, env, obs, "cpu", Search(deals=4, top=3, z=1))
    assert (careful != net).sum() <= (found != net).sum()
    # Only the best move tried, or no other move ever sure enough: the network's own choice.
    assert (search_moves(model, env, obs, "cpu", Search(deals=4, top=1)) == net).all()
    assert (search_moves(model, env, obs, "cpu", Search(deals=4, top=3, z=1e9)) == net).all()
    # Peeking at the real deal (diagnostics) gives legal moves too.
    assert (search_moves(model, env, obs, "cpu", Search(deals=0, top=3)) < counts).all()
    # Asking for more moves than any decision has is fine.
    assert (search_moves(model, env, obs, "cpu", Search(deals=2, top=40)) < counts).all()
    # Nothing to search with the deck this small.
    tally = {}
    assert (search_moves(model, env, obs, "cpu", Search(min_deck=30), tally) == net).all() and tally["searched"] == 0
    env.step(obs["ids"], found)


def test_guess_is_in_the_cards_own_names():
    torch.manual_seed(0)
    _, obs = observation(games=32, seed=3)  # trumps of several suits
    state, hist = torch.from_numpy(obs["state"]), torch.from_numpy(obs["hist"])
    actions = torch.from_numpy(obs["actions"])[torch.from_numpy(obs["offsets"][:-1])]
    for canonical in (False, True):
        model = QNet(hidden=64, layers=2, lstm=32, canonical=canonical, guess=True).eval()
        own = model.guess(state, hist)
        _, renamed, relabel = model(state, hist, actions)
        assert own.shape == (32, 36)
        if not canonical:
            assert torch.allclose(own, renamed, atol=1e-6)
            continue
        assert len(set(relabel.index[:, 0].tolist())) > 1, "the trump suit differs between the games"
        # Card c is called relabel.index[c] inside the network.
        assert torch.allclose(own, renamed.gather(1, relabel.index), atol=1e-6)
        assert torch.allclose(relabel.card_sets(own[:, None])[:, 0], renamed, atol=1e-6)


def test_a_guess_head_is_added_without_changing_the_play(tmp_path):
    torch.manual_seed(0)
    model = QNet(hidden=64, layers=2, lstm=32, canonical=True, outcomes=3).eval()
    env, obs = observation(games=32)
    before = choose(model, obs, "cpu")
    grown = with_guess(model).eval()
    assert model.guesser is None and grown.guesser is not None and with_guess(grown) is grown
    assert (choose(grown, obs, "cpu") == before).all()
    # The head learns on the frozen network; the saved network plays the same moves.
    save(model, tmp_path / "net.pt", step=7, samples=70)
    guess_head.main([str(tmp_path / "net.pt"), "--minutes", "10", "--steps", "20", "--games", "64", "--buffer", "2000",
                     "--batch", "64", "--report-every", "1", "--device", "cpu"])
    taught, ckpt = load(tmp_path / "net.guess.pt")
    assert ckpt["step"] == 7 and ckpt["guess_steps"] >= 20 and ckpt["guess"]["guess"] > 0
    assert taught.config["guess"] and (choose(taught.eval(), obs, "cpu") == before).all()
    body = [k for k in model.state_dict() if not k.startswith("guesser")]
    assert all(torch.equal(model.state_dict()[k], taught.state_dict()[k]) for k in body)
    assert not torch.equal(grown.state_dict()["guesser.1.weight"], taught.state_dict()["guesser.1.weight"])
    # The guess deals the hidden cards of the rollouts.
    found = search_moves(taught, env, obs, "cpu", Search(deals=4, top=3, guess=True))
    assert ((0 <= found) & (found < np.diff(obs["offsets"]))).all()
    with pytest.raises(AssertionError):
        search_moves(model, env, obs, "cpu", Search(deals=4, top=3, guess=True))


def test_search_settings_and_specs():
    assert Search.parse("") == Search()
    assert Search.parse("guess=1,deals=8") == Search(guess=True, deals=8) and not Search.parse("guess=0").guess
    assert Search.parse("deals=32,top=3,z=1.5") == Search(deals=32, top=3, z=1.5) and Search().z == 1
    with pytest.raises(ValueError):
        Search.parse("depth=3")
    assert parse_spec("runs/a/last.pt", False) == ("runs/a/last.pt", False, None)
    assert parse_spec("runs/a/last.pt", True) == ("runs/a/last.pt", True, None)
    assert parse_spec("runs/a+b/last.pt+late", False) == ("runs/a+b/last.pt", True, None)
    assert parse_spec("last.pt+search", False) == ("last.pt", False, Search())
    assert parse_spec("last.pt+search:deals=8+late", False) == ("last.pt", True, Search(deals=8))
    assert parse_spec("last.pt+late+search:top=2,bouts=2", False) == ("last.pt", True, Search(top=2, bouts=2))


def test_buffer_wraps_around():
    buf = Buffer(5)
    for start in (0, 3, 6):
        n = 3
        buf.add(
            {
                "state": np.full((n, durak_rs.STATE_DIM), start, np.float32),
                "hist": np.zeros((n, durak_rs.HIST_LEN, durak_rs.TOKEN_DIM), np.int64),
                "action": np.zeros((n, 2), np.int64),
                "reward": np.arange(start, start + n, dtype=np.float32),
                "opp_hand": np.ones(n, np.int64),
            }
        )
    assert buf.filled == 5
    assert sorted(buf.reward.tolist()) == [4, 5, 6, 7, 8]


def test_parse_opponents():
    assert parse_opponents("net:2,bot1") == ["net", "net", "bot1"]


def test_evaluate_counts_whole_rounds():
    model = QNet(hidden=32, layers=2, lstm=16)
    r = evaluate(model, "bot1", rounds=2, device="cpu", games=8)
    assert r["games"] + r["abandoned"] == 16
    assert abs(r["durak"] + r["won"] + r["draw"] - 1) < 1e-9
    m = evaluate(model, "bot1", rounds=2, device="cpu", games=8, mirror=True)
    assert m["pairs"] == 8 and m["games"] == 16
    with pytest.raises(ValueError):
        evaluate(model, "bot1", rounds=3, device="cpu", games=8, mirror=True)
    h = evaluate(model, "bot1", rounds=2, device="cpu", games=8, mirror=True, late_search=True)
    assert h["late_search"] and h["pairs"] == 8 and "last deck cards: search" in describe(h)
    assert h["search"] is None and "rollouts" not in describe(h)
    tally = {}
    played = play_rounds(model, "bot1", 2, "cpu", games=8, mirror=True, search=Search(deals=2, top=2), tally=tally)
    assert played.shape == (8, 2) and tally["searched"] > 0
    s = evaluate(model, "bot1", rounds=2, device="cpu", games=8, mirror=True, search=Search(deals=2, top=2))
    assert s["search"] == "deals 2, top 2, bouts 1, z 1, min_deck 1, guess 0" and "rollouts" in describe(s)


def test_mirrored_pairs_give_the_interval():
    # Two slots, two deals each, every deal played from both seats.
    results = np.array([[-1, 1, 1, -1], [-1, 1, 1, 1]], np.int8)
    assert durak_units(results, mirror=True).tolist() == [0.5, 0.5, 0.5, 0.0]
    r = summarize(results, "bot1", mirror=True)
    assert (r["games"], r["pairs"], r["durak"]) == (8, 4, 3 / 8)
    # Most pairs split, so the pairs spread less than eight unrelated games would.
    assert r["durak_ci"] < r["durak_ci_independent"]
    # An abandoned game drops its whole pair.
    results[0, 0] = ABANDONED
    r = summarize(results, "bot1", mirror=True)
    assert (r["games"], r["pairs"], r["abandoned"]) == (6, 3, 2)
    # Without mirroring every game is a unit.
    r = summarize(results, "bot1")
    assert (r["games"], r["abandoned"]) == (7, 1) and "pairs" not in r


def test_difference_is_deal_by_deal():
    a = np.array([[-1, 1, -1, -1]], np.int8)
    b = np.array([[-1, 1, 1, 1]], np.int8)
    assert difference(a, b, mirror=True)[::2] == (0.5, 2)
    assert difference(a, b, mirror=False)[::2] == (0.5, 4)
    assert difference(a, a, mirror=True)[:2] == (0.0, 0.0)


def test_training_runs_and_saves(tmp_path):
    main(
        [
            "--run", "t", "--runs", str(tmp_path), "--minutes", "0.05", "--games", "64",
            "--opponents", "net,bot1", "--batch", "64", "--hidden", "32", "--layers", "2",
            "--eval", "bot1:2", "--report-every", "1",
        ]
    )  # fmt: skip
    model, ckpt = load(tmp_path / "t" / "last.pt")
    assert ckpt["step"] > 0 and ckpt["samples"] > 0
    lines = (tmp_path / "t" / "log.jsonl").read_text().splitlines()
    assert any('"event": "eval"' in line for line in lines)
    # Reports say where the time went.
    import json

    reports = [json.loads(line) for line in lines if '"event": "report"' in line]
    assert reports, "no progress reports"
    for r in reports:
        pool, caller = r["time"]["pool"], r["time"]["caller"]
        assert pool["threads"] > 0
        assert abs(pool["solve"] + pool["endgame_moves"] + pool["bots"] + pool["rest"] - 1) < 1e-6
        assert 0 < sum(caller.values()) <= 1.01


def test_search_rows_are_the_moves_tried_with_the_rollouts_values():
    torch.manual_seed(0)
    model = QNet(hidden=64, layers=2, lstm=32).eval()
    env, obs = observation(games=32)
    counts = np.diff(obs["offsets"])
    search = Search(deals=4, top=3, z=0)
    values = move_values(model, obs, "cpu")
    wanted = searchable(obs, search)
    assert (wanted == np.flatnonzero(counts > 1)).all()
    tried = try_moves(model, env, obs, values, wanted, "cpu", search)
    # The moves tried are the network's best, in its order, with its values.
    assert tried.rank.sum() == np.minimum(counts[wanted], 3).sum()
    assert (np.diff(tried.net, axis=1)[tried.rank[:, 1:]] <= 0).all()
    assert np.allclose(tried.net[:, 0], values[obs["offsets"][wanted] + tried.order[:, 0]])
    # The search's choice is made of them.
    found = search_moves(model, env, obs, "cpu", search)
    assert (found[wanted] == tried.order[np.arange(len(wanted)), tried.pick(0)]).all()
    # A row for every move tried: the decision's position, the move, the rollouts' average.
    rows = search_rows(obs, tried)
    n = int(tried.rank.sum())
    assert rows["state"].shape == (n, durak_rs.STATE_DIM) and rows["action"].shape == (n, durak_rs.ACTION_DIM)
    assert rows["hist"].shape == (n, durak_rs.HIST_LEN, durak_rs.TOKEN_DIM) and (rows["opp_hand"] == 0).all()
    assert np.abs(rows["reward"]).max() <= 1 and np.allclose(rows["reward"], np.clip(tried.mean()[tried.rank], -1, 1))
    first = wanted[0]
    assert (rows["state"][0] == obs["state"][first]).all()
    assert (rows["action"][0] == obs["actions"][obs["offsets"][first] + tried.order[0, 0]]).all()
    # Only some of the decisions: the same values for them.
    some = wanted[::3]
    part = try_moves(model, env, obs, values, some, "cpu", search)
    assert np.allclose(part.value, tried.value[::3], equal_nan=True)
    buf = Buffer(1000)
    buf.add(rows)
    assert buf.filled == n


def test_search_rows_in_the_loss_leave_the_played_rows_as_they_were():
    torch.manual_seed(0)
    model = QNet(hidden=32, layers=2, lstm=16, canonical=True, guess=True)
    env, obs = observation(games=16)
    env.step(obs["ids"], choose(model, obs, "cpu"))
    while len((s := env.take_samples())["reward"]) < 24:
        o = env.observe(min=1)
        env.step(o["ids"], choose(model, o, "cpu"))
    state, hist, action, reward, opp_hand = (torch.from_numpy(s[k][:24]) for k in ("state", "hist", "action", "reward", "opp_hand"))
    soft = reward.clone()
    soft[16:] = torch.linspace(-0.9, 0.9, 8)
    alone, a = model.loss(state[:16], hist[:16], action[:16], reward[:16], opp_hand[:16], guess_weight=0.5)
    both, b = model.loss(state, hist, action, soft, torch.cat([opp_hand[:16], torch.zeros(8, dtype=torch.int64)]), guess_weight=0.5, searched=8)
    assert a["value"] == pytest.approx(b["value"], abs=1e-6) and a["guess"] == pytest.approx(b["guess"], abs=1e-6)
    out = model(state[16:], hist[16:], action[16:])[0].squeeze(-1)
    errors = (out - soft[16:]) ** 2
    assert b["search"] == pytest.approx(errors.mean().item(), abs=1e-6)
    # A search row weighs as much as a played one.
    assert both.item() == pytest.approx(alone.item() + errors.sum().item() / 16, abs=1e-5)
    heavy, _ = model.loss(state, hist, action, soft, opp_hand, guess_weight=0.0, searched=8, search_weight=3.0)
    plain, _ = model.loss(state[:16], hist[:16], action[:16], reward[:16], opp_hand[:16])
    assert heavy.item() == pytest.approx(plain.item() + 3 * errors.sum().item() / 16, abs=1e-5)
    with pytest.raises(AssertionError):
        three = QNet(hidden=32, layers=2, lstm=16, outcomes=3)
        three.loss(state, hist, action, reward, opp_hand, searched=8)


def test_training_with_search_rows(tmp_path):
    import json

    args = [
        "--run", "s", "--runs", str(tmp_path), "--minutes", "0.1", "--games", "64", "--opponents", "net,bot1",
        "--batch", "64", "--hidden", "32", "--layers", "2", "--canonical", "--shuffle", "--guess", "0.5",
        "--eval", "bot1:2", "--report-every", "1",
        "--search-time", "0.5", "--search", "deals=2,top=2,guess=1", "--search-roots", "8", "--search-buffer", "64",
    ]  # fmt: skip
    main(args)
    model, ckpt = load(tmp_path / "s" / "last.pt")
    assert ckpt["step"] > 0 and model.guesser is not None
    reports = [json.loads(line) for line in (tmp_path / "s" / "log.jsonl").read_text().splitlines() if '"report"' in line]
    assert reports
    found = [r["search"] for r in reports]
    assert sum(f["decisions"] for f in found) > 0 and found[-1]["kept"] == 64
    assert all(0 <= f["switched"] <= 1 and f["apart"] >= 0 for f in found)
    assert any("search" in r["loss"] for r in reports), "no batch had search rows"
    assert all(0 < r["time"]["caller"]["search"] < 0.9 for r in reports[1:])
    # The settings are checked before anything is played.
    for bad in (["--search", "deals=two"], ["--guess", "0", "--run", "no-guess"], ["--outcomes", "3", "--run", "three"]):
        with pytest.raises(SystemExit):
            main(args + bad)


def bits(sets):
    return {i for i in range(36) if sets[i] > 0}


def test_relabel_keeps_the_position_consistent():

    env = durak_rs.VecEnv(games=64, seed=3, opponents=["net"])
    obs = env.observe(min=64)
    state, hist = torch.from_numpy(obs["state"]), torch.from_numpy(obs["hist"])
    actions, offsets = torch.from_numpy(obs["actions"]), torch.from_numpy(obs["offsets"])
    rows = torch.repeat_interleave(torch.arange(len(state)), offsets[1:] - offsets[:-1])
    for shuffle in (False, True):
        r = Relabel(state, shuffle, torch.Generator().manual_seed(1))
        s, h, a = r.state(state), r.hist(hist), r.actions(actions, rows)
        assert (s[:, 288:292] == torch.tensor([1.0, 0, 0, 0])).all()
        assert torch.equal(s.sum(1), state.sum(1))
        for i in range(len(state)):
            # The face-up trump card is a trump: suit 0.
            assert all(c < 9 for c in bits(s[i, 7 * 36 : 8 * 36]))
            # Ranks do not change.
            assert sorted(c % 9 for c in bits(s[i, :36])) == sorted(c % 9 for c in bits(state[i, :36]))
            hand = bits(s[i, :36])
            for k, card in a[rows == i].tolist():
                if k in (1, 2) and card:  # attacks and defences come from the hand
                    assert card - 1 in hand
            # History cards keep their ranks; empty slots stay empty.
            old, new = hist[i, :, 2], h[i, :, 2]
            assert torch.equal(old == 0, new == 0)
            assert torch.equal((old[old > 0] - 1) % 9, (new[new > 0] - 1) % 9)
        # A card set and its bit mask relabel the same way.
        masks = ((state[:, :36] > 0).long() << torch.arange(36)).sum(1)
        assert torch.equal(r.card_sets(hand_bits(masks)[:, None])[:, 0], s[:, :36])


def test_variants_train_and_play():
    torch.manual_seed(0)
    env, obs = observation(seed=5)
    for cfg in (dict(canonical=True), dict(canonical=True, outcomes=3, guess=True)):
        model = QNet(hidden=32, layers=2, lstm=16, **cfg)
        c = choose(model, obs, "cpu")
        assert ((0 <= c) & (c < np.diff(obs["offsets"]))).all()
        b = len(obs["ids"])
        action = torch.from_numpy(obs["actions"])[torch.from_numpy(obs["offsets"][:-1])]
        loss, parts = model.loss(
            torch.from_numpy(obs["state"]), torch.from_numpy(obs["hist"]), action,
            torch.tensor([-1.0, 0.0, 1.0] * 6)[:b], torch.full((b,), 0b1011, dtype=torch.long),
            shuffle=True, guess_weight=0.5,
        )  # fmt: skip
        loss.backward()
        assert ("guess" in parts) == cfg.get("guess", False)


SMALL = ["--games", "64", "--opponents", "net,bot1", "--batch", "64", "--hidden", "32", "--layers", "2"]


def events(run_dir):
    import json

    return [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]


def test_resume_continues_the_run(tmp_path):
    base = ["--run", "r", "--runs", str(tmp_path), "--minutes", "0.05", "--eval", "", *SMALL]
    main(base)
    _, first = load(tmp_path / "r" / "last.pt")
    main([*base, "--resume", "auto"])
    _, second = load(tmp_path / "r" / "last.pt")
    assert second["session"] == 1 and first["session"] == 0
    assert second["step"] > first["step"] and second["samples"] > first["samples"]
    assert second["minutes"] > first["minutes"]
    starts = [e for e in events(tmp_path / "r") if e["event"] == "start"]
    assert [e["step"] for e in starts] == [0, first["step"]]


def test_sigterm_saves_and_stops(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    cmd = [sys.executable, "-m", "durak_train.dmc", "--run", "s", "--runs", str(tmp_path), "--minutes", "5",
           "--eval", "bot1:2", "--report-every", "1", *SMALL]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = tmp_path / "s" / "log.jsonl"
    deadline = time.time() + 60
    while time.time() < deadline and not (log.exists() and '"report"' in log.read_text()):
        time.sleep(0.2)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, out
    assert "stopped by SIGTERM" in out
    end = events(tmp_path / "s")[-1]
    assert end["event"] == "end" and end["reason"] == "signal SIGTERM"
    assert not any(e["event"] == "eval" for e in events(tmp_path / "s")), "no final evaluation after a stop"
    _, ckpt = load(tmp_path / "s" / "last.pt")
    assert ckpt["step"] == end["step"]
    assert not (tmp_path / "s" / "last.tmp").exists()


def test_net_endgame_is_kept_with_the_checkpoint(tmp_path):
    base = ["--run", "n", "--runs", str(tmp_path), "--minutes", "0.05", "--eval", "bot1:2", *SMALL]
    main([*base, "--net-endgame"])
    _, ckpt = load(tmp_path / "n" / "last.pt")
    assert ckpt["net_endgame"] is True
    ev = [e for e in events(tmp_path / "n") if e["event"] == "eval"]
    assert ev and all(e["endgame"] == "net" for e in ev)
    # Resuming in the other mode is refused.
    with pytest.raises(SystemExit):
        main([*base, "--resume", "auto"])
    main([*base, "--resume", "auto", "--net-endgame"])


def test_the_mean_of_checkpoints(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    nets = {}
    for i, step in enumerate([90, 100, 1000, 1001]):
        torch.manual_seed(i)
        net = QNet(hidden=32, layers=2, lstm=16, canonical=True, guess=True)
        name = "last" if step == 1001 else f"step{step}"
        optimizer = torch.optim.Adam(net.parameters()).state_dict()
        save(net, run / f"{name}.pt", optimizer=optimizer, step=step, samples=10 * step, minutes=float(i), net_endgame=False)
        nets[step] = net.state_dict()
    save(QNet(hidden=32, layers=2, lstm=16), run / "step7.guess.pt", step=7)  # not a checkpoint of the run
    # By the number of the step, and last.pt is the newest.
    assert [p.name for p in average.newest(run, 3)] == ["step100.pt", "step1000.pt", "last.pt"]
    average.main([str(run), "--last", "3"])
    mean, ckpt = load(run / "avg3.pt")
    for name, tensor in mean.state_dict().items():
        assert torch.allclose(tensor, (nets[100][name] + nets[1000][name] + nets[1001][name]) / 3, atol=1e-6)
    # The optimizer's state is left out, the counters are the newest checkpoint's.
    assert "optimizer" not in ckpt and ckpt["averaged"] == [100, 1000, 1001]
    assert (ckpt["step"], ckpt["samples"], ckpt["minutes"], ckpt["net_endgame"]) == (1001, 10010, 3.0, False)
    # Checkpoints by name; one checkpoint is its own mean.
    average.main([str(run / "step90.pt"), str(run / "last.pt"), "--out", str(tmp_path / "two.pt")])
    two, _ = load(tmp_path / "two.pt")
    assert torch.allclose(two.state_dict()["move.weight"], (nets[90]["move.weight"] + nets[1001]["move.weight"]) / 2, atol=1e-6)
    average.main([str(run / "step90.pt"), "--out", str(tmp_path / "one.pt")])
    one, _ = load(tmp_path / "one.pt")
    assert all(torch.equal(t, nets[90][k]) for k, t in one.state_dict().items())
    # last.pt saved at the step of the newest step file is that checkpoint, not one more.
    save(QNet(hidden=32, layers=2, lstm=16, canonical=True, guess=True), run / "last.pt", step=1000)
    assert [p.name for p in average.newest(run, 3)] == ["step90.pt", "step100.pt", "step1000.pt"]
    # Networks of different shapes, more checkpoints than there are, files without --out.
    save(QNet(hidden=48, layers=2, lstm=16, canonical=True, guess=True), tmp_path / "other.pt", step=5)
    for bad in ([str(run / "step90.pt"), str(tmp_path / "other.pt"), "--out", str(tmp_path / "bad.pt")],
                [str(run), "--last", "9"], [str(run / "step90.pt")], [str(run), "--out", str(tmp_path / "bad.pt")]):  # fmt: skip
        with pytest.raises(SystemExit):
            average.main(bad)
    assert not (tmp_path / "bad.pt").exists()
