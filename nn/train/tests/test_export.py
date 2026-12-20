"""The network outside PyTorch: the weights file and the Rust forward pass that reads it
(`durak_rs.Net`, nn/core/src/net.rs) against `QNet`.

    cd nn/train && ../.venv/bin/pytest -q tests/test_export.py
"""

import numpy as np
import pytest
import torch

import durak_rs
from durak_train.export import answers, cases_bytes, decisions, weights_bytes
from durak_train.model import QNet

SMALL = dict(hidden=48, layers=3, lstm=16, card_dim=8, kind_dim=4)


def random_net(seed: int, **config) -> QNet:
    torch.manual_seed(seed)
    model = QNet(**{**SMALL, **config})
    # Larger weights than a fresh network's, so that the gates and the ReLUs are in use.
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(3.0)
    return model.eval()


@pytest.mark.parametrize(
    "config",
    [
        dict(canonical=True, guess=True),
        dict(canonical=False, guess=True),
        dict(canonical=True, outcomes=3),
        dict(canonical=False, layers=1, lstm=7, card_dim=5, kind_dim=3),
        dict(canonical=True, guess=True, hidden=512, layers=4, lstm=128, card_dim=32, kind_dim=16),
    ],
)
def test_the_rust_forward_pass_gives_what_pytorch_gives(config):
    model = random_net(1, **config)
    obs = decisions(model, 300, seed=11)
    values, guess = answers(model, obs)
    net = durak_rs.Net(weights_bytes(model, "a test"))
    assert net.note == "a test"
    ours = net.values(obs["state"], obs["hist"], obs["actions"], obs["offsets"])
    assert ours.shape == values.shape and ours.dtype == np.float32
    np.testing.assert_allclose(ours, values, atol=1e-4, rtol=0)
    if guess is None:
        with pytest.raises(ValueError, match="no guess head"):
            net.guess(obs["state"], obs["hist"])
    else:
        np.testing.assert_allclose(net.guess(obs["state"], obs["hist"]), guess, atol=1e-4, rtol=0)

    # The same through a cases file.
    a = net.agreement(cases_bytes(obs, values, guess))
    assert (a["decisions"], a["moves"]) == (300, len(values))
    assert a["value_gap"] < 1e-4 and a["same_best"] >= 299
    assert (a["guess_gap"] is None) == (guess is None)
    assert guess is None or a["guess_gap"] < 1e-4


def test_decisions_come_from_all_of_a_game():
    model = random_net(2, canonical=True)
    obs = decisions(model, 400, seed=3)
    assert obs["state"].shape == (400, durak_rs.STATE_DIM) and obs["hist"].shape == (400, durak_rs.HIST_LEN, 4)
    assert obs["offsets"][0] == 0 and obs["offsets"][-1] == len(obs["actions"])
    assert (np.diff(obs["offsets"]) > 1).all(), "a decision without a choice"
    deck = np.rint(obs["state"][:, durak_rs.STATE_DIM - 10] * 24)
    assert (deck == 0).any() and (deck > 12).any(), "the endgame and the start are both there"
    full = (obs["hist"][:, 0, 0] != 0).mean()
    assert 0.1 < full < 0.95, "short histories and full ones are both there"


def test_bad_input_is_refused():
    model = random_net(3, canonical=True)
    net = durak_rs.Net(weights_bytes(model))
    obs = decisions(model, 10, seed=5)
    actions = obs["actions"].copy()
    actions[0, 1] = 37
    with pytest.raises(ValueError, match="move out of range"):
        net.values(obs["state"], obs["hist"], actions, obs["offsets"])
    with pytest.raises(ValueError, match="offsets"):
        net.values(obs["state"], obs["hist"], obs["actions"], obs["offsets"][:-1])
    with pytest.raises(ValueError, match="weights file"):
        durak_rs.Net(b"something else")
    with pytest.raises(ValueError, match="cases file"):
        net.agreement(b"something else")
