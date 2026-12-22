# Neurodurak: a neural network for two-player durak

QNet, 1.28M parameters. The position (302 features) and each legal move go through a shared 4×512 MLP; the last 32 moves go through a 128-unit LSTM. It outputs the expected game outcome for every legal move, and a second head guesses the opponent's hand. Trained from scratch with Deep Monte Carlo (as in DouZero), then on the results of its own rollout search: 24 hours on one RTX 3090, ~35M games (80% self-play), 1.54B positions; the final weights are the mean of the last 24 checkpoints. Against a strong rule-based bot that solves the endgame exactly, it ends up the durak (the loser) in 31.4% ± 0.3 of games without search and 29.2% ± 0.7 with search. Runs in the browser via WebAssembly (333 KB module, 4.9 MB weights). Play against it: [aidurak.ru](https://aidurak.ru)

https://github.com/user-attachments/assets/87df08e7-73b6-4810-b882-ab774d427be5

The game is two-player Podkidnoy Durak with 36 cards; no recorded human games were used. This repository is the whole project: a Rust engine and rule bots, training in PyTorch, rollout search at play time, the WebAssembly build, and a record of what worked and what did not. The weights are on [Hugging Face](https://huggingface.co/shakurvi/neurodurak) and in the [v1.0 release](https://github.com/vental/neurodurak/releases/tag/v1.0).

## Result

The measure is the **durak rate**: the share of games in which the bot is left the durak (the loser) against a strong rule-based bot (`bot5` in the code) that solves the endgame exactly and searches every layout of the hidden cards when one or two cards are left in the deck.

| Bot | Durak rate | Wins |
|---|---|---|
| network without search | 31.4% ± 0.3 | — |
| network with search on 16 deals and the last-cards search | **29.2% ± 0.7** | 66% |

Training took 24 hours on one RTX 3090, about 35M games (80% of them self-play). How we got there is below; the details with error bars are in [RESULTS.md](RESULTS.md); what is done and what is next is in [PLAN.md](PLAN.md).

The whole bot runs in the browser: a 334 KB WebAssembly module and 4.9 MB of weights; a move with search takes about 11 ms on a laptop and 27 ms on an iPhone 13 mini (median). This is the bot on [aidurak.ru](https://aidurak.ru).

## Architecture

The position is encoded once per decision (the context); each legal move's features are added to it, and the shared layers give that move's value. Cards and move kinds share their embeddings between the history and the move. A second head guesses the opponent's hand from the same context.

```mermaid
flowchart TB
    H["History: last 32 moves<br/>who · move kind · card · bout"]
    S["Position<br/>302 features"]
    M["Each legal move<br/>move kind · card"]

    H -->|"embeddings, 32 × 80"| L["LSTM 128<br/>(last output)"]
    L -->|128| C["Linear 430 → 512"]
    S -->|302| C
    M -->|"embeddings, 48"| MV["Linear 48 → 512"]

    C -->|"context 512"| SUM(("+"))
    MV --> SUM
    SUM --> B["3 × (ReLU · Linear 512 → 512)"]
    B --> Q["ReLU · Linear 512 → 1"]
    Q --> V[/"Expected game outcome<br/>of this move"/]

    C --> G["ReLU · Linear 512 → 256<br/>ReLU · Linear 256 → 36"]
    G --> O[/"Guess of the<br/>opponent's hand"/]

    classDef input fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    classDef output fill:#dcfce7,stroke:#22c55e,color:#14532d
    class H,S,M input
    class V,O output
```

## The approach and how it worked out

We found no strong published neural network for durak itself, so the approach follows Dou Dizhu, the closest card-shedding game that has been studied. Before starting, two options were compared: PPO in self-play with a critic that sees all hands during training (after PerfectDou), and an AlphaZero-style network with ISMCTS search in the training loop and a separate head guessing the opponent's hand. We took a third, cheapest path and made it more complex only when measurements asked for it: first a network without search, then search at play time, then search in training.

- **Training is Deep Monte Carlo, as in DouZero:** the network scores each "position + move" pair by the outcomes of self-play games. It worked from scratch: in 2 hours the network reached 40% against the strong rule-based bot, but this way it barely grew further. PPO and a critic that sees all hands were not needed and not tried.
- **Input:** card features and counters (302 numbers) plus the history of the last 32 moves through an LSTM. The trump is always encoded as "suit 0", and the other suits are permuted during training — the biggest gain among the network variants.
- **Network:** a plain 4×512 MLP with one value per move. Strength comes from the encoding, the training scheme and the search, not from the architecture; a transformer over cards was not tried.
- **The endgame is solved, not played by the network:** with an empty deck the game is solved exactly, and with 1–2 cards in the deck every layout is searched. A network that played the endgame itself was worse.
- **Search at play time** is rollouts of the network's best moves over deals of the hidden cards, not ISMCTS: −6…−8 pp against the strong rule-based bot.
- **Search in the training loop** (the AlphaZero idea): 10 hours of training on its own search results made the network itself 3.8 pp stronger, but the bot with search barely moved: the teacher became only a little stronger than the pupil.
- **Weight averaging** of the last checkpoints, plus 12 more hours of training from the average with a smaller learning rate, gave the final 29.2%.
- **Guessing the opponent's hand:** a separate head trained together with the network guesses better but barely helps the search; weighting deals by the opponent's moves on top of it adds nothing.
- **Comparing versions:** an arena of a few hundred games is not enough — it takes thousands of games, shared deals and mirrored deals.

## Layout

| Path | What |
|---|---|
| `nn/core/` | Rust engine: rules, bots 1/3/4/5, exact endgame solver, batched games for training, the network without PyTorch, the whole bot (`netbot.rs`), rollout search |
| `nn/py/` | Python bindings (PyO3, module `durak_rs`) |
| `nn/train/` | training and evaluation in PyTorch: the network, Deep Monte Carlo, search, the hand guess, weight averaging, weight export |
| `nn/wasm/` | the bot built for WebAssembly, and a check against the native build in Node |
| `nn/k8s/` | training on Kubernetes with a GPU |
| `results/`, `RESULTS.md` | raw logs and the log of every measurement |
| `PLAN.md` | goal, status, steps with outcomes, what is next |
| `CLAUDE.md` | a short project summary and all commands |

## Quick start

The easiest way is the dev container (`.devcontainer/`): it has Rust, uv with Python 3.12, and Node.

From the repository root:

```sh
cd nn
cargo test --release                                  # engine, bots, solver
cargo run --release --example tournament -- --games 4000 bot4 bot1

uv venv .venv --python 3.12
uv pip install --python .venv maturin pytest numpy "torch<2.16"   # torch 2.16 fails the LSTM on CPU ("could not create a primitive")
(cd py && ../.venv/bin/maturin develop --release && ../.venv/bin/pytest -q tests)
(cd train && ../.venv/bin/pytest -q)

cd train && ../.venv/bin/python -m durak_train.dmc --run first --minutes 60 --threads 6 \
  --canonical --shuffle --lr 1e-4 --buffer 2000000 --eval bot1:10,bot5:10
```

All other commands (evaluation, search, weight export, the WebAssembly build) are in [CLAUDE.md](CLAUDE.md).

The weights of the best network are on [Hugging Face](https://huggingface.co/shakurvi/neurodurak) (also as safetensors) and attached to the [v1.0 release](https://github.com/vental/neurodurak/releases/tag/v1.0): `avg24.net` for the Rust bot and the WebAssembly build, `avg24.pt` for PyTorch, `avg24.cases` to check the Rust network against PyTorch. Put them in `nn/train/runs/d8-avg16-lr3e5/`:

```sh
gh release download v1.0 --repo vental/neurodurak --dir nn/train/runs/d8-avg16-lr3e5
cd nn && cargo run --release --example netbot -- train/runs/d8-avg16-lr3e5/avg24.net --late --search deals=16 --vs bot5:8 --games 1024
```

The recorded games for the engine cross-check (`nn/core/testdata/`, 120 MB) are not published; without them `cargo test` skips the cross-check.

## About the game

### What is proven

Édouard Bonnet (IJCAI 2016) studied generalized two-player durak with an empty deck and open cards:

- Deciding whether a player has a winning strategy is PSPACE-complete.
- Even the question "can this attack be defended to the end" is NP-hard.

So a compact rule for optimal play should not be expected. The real 36-card game is finite, so an optimal strategy exists in principle, but nobody has computed it.

### What experiments showed

All data are for Podkidnoy Durak, 36 cards, two players. MCTS (Monte Carlo Tree Search) is a search over the move tree with random playouts.

| Comparison | Result | Source |
|---|---|---|
| MCTS against the "play the lowest card" heuristic | MCTS wins 77–85% | Zarlykov, 2023 |
| MCTS against a set of hand-written rules | MCTS wins 68–78% | Zarlykov, 2023 |
| "Play the lowest card" against random play | the heuristic wins 89–94% | Zarlykov, 2023 |
| The right to move first | about 50%, no significant advantage | Zarlykov, 2023 |
| "Expert" against "novice" in simulation | 71% / 25%, 4% draws | Ilmer |

The ranges are the confidence intervals from the work itself. Skill matters a lot, but the deal leaves the weaker player a noticeable share of wins.

The poker-bot method, counterfactual regret minimization (CFR), was tried in the jester project. For 36 cards it proved too expensive to compute.

### Practical principles

1. **Two phases.** While there is a deck, the goal is to improve the hand: shed small cards, keep trumps and pairs; taking cards is cheap. When the deck is empty, the goal is to get rid of cards; taking is expensive.
2. **Counting cards.** There are 9 trumps, and they are what to count first. One on one, once the deck is gone, the opponent's hand is everything that is neither in the discard pile nor in your hand.
3. **The endgame is computed, not guessed.** With an empty deck, the two-player game becomes a game of perfect information. MCTS bots play strongest exactly there.
4. **Saving trumps.** Beat with the lowest card that is enough; do not spend a trump on small cards while the deck is thick.
5. **Tempo.** The player who takes skips their attack, so at the end of the game the right to move often matters more than the quality of the cards.
6. **The last draw.** The bottom trump is known; the attacker draws first and the defender last. By counting the deck you can steer who gets it.
7. **Ranks.** Lead with low cards and pairs, and track which ranks have already gone: it decides what can be thrown in.

### Three or more players

The theory is weaker: one player loses, tacit coalitions are possible, and optimal strategy is not strictly defined. Bonnet leaves this case as an open question.

## Sources

- [Bonnet, The Complexity of Playing Durak (IJCAI 2016)](https://ijcai.org/Proceedings/16/Papers/023.pdf)
- [Zarlykov, Artificial Intelligence for the Card Game Durak (2023)](https://dspace.cuni.cz/handle/20.500.11956/179615)
- [Ilmer, Two player Durak analysis](https://veniamin-ilmer.github.io/analysis/durak.html)
- [jester: MCTS and CFR for durak](https://github.com/dmhacker/jester)
- [jorisperrenet/durak: an MCTS bot](https://github.com/jorisperrenet/durak)
- [DouZero (ICML 2021)](https://proceedings.mlr.press/v139/zha21a/zha21a.pdf)
- [PerfectDou (NeurIPS 2022)](https://proceedings.neurips.cc/paper_files/paper/2022/file/e26f31de8b13ec569bf507e6ae2cd952-Paper-Conference.pdf)
- [Field-Time Transformers (arXiv, November 2026)](https://arxiv.org/html/2611.35759)
- [AlphaZe** (Frontiers in AI, 2023)](https://frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2023.1014561/full)
- [Policy Based Inference in Trick-Taking Card Games (2019)](https://arxiv.org/pdf/1905.10911)

## License

[MIT](LICENSE).
