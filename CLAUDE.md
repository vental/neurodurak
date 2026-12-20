# Durak: a neural network

A neural network for two-player Podkidnoy Durak: Rust engine and bots, training in PyTorch, search at play time, strength measurements, and the bot built for WebAssembly for the browser. Overview and results are in `README.md`, every measurement in `RESULTS.md`, the plan in `PLAN.md`. The dev container is the easiest place to work (`.devcontainer/README.md`).

## How to work

- **Language:** talk to the user in Russian. Everything in the repository — documentation, `RESULTS.md`, plans, code, comments, commit messages — is in English.
- **Commit only when the user asks.**
- **Report runs honestly, with error bars.** Raw logs go to `results/`, the summary to `RESULTS.md`.
- **Install or run nothing on the training server without explicit consent.** Reading its state (`nvidia-smi`, `df`, `ps`) is fine.

## Commands

```sh
nn/wasm/build.sh nn/train/runs/d8-avg16-lr3e5/avg24.net [DIR]   # the bot for WebAssembly: durak.js, durak_bg.wasm and the weights net.bin into DIR (default nn/wasm/pkg, not in git). Needs the wasm32-unknown-unknown target and wasm-bindgen of the same version as in nn/Cargo.lock
node nn/wasm/check.mjs WEIGHTS --cases FILE --slots 256 --rounds 8 --expect GRID   # the WebAssembly build from nn/wasm/pkg in Node: the network against PyTorch, and the same games as native (GRID is --results of the netbot bench)
cd nn && cargo test --release                    # Rust engine + move-for-move cross-check against the recorded games in nn/core/testdata (~1 min; see "Engine cross-check")
cd nn && cargo run --release --example bench 200000 12   # engine speed on random games
cd nn && cargo run --release --example tournament -- --games 4000 bot4 bot1   # a tournament of Rust bots
cd nn && cargo run --release --example env_bench -- 1024 100 net   # speed of the batched games for training
cd nn && cargo run --release --example late_bench -- --games 2000 bot1 bot1   # the cost of solving every layout with 1–2 cards in the deck
cd nn/py && ../.venv/bin/maturin develop --release && ../.venv/bin/pytest -q tests   # the durak_rs Python module and its tests
cd nn/train && ../.venv/bin/pytest -q            # training tests (~10 s)
cd nn/train && ../.venv/bin/python -m durak_train.dmc --run NAME --minutes 60 --threads 6   # training; output in nn/train/runs/NAME (not in git); flags --canonical --shuffle --outcomes 3 --guess 0.5; --resume auto to continue; SIGTERM saves and exits; --net-endgame — the network plays the endgame too (by default the exact solver plays it); --retry-solve — if solving the endgame ran out of budget, play the bout out without search and solve again (~2.4x lighter pool); --solve-vs-bot1 — finish games against bot1 with the solver too; evaluations during training — --eval bot1:10,bot5:10 on mirrored deals (an even number of rounds; --no-mirror turns it off); train with --lr 1e-4 --buffer 2000000: at the default learning rate (3e-4) the network drifts after ~30M positions, with these two it does not drift even at 917M (it grows up to about 300M)
cd nn/train && ../.venv/bin/python -m durak_train.dmc --run NAME --resume runs/A/last.guess.pt --guess 0.5 --search-time 0.5 --search guess=1 --search-weight 8 …   # training on search results: half of the loop time pending decisions are worked through by rollouts, every tried move becomes a training row with the mean over deals instead of the game outcome; the games themselves go as without search (--search-act — play the search's move). The log shows decisions per second, how often the search disagrees with the network, and how far its values are from the network's
nn/k8s/render-train.sh NAME 600 --canonical --shuffle --opponents net:48,bot1:1,bot4:1   # the Job manifest of a training run on Kubernetes with a GPU (only prints; nn/k8s/README.md)
nn/k8s/render-gpu.sh NAME 120 evaluate /work/runs/A/last.pt /work/runs/A/last.pt+search:z=1 --vs bot5:8 --games 1024 --device cuda   # a GPU Job manifest for any durak_train module (only prints); 120 is the limit in minutes from the Job's creation, queueing included
cd nn/train && ../.venv/bin/python -m durak_train.evaluate runs/A/last.pt runs/B/last.pt --vs bot1:10,bot5:10   # compare networks on the same deals; every deal is played twice with seats swapped (--no-mirror turns it off), the second and later networks are compared with the first deal by deal; `PATH+late` (or --late-search for all) — the hybrid: with 1–2 cards in the deck bot5's search moves for the network; `PATH+search[:deals=16,top=4,z=1,guess=1]` — the network's moves are chosen by rollouts while the deck has cards (combinable: `PATH+search:z=1+late`); --device cuda — the network on the GPU
cd nn/train && ../.venv/bin/python -m durak_train.guess runs/A/last.pt --minutes 10   # teach a trained network to guess the opponent's hand (the network itself does not change) → runs/A/last.guess.pt, needed for `+search:guess=1`
cd nn/train && ../.venv/bin/python -m durak_train.export runs/A/last.guess.pt --cases runs/A/last.guess.cases   # the network without PyTorch: weights in one file runs/A/last.guess.net for the Rust code (5 MB), and 2000 decisions from games with PyTorch's answers for the cross-check
cd nn && cargo run --release --example netbot -- train/runs/A/last.guess.net --vs bot5:8,bot1:8 --games 1024 --late --search guess=1,deals=64   # the whole bot in Rust without Python (network, search, last-cards search, solver) against bots: the same deals and the same play as evaluate with the same --games, rounds and seed; prints move time by kind (--threads 1 — honest single-thread time, --play-out — play the endgame move by move); --check FILE.cases — check the network against PyTorch; --results FILE — the outcome of every game
cd nn && cargo run --release --example netbot -- train/runs/A/last.net --late --search deals=16 --vs net:8 --opponent train/runs/B/last.net --opponent-late --opponent-search deals=16 --games 1024   # network against network on the same deals and seats as against bots: the `net` opponent is a bot on the `--opponent` weights with its own settings (`--opponent-search`, `--opponent-late`; without them — the network without search), solver budgets shared; prints the share of games where the first network was the durak, `--results` — the outcome of every game for it
cd nn/train && ../.venv/bin/python -m durak_train.average runs/A --last 24   # the mean weights of a run's last checkpoints (last.pt included) → runs/A/avg24.pt, then export and the bench; the optimizer state is not averaged, counters come from the last checkpoint
cd nn/train && ../.venv/bin/python -m durak_train.bench runs/B-suits/last.pt --opponents net --solve-at-empty   # where the time goes: network, solver, bots
cd nn/train && ../.venv/bin/python -m durak_train.calibration runs/A/last.pt   # how well the network's value predicts the outcome, by cards left in the deck
cd nn/train && ../.venv/bin/python -m durak_train.choice runs/A/last.pt   # how often the network picks the best move with 1–2 cards in the deck (exact, by the solver)
cd nn/train && ../.venv/bin/python -m durak_train.style runs/A/last.pt --vs bot1   # style: how often it takes, spends trumps, passes
```

## Layout

| Path | What |
|---|---|
| `nn/core/` | the Rust engine (crate `durak-core`): cards are numbers 0–35 (suit·9 + rank), a hand is a `u64` bitmask. `bots.rs` — bot1, bot3, bot4, bot5; `endgame.rs` — the exact endgame solver; `encode.rs` — what the network sees (302 numbers of position, a 32-move history, the move as integer indices); `env.rs` — `VecEnv`, an asynchronous batch of games for training (`solve_at_empty`, `net_endgame`, `mirror`, `late_search`); `net.rs` — the network without PyTorch (the same code goes into WebAssembly); `netbot.rs` — the whole bot in one call: empty deck — exact endgame, 1–2 cards — a search over layouts, otherwise the network or rollouts of its best moves (`search.rs`); `belief.rs` — a measurement of what the opponent's moves say about its hand; `text.rs` — the canonical state text for the cross-check with recorded games (`tests/replay.rs`) |
| `nn/py/` | Python bindings (PyO3, module `durak_rs`): `VecEnv`, `rollouts` (rollouts from pending decisions), `Net` (the Rust network, for the check against PyTorch). The environment is `nn/.venv` (uv, Python 3.12) |
| `nn/train/` | training (PyTorch): `model.py` — the `QNet` network (history through an LSTM, position and move into a shared layer, 4×512, one value per move); `dmc.py` — Deep Monte Carlo, the `log.jsonl` log and checkpoints; `play.py`, `evaluate.py` — the bench; `search.py` — rollout search; `guess.py` — the hand guess; `average.py` — weight averaging; `export.py` — weights into a file for Rust (formats described at the top of the file) |
| `nn/wasm/` | the bot for the browser (crate `durak-wasm`, `wasm-bindgen`): `Bot` — the network with search, `Match` — bench games for the check against the native build (`check.mjs`, `games.mjs`), `Table` — a two-player game (`view`, `events` for a game page). The core is built without the `parallel` feature |
| `nn/k8s/` | training on Kubernetes with a GPU: manifests and how to run them (`README.md`) |
| `README.md` | overview: result, approach, the theory of the game, sources |
| `results/`, `RESULTS.md` | run logs and conclusions |
| `PLAN.md` | goal, status, steps with outcomes, what is next |
| `refs/` | papers and other people's projects for reference (not in git) |

## Bots

The rule bots (`nn/core/src/bots.rs`) are the yardstick for the network and opponents in training.

| Level | What it does |
|---|---|
| 1 | rules: plays the cheapest card, saves trumps |
| 3 | + two players with an empty deck: solves the game exactly; with ≤ 2 cards in the deck, up to 30 times deals the unknown cards at random and plays the best move on average |
| 4 | level 3 + refinements, each checked by runs |
| 5 | bot4, but with 1–2 cards in the deck it solves every possible layout instead of 30 random ones. As strong as bot4, ~6x faster per move |

Level 2 existed only in the earlier TypeScript version and was not ported. bot4 against bot1 is the durak in 13.8% of games, against bot3 in 44.5% (bot3 — 51.2%). Bots 3–4 play the two-player endgame without mistakes: every loss is decided in the middle of the game, and that is where the network is needed.

## How to measure

- **Play many games.** On 30 games a difference drowns in noise. Against bots, use thousands of games.
- **Measure networks against bot1 and bot5** (`durak_train.evaluate` or the `netbot` bench). Compare two networks on the same deals — the "against the first network" line. Precision comes from the number of games: 2560 games give ±1.8 pp for the rate against bot5, 5120 give ±1.3; knowing the difference of two networks to ±1 pp needs about 16.5k games per network.
- **Against bot1 a gain may just exploit its mistakes** — measure against bot5 too.
- **Find out where the problem is before fixing it; check changes one at a time.**
- **Rarely, a three-bot game loops forever.** The tournament abandons it after 20,000 events.

## Engine cross-check

`nn/core/tests/replay.rs` checks the engine, bots and solver against games recorded by the earlier TypeScript version: `nn/core/testdata/games.jsonl` and `bots.jsonl` (120 MB, not in git; the archive comes with the repository's releases). Without them these two tests are skipped. 13,000 games were checked (2–6 players, rule variants, short decks, ~10% deliberately illegal moves): state, legal moves, events and error codes match. One rare branch is not covered: the sort when `tiebreak` was cut off by its budget.

The `target_required` error code cannot occur under the current rules: exactly one unbeaten card is ever left on the table.

## Where things stand

The best bot is the network `d8-avg16-lr3e5/avg24` (the mean weights of the last 24 checkpoints) with search on 16 deals and the last-cards search: the durak in 29.2% ± 0.7 of games against bot5, wins 66%; the network alone, without search — 31.4% ± 0.3. The way there (`RESULTS.md`): 2 hours of training on game outcomes from scratch (40% against bot5) → 10 hours on its own search results → weight averaging → 12 more hours at learning rate 3e-5 with averaging. 24 hours on an RTX 3090 in all, about 35M games. Weights are not in git.

Tried and did not help: more deals and more candidate moves in the search, two-bout rollouts, deals weighted by the opponent's moves, three outcomes instead of one value, `--epsilon`, simply training longer on outcomes (stuck at ~40% after ~300M positions). Growth from training on search with averaged weights is slowing: the last 8 hours gave −0.8 pp without search.

Not done: play against past versions of the network (`VecEnv` has only the current network and bots so far).
