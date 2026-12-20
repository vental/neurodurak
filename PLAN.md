# A neural-network bot for durak: plan

High level, without implementation details. The approach, the theory of the game and sources are in [README.md](README.md); every measurement with error bars and logs is in [RESULTS.md](RESULTS.md). Status as of 21 December 2026.

## Problem and goal

- **Game:** Podkidnoy Durak, two players, 36 cards.
- **Stack:** a Rust engine with PyO3 bindings, the network in PyTorch, long runs on `teremok` — a server with an RTX 3090 and 16 CPU threads (Kubernetes, `nn/k8s/`).
- **Goal** (from the original plan, 2026-12-13), step by step:
  1. the bot is the durak in no more than 30% of games against bot5 — **reached**: 29.2% ± 0.7;
  2. a network trained only against the frozen bot wins little against it — not checked;
  3. the bot does not lose to strong human players — not checked.

## Where we are

| What | Where | Status |
|---|---|---|
| Rules and engine | `nn/core`, `nn/py` | Cross-checked move for move against the earlier TypeScript engine on 13,000 games; about 18M random games per minute per core. Up to 6 cards per bout, everyone throws in, the holder of the lowest trump moves first, draws exist |
| Bots and bench | `bots.rs`, `evaluate.py`, `netbot` | bot1 (rules), bot3–bot5 (exact endgame and a search over all layouts with 1–2 cards in the deck); the yardstick is bot5. Deals do not depend on moves, mirrored pairs, networks compared on the same deals |
| Network | `encode.rs`, `model.py` | 302 position features and a 32-move history; `QNet` scores every legal move; canonical suits are the biggest gain among the variants |
| Training | `dmc.py`, `average.py` | Deep Monte Carlo from scratch, then on its own search results, then from averaged weights with a smaller learning rate. 24 hours on an RTX 3090 in all, about 35M games |
| Bot | `netbot.rs`, `search.rs` | Network `d8-avg16-lr3e5/avg24` + search on 16 deals + last-cards search + exact solver: **29.2% ± 0.7 against bot5**, wins 66%. The network alone, without search — 31.4% ± 0.3 |
| Browser | `nn/wasm` | 334 KB module and 4.9 MB of weights; a move with search takes 11 ms on a laptop and 27 ms on an iPhone 13 mini (median). The game page is a separate project |

## Steps

| # | Step | Outcome |
|---|---|---|
| 1 | Exact evaluation | Done: ±1.8 pp against bot5 on 2560 games |
| 2 | Network drift | Done: `--lr 1e-4 --buffer 2000000` — the network does not drift |
| 3 | Hybrid: network + last-cards search + solver | Done: −3.7…−5.3 pp against bot5 over the bare network |
| 4 | Long training on game outcomes | Done, hit a plateau: ~40% against bot5 |
| 5 | Mid-game search | Done: another −3.5…−4.6 pp; the bot — 30.7–31.8% |
| 6 | Training on search results and weight averaging | Done: the bot5 goal reached, 29.2% |
| 7 | Deployment and checks | Browser done; weakness check and human games — not yet |

### 1. Exact evaluation

Deals come from their own random stream and do not depend on moves; every deal is played twice with seats swapped; networks are compared on the same deals. Mirrored pairs narrow the interval by only 2–5%: precision comes from the number of games — 2560 games give ±1.8 pp against bot5, 5120 give ±1.3, and the difference between two networks to ±1 pp needs about 16.5k games per network. `RESULTS.md`, "Exact bench and re-evaluation of checkpoints".

### 2. Network drift

With the default learning rate (3e-4) the network drifts after ~30M positions: +14.5 ± 1.8 pp against bot5 within an hour. A learning rate of 1e-4 removes the drift, a 2M-position buffer slows it, `--epsilon 0.05` does not help; together the learning rate and the buffer keep the network from drifting up to 917M positions. The spread between runs with identical settings was not measured. `RESULTS.md`, "Drift: learning rate, random moves, buffer".

### 3. Hybrid

While the deck holds more than two cards, the network moves; with 1–2 cards — a search over all layouts, as in bot5 (budget 1M positions); with an empty deck — the solver. On the best network of step 4: 36.3% ± 0.7 against bot5 instead of 40.0%. The search budget cannot be lowered: at 100k it is no better than playing without it. `RESULTS.md`, "Hybrid: network, last-cards search, solver", "Exact solver budgets".

### 4. Long training on game outcomes

Two hours (`d4-lr1e4-buf2m`, 249M positions) gave 40.0% ± 0.7 against bot5 and 10.7% against bot1. Eight hours with a hand guess trained together with the network (`d4-guess-8h`, 917M positions) went no higher: after ~300M positions growth nearly stops. Training length alone does not take this scheme above ~40%. `RESULTS.md`, "Long run: learning rate 1e-4 and a 2M buffer together", "Eight-hour run with a hand guess".

### 5. Mid-game search

The network's 4 best moves are tried in 16–64 deals of the hidden cards; the network plays the bout out for both sides, each seeing only its own cards; the position at the start of the next bout is scored by the network. The move changes if another is better by one standard error. Gives −6…−8 pp against bot5 over the bare network and nothing against bot1 (in the rollouts the opponent is the network itself, and bot1 plays differently). Key findings: a rollout leaf is always a move of one's own seat (otherwise −23 pp); equally likely deals inflate the values, and the hand guess removes that. More candidates and two-bout rollouts add nothing. The Rust bot repeats Python game for game; a move with search takes 10 ms on one thread. `RESULTS.md`, "Mid-game search: rollouts", "The bot without Python: network and search in Rust".

### 6. Training on search results and weight averaging

- **Search as a teacher.** Half of the loop time, pending decisions are worked through by rollouts; every tried move becomes a training row with the mean over deals instead of the game outcome (`dmc.py --search-time 0.5`). Ten hours (`d6-search-w1-8h`) gave a network at 35.9% ± 0.2 against bot5 versus 39.7% for the start, but the bot with search did not get stronger: search on top of the new network adds ~1 pp instead of 3.5–4.5 — the teacher is hardly stronger than the pupil.
- **Cheap ways to strengthen the search** — more deals, more candidates, two-bout rollouts, deals weighted by the opponent's moves — gave nothing: the network's hand guess already takes almost everything the moves say about the hand.
- **Weight averaging** of the last 24 checkpoints, without a single minute of training, beats the final checkpoint by 2.8 ± 0.3 pp without search; in network-against-network play with search, by 7.8 ± 1.9 pp.
- **Training from the average with learning rate 3e-5:** 4 hours (`d7`) and 8 more (`d8`), each time averaging the last checkpoints: without search 33.0 → 32.1 → 31.4%, with search 30.8 → 29.6 → 29.2% against bot5. The last checkpoint without averaging was never better than the start; growth over the last 8 hours was half that of the previous 4.
- `RESULTS.md`, sections from "Trial: training on search results" to "Eight more hours from averaged weights".

### 7. Deployment and checks

- **Browser — done.** The Rust core (engine, position encoding, search, last-cards search, solver) and the network are built for WebAssembly; game outcomes match the native build. The solver budget in rollouts is 10k positions (about a quarter of a point of strength), the last-cards search budget 1M. The page needs https: over http WebKit runs without a JIT, 40 times slower. Measurements — `RESULTS.md`, "The bot without Python: network and search in Rust", "Exact solver budgets", "The bot in the browser: WebAssembly".
- **Weaknesses — not done.** Train a separate network only against the frozen bot and see how much it wins.
- **Humans — not done.** Games against strong players.

## What is next

- **Weakness check** (goal 2): an exploiter network against the frozen bot. Needs a `VecEnv` that hands decisions to two networks.
- **Human games** (goal 3).
- **Strength.** Training from averaged weights still grows, but slowly: the expectation is no more than 1 pp for the bot with search over the next 8 hours. Further options, by increasing cost:
  1. a pool of past network versions as opponents in training (`VecEnv` has only the current network and bots so far);
  2. a stronger search than the current one: ISMCTS instead of one-bout rollouts;
  3. actor-critic with a critic that sees all hands during training; the network would then need separate move and value heads.
- **Browser:** the tail of move time on a phone (worst move estimated at up to 1.9 s on about 1% of moves) and memory: the solver tables at a 1M-position last-cards budget take tens of megabytes, not checked on a phone. Android and Firefox not checked.
- **Optional:** a transformer over card tokens, Perevodnoy (passing) durak, three or more players.

## Dropped

- **An MCTS bot and a cross-check against the Zarlykov thesis.** We already have a yardstick: bot5.
- **A three-headed network as a required step.** `QNet` is kept as is; move and value heads are needed only for actor-critic.
- **Checking the pipeline by imitating a bot.** Training from scratch worked without it.
- **A network that plays the endgame itself.** Worse than the solver (`RESULTS.md`, "Two hours with the network playing the endgame"); the solver always plays the endgame.

## Risks

- **Taking evaluation noise for progress.** A 2 pp effect shows only from ~16.5k games per variant; the gains of the last steps are 0.4–1 pp, at the edge of what the measurement can tell apart.
- **The search is tuned to bot5.** Against bot1 it gives nothing, and against humans it is untested. Measure gains not only on bot5; the second yardstick is network against network.
- **The network reads only itself.** The hand guess is learned from its own games and may be wrong against humans; check against outside bots and live players.
- **Differences from PyTorch.** The Rust network matches PyTorch to the sixth digit, but `tanh` and the sigmoid are computed slightly differently: rarely the best move will differ. The control is a check on 2000 decisions at every weight export (`--check`, `check.mjs`).
- **One run per variant.** The spread between identical runs was not measured: a 0.5 pp difference between training variants may be chance.
