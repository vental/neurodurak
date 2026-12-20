# Results

A dated log of every measurement, 13–18 December 2026. Raw logs are in `results/`, commands in `CLAUDE.md`, summaries in `README.md` and `PLAN.md`. Section 1 starts with the bots of the project's earlier TypeScript version: their code, the game page (`web/`, `src/`, `scripts/`) and the commits mentioned are not in this repository; the rules and bots now exist only in Rust. `teremok` is a server with an RTX 3090 and 16 CPU threads (single-node Kubernetes) where the long runs went (`nn/k8s/`).

How to read:

- **Durak** — how many times a player was left the durak (lost). Lower is better. Two equal players are each the durak in about half the games; three — in a third.
- **Error bars** are 95% intervals. On tens of games they are ±10–18 pp, so measurements use thousands of games.
- **The yardstick for the network** is bot5: a rule bot with an exact endgame and a search over all layouts with 1–2 cards in the deck.

## Contents

- [1. Rule bots](#1-rule-bots)
  - [Where bot3 loses, and searching the last cards of the deck (2026-12-13)](#where-bot3-loses-and-searching-the-last-cards-of-the-deck-2026-12-13)
  - [bot4 (2026-12-13)](#bot4-2026-12-13)
  - [Bots in Rust (2026-12-13)](#bots-in-rust-2026-12-13)
- [2. Neural network](#2-neural-network)
  - [First training run on CPU (2026-12-13)](#first-training-run-on-cpu-2026-12-13)
  - [Network variants: suits, three outcomes, hand guessing (2026-12-14)](#network-variants-suits-three-outcomes-hand-guessing-2026-12-14)
  - [Where the time goes, and solving the endgame once (2026-12-14)](#where-the-time-goes-and-solving-the-endgame-once-2026-12-14)
  - [Training trial on the teremok GPU (2026-12-14)](#training-trial-on-the-teremok-gpu-2026-12-14)
  - [Two hours with the network playing the endgame (2026-12-14)](#two-hours-with-the-network-playing-the-endgame-2026-12-14)
  - [Searching all layouts with 1–2 cards in the deck (2026-12-14)](#searching-all-layouts-with-12-cards-in-the-deck-2026-12-14)
  - [bot5: every layout instead of 30 guesses (2026-12-14)](#bot5-every-layout-instead-of-30-guesses-2026-12-14)
  - [Lightening the pool, and does the network know where the game is going (2026-12-14)](#lightening-the-pool-and-does-the-network-know-where-the-game-is-going-2026-12-14)
  - [The network drifts after ~30M positions (2026-12-14)](#the-network-drifts-after-30m-positions-2026-12-14)
  - [Exact bench and re-evaluation of checkpoints (2026-12-14)](#exact-bench-and-re-evaluation-of-checkpoints-2026-12-14)
  - [Hybrid: network, last-cards search, solver (2026-12-14)](#hybrid-network-last-cards-search-solver-2026-12-14)
  - [Drift: learning rate, random moves, buffer (2026-12-15)](#drift-learning-rate-random-moves-buffer-2026-12-15)
  - [Long run: learning rate 1e-4 and a 2M buffer together (2026-12-15)](#long-run-learning-rate-1e-4-and-a-2m-buffer-together-2026-12-15)
  - [Mid-game search: rollouts (2026-12-15)](#mid-game-search-rollouts-2026-12-15)
  - [Eight-hour run with a hand guess (2026-12-15)](#eight-hour-run-with-a-hand-guess-2026-12-15)
  - [The bot without Python: network and search in Rust (2026-12-16)](#the-bot-without-python-network-and-search-in-rust-2026-12-16)
  - [Trial: training on search results (2026-12-16)](#trial-training-on-search-results-2026-12-16)
  - [Exact solver budgets (2026-12-16)](#exact-solver-budgets-2026-12-16)
  - [The bot in the browser: WebAssembly (2026-12-16)](#the-bot-in-the-browser-webassembly-2026-12-16)
  - [Eight hours of training on search results (2026-12-16)](#eight-hours-of-training-on-search-results-2026-12-16)
  - [What the opponent's moves say about its hand (2026-12-16)](#what-the-opponents-moves-say-about-its-hand-2026-12-16)
  - [Network against network, and averaging the last checkpoints (2026-12-16/17)](#network-against-network-and-averaging-the-last-checkpoints-2026-12-1617)
  - [Averaged weights under search on fresh deals (2026-12-17)](#averaged-weights-under-search-on-fresh-deals-2026-12-17)
  - [Four hours of training from averaged weights (2026-12-17)](#four-hours-of-training-from-averaged-weights-2026-12-17)
  - [Eight more hours from averaged weights (2026-12-18)](#eight-more-hours-from-averaged-weights-2026-12-18)

## 1. Rule bots

Bot against bot, no models. Not saved to logs; the numbers come from runs made while developing the levels.

| Level | What it does |
|---|---|
| 1 | plays low cards, saves trumps |
| 2 | when the deck is empty and two players are left, knows the opponent's hand and calculates the current bout |
| 3 | in the same situation calculates the game to the end, and since 2026-12-13 also the last 2 cards of the deck; with three or more players moves so as to shed more cards per bout |
| 4 | level 3, refined through bot-against-bot runs (2026-12-13, see below) |

| Match | Games | Durak |
|---|---|---|
| bot2 vs bot1 | 3000 | 38% vs 54% |
| bot3 vs bot1 | 2000 | 35% vs 58% |
| bot3 vs bot2 | 3000 | 31% vs 66% |
| bot2, bot1, bot1 | 2000 | 26%, 38%, 33% |
| bot3, bot1, bot1 | 2000 | 28%, 37%, 32% |
| bot3, bot2, bot1 | 2000 | 29%, 33%, 35% |

**Re-check on 2026-12-13**, bot3 vs bot1 via `scripts/tournament.ts`:

| Run | Games | bot3 durak | bot1 durak | Draws | Log |
|---|---|---|---|---|---|
| short | 30 | 13 (43%) | 11 (37%) | 6 | — |
| long | 1000 | 313 (31%) | 609 (61%) | 78 | — |
| long, repeat | 1000 | 325 (33%) | 599 (60%) | 76 | `10-bot1-bot3` |

On 30 games the difference drowns in random noise: there bot3 even lost slightly more often. On 1000 games both runs confirm the earlier result: bot3 is the durak about half as often as bot1.

### Where bot3 loses, and searching the last cards of the deck (2026-12-13)

`scripts/deck-end.ts` solves the position exactly at the moment the deck runs out and compares it with the game's outcome. 2000 games of bot3 vs bot1, before the changes:

| bot3's position when the deck ran out | bot3 won | draw | bot3 durak |
|---|---|---|---|
| winning (47%) | 936 | — | 0 |
| drawn (6%) | 67 | 57 | 0 |
| lost (47%) | 168 | 113 | 658 |

bot3 plays the endgame without mistakes: all its losses are decided before the deck runs out. It played the middle game almost like bot1, about 47% to 47%. Its whole advantage came from bot1's endgame mistakes.

So bot3 now starts calculating when 2 cards or fewer are left in the deck:

- it deals the cards unknown to it between the opponent's hand and the deck at random, up to 30 times;
- it solves each layout to the end of the game, including the last draws;
- it picks the move that is best on average.

A move takes no more than ~300 ms. To fit in that time the solver was rewritten with bitmasks: it became 3.6 times faster and gives the same values.

| Variant (diagnostics, bot3 vs bot1) | Games | Winning position when the deck ran out | bot3 durak |
|---|---|---|---|
| no calculation | 2000 | 47% | 33% |
| deck ≤ 1 | 1200 | 46% | 34% |
| deck ≤ 2 (chosen) | 1200 | 55% | 28% |
| deck ≤ 2, up to 1 s per move | 1200 | 55% | 31% |
| deck ≤ 3, up to 1 s per move | 960 | 55% | 28% |
| deck ≤ 4 | 600 | 51% | 34% |

From 3–4 cards in the deck the calculation is no better than from 2, and from 4 it is worse. There are too many unknown cards: the method assumes the opponent sees all cards, so its decisions come out too cautious, and heavy layouts are dropped by the budget.

Tournament `scripts/tournament.ts`, 1000 games of bot3 vs bot1, log `11-bot1-bot3-late`:

| | bot3 durak | bot1 durak | Draws |
|---|---|---|---|
| before | 31–33% | 60–61% | 8% |
| after | 280 (28%) | 643 (64%) | 77 (8%) |

### bot4 (2026-12-13)

The ideas came from an independent code review by another session (Fable). I checked each one with my own runs: 2000 games two-handed or 3000 three-handed, spread around ±1–2 pp.

| Refinement | Where | Check |
|---|---|---|
| Among moves with the same exact value, take the one that beats an opponent who always plays the cheapest card | two-handed endgame, `tiebreak` in `endgame.ts` | vs bot1: 26.5% → 13.8%; vs bot3 no difference |
| Throw in any non-trump, not only up to the queen | before the deck runs out | vs bot3 without it the gap is 1.4 pp instead of 6.7 |
| Take rather than spend a trump from the jack up while the deck has more than 4 cards (was 10) | before the deck runs out | without it the gap is 3.2 pp |
| With deck ≤ 2, throw in trumps up to the ten | before the deck runs out | without it the gap is 4.3 pp |
| Don't make a "shedding" move (`tempoAttack`) with three or more players | empty deck, 3+ players | vs two bot1: 19.4% → 16.7% |

Result, durak rate:

| Match | Games | bot4 | opponents | Draws |
|---|---|---|---|---|
| bot4 vs bot1 | 2000 | 13.8% | 77.5% | 174 |
| bot4 vs bot3 | 2000 | 44.5% | 51.2% | 86 |
| bot4, bot1, bot1 | 3000 | 16.7% | 39.1%, 41.0% | 95 |
| for comparison: bot3, bot1, bot1 | 3000 | 27.5% | 34.1%, 35.2% | 93 |

Choosing among equal moves does not guard against mistakes: it keeps the exact value and simply catches a weak opponent's mistakes more often. Against a strong opponent it gives nothing. The same trick in the last-cards search gave no significant benefit (vs bot3 a gap of 9.6 pp vs 6.7 with a spread of about 3), so it is not used there.

The review also found a bug: with three or more players a bot game occasionally loops forever (2–3 in 20,000). Now `scripts/tournament.ts` abandons a game after 20,000 events and reports it. In my 6000 three-handed games there were no loops.

Log: `12-bot4`.

**Simple counting did not help.** At first the second level used card counting through simple rules:

- lead a card the opponent cannot beat;
- throw in the same rank;
- defend with a card nobody can throw in on.

No rule gave a gain: over 3000 games the bot was the durak exactly as often as the first level, 46% to 46%. Counting helps only together with searching over variations.

### Bots in Rust (2026-12-13)

bot1, bot3 and bot4 were ported to `nn/core` (stage 1 of the original plan). They were checked move for move against TS on recorded games: 56k moves of bot3 and bot4 and 53k answers of the endgame solver, including refusals at the position budget. The last-cards search is random, and Rust also has no 300 ms limit, so it was checked by a tournament. Durak rate:

| Match | Rust, 4000 games | TS now, 2000 | TS, `12-bot4` |
|---|---|---|---|
| bot4 vs bot1 | 14.2% / 78.9%, draws 6.9% | 13.7% / 78.3%, draws 8.1% | 13.8% / 77.5%, draws 8.7% |
| bot4 vs bot3 | 43.9% / 50.8%, draws 5.2% | — | 44.5% / 51.2%, draws 4.3% |
| bot4, bot1, bot1 | 17.0% / 40.1%, 39.2% | — | 16.7% / 39.1%, 41.0% |

The spread is about ±1.1–1.5 pp for Rust and ±1.5–2 for TS. All differences fit within it. A bot4 move in Rust takes about 10 ms. A game of bot4 vs bot1 takes about 0.26 s of CPU time vs 0.5 s in TS, even though Rust always gets through all 30 layouts. 4000 games take a minute and a half on 12 cores.

Log: `13-rust-bots`.

## 2. Neural network

### First training run on CPU (2026-12-13)

A check that training works, before moving to `teremok`. Container without a GPU, 12 cores, 60 minutes. Network `QNet` — 1.14M parameters: move history through an LSTM of 128, four layers of 512. Training — Deep Monte Carlo, ~9.8M training positions. Opponents in training: the network itself (8 games of 10), bot1 and bot4 (1 of 10 each). In 1% of moves the network plays at random. With an empty deck the exact solver moves for the network.

Speed on CPU — ~2.8k decisions per second. Limited by the training itself on the CPU.

Evaluation without random moves. The same deals each time: 1024 games vs bot1, 512 vs bot4. The table shows the durak rate of the network:

| Minute | vs bot1 | vs bot4 |
|---|---|---|
| 15 | 44.1% ± 3.0 | 87.7% ± 2.8 |
| 30 | 40.0% ± 3.0 | 80.9% ± 3.4 |
| 45 | 37.9% ± 3.0 | 81.2% ± 3.4 |
| 60 | 43.6% ± 3.0 | 81.8% ± 3.3 |

For comparison, in Rust, 20,000 games:

- bot1 against itself — durak in 43.5–44.1% of games, draws 12.4%;
- bot1 vs bot4 — durak in 78.9% of games.

A random player vs bot1 is the durak in more than 70% of games.

**Conclusion.** Training works: in an hour the network went from scratch to roughly bot1's level. Against bot1 it is the durak in 38–44% of games (bot1 against itself — in 44%), against bot4 — in 81% (bot1 — in 79%).

The last checkpoint is worse than at minute 45, but the difference is only two spreads. These are training fluctuations, not a lasting regression.

bot4 is far away. Orders of magnitude more positions are needed: DouZero trained on billions, here ~10M. A GPU is needed.

Logs: `results/2026-12-13-14-nn-cpu1.txt`, `results/2026-12-13-14-nn-cpu1.log.jsonl`.

### Network variants: suits, three outcomes, hand guessing (2026-12-14)

Four one-hour runs on CPU with the same settings and seed as the first one (A). Turned on one at a time:
- **B** — suits. The trump is always "suit 0"; the non-trump suits are randomly permuted during training (6 variants of each sample).
- **C** — B + three outcomes. The network outputs probabilities of "durak / draw / win"; a move's value is P(win) − P(durak).
- **D** — B + guessing the opponent's hand. A second network output, loss weight 0.5.
- **E** — everything together.

All checkpoints played without random moves, on the same deals: 4096 games vs bot1 (spread ±1.1–1.5 pp) and 1024 vs bot4 (±2.1–3.1). The table shows the durak rate of the network, separated by "/" — at minutes 15, 30, 45 and 60:

| Run | vs bot1 | vs bot4 |
|---|---|---|
| A — first network | 43.6 / 38.6 / 38.0 / 40.8 | 87.0 / 80.5 / 81.4 / 82.8 |
| B — suits | 20.2 / 16.6 / 16.6 / 16.5 | 58.9 / 54.3 / 50.5 / 53.1 |
| C — B + three outcomes | 18.5 / 17.6 / 16.9 / 16.9 | 55.8 / 50.9 / 54.2 / 52.9 |
| D — B + opponent's hand | 20.1 / 16.9 / 17.4 / 18.0 | 59.2 / 55.0 / 56.5 / 54.9 |
| E — everything together | 19.5 / 17.6 / 16.5 / 18.5 | 55.7 / 52.0 / 53.8 / 55.9 |

For comparison (Rust, 4000 games): bot4 vs bot1 — durak in 14.2%, bot1 vs bot4 — in 78.9%.

**Conclusions:**
- **Suits are the main thing.** With the same budget, against bot4 the network is the durak in 50–54% of games instead of 81–83%, against bot1 — in 16.5% instead of 38–41%. The difference is many times the spread. The network no longer learns the same thing separately for each trump and each suit order. It is now close to bot4 but still weaker: against it the network is the durak in 53%, and bot4 in 41%.
- **Three outcomes and hand guessing gave nothing noticeable in an hour.** C, D and E differ from B by 1–3 pp, within the evaluation noise. How far runs with different seeds diverge was not measured, so small differences cannot be attributed to the variant. D may be slightly worse against bot4 (55–56% vs 51–54%), but this is not proven.
- **After minute 30, B barely grows:** vs bot1 16.5–16.6%, vs bot4 50–54%. How much longer training on a GPU will give is the main question for `teremok`.
- Hand guessing is worth keeping as an option for stage 4 (search on top of the network). For the strength of the network itself it is not needed yet.

Logs: `results/2026-12-14-nn-variants/`.

### Where the time goes, and solving the endgame once (2026-12-14)

Measurement `python -m durak_train.bench` on network B, without training. Container, 12 cores, network on CPU (6 threads), 1024 games at once, 60 seconds each.

| Opponents | Endgame | Decisions/s | Python computes the network | Pool threads busy | Solver in pool | Bots in pool |
|---|---|---|---|---|---|---|
| network 8 : bot1 1 : bot4 1 | played out | 6,087 | 98% | 4.9 of 12 | 27% | 71% |
| same | solved once | 6,260 | 98% | 4.8 | 24% (17% + 7%) | 75% |
| self-play only | played out | 9,369 | 97% | 2.3 | 94% | — |
| same | solved once | 10,304 | 97% | 2.0 | 94% (70% + 24%) | — |

The figures in the "Solver in pool" column for the "solved once" rows: share of played-out moves + share of one-off solves. If the deck is empty and the opponent is bot1, the game is still played out.

**Conclusions:**
- **On CPU the network itself is the bottleneck, not the games.** Python spends 97–98% of the time computing moves with the network; the game pool uses 2–5 threads of 12. The expectation that game playout would be the limit did not hold for the container. On a GPU, computing the network will cost almost nothing, and then the pool will set the limit.
- **Inside the pool the time goes to the endgame solver (94% in self-play) and to bot4's moves (71–75% in the mix):** the last-cards search, 4.8–5.7 ms per move. 10% of games against bot4 eat three quarters of the pool's work.
- **Solving the endgame once** (`solve_at_empty`) gives exactly the same outcomes and training samples as playing out. Checked:
  - by a test with identical choices — all outcomes and all samples matched;
  - by re-evaluating network B — the numbers vs bot1 and bot4 matched to a tenth.

  The pool's work on solving is 15–20% less. That is more modest than expected: 6–7% of solves do not fit in the budget of 300k positions, and such games are played out with expensive moves (3–4 ms per move). A budget of 3M is worse: 3.5% do not fit, but each solve costs 19.5 ms instead of 2.5, and the pool has twice as much work. The mode is on in training and evaluation; evaluation vs bot1 sped up from 25 to 14 s.
- **Estimate for `teremok`** (16 cores, network on the GPU) from the current pool cost of solving:
  - self-play — up to ~60–70k decisions/s;
  - mix with 10% bot4 — up to ~15–20k.

  So the share of bot4 in training should be reduced, and bot4 used more for measuring.

Log: `results/2026-12-14-env-profile.txt`.

### Training trial on the `teremok` GPU (2026-12-14)

Job `durak-train-gpu-probe`, 10 minutes from scratch, GPU free.
- **Network:** variant B (suits), network computed on the RTX 3090.
- **CPU:** PyTorch on CPU with 2 threads, game pool — up to 14 cores of the i5-14400.
- **Opponents in training:** `net:48,bot1:1,bot4:1`.

**Speed:**
- First 3 minutes — 8–14k decisions/s: games are shorter while the network is weak. After that — **16–21k, on average ~17.5k.**
- In 10 minutes — 9.2M training positions. In the container on CPU that took an hour (variant B — 11.3M in 60 minutes). Speedup — about 6 times.
- **GPU load 2–31%, memory used 1.6 GB of 24. CPU — 13.9 cores at a limit of 14.** We are limited by game playout on the CPU, as the measurement predicted. The GPU is mostly idle.

**Strength after 10 minutes** (without random moves, the first rounds of the same deals as in the variant comparison):
- vs bot1 — durak in 14.7% ± 2.2 (1024 games);
- vs bot4 — durak in 54.3% ± 6.1 (256 games).

This is the level of variant B after an hour on CPU (16.5% and 53.1%), but the evaluation here is smaller and the spread vs bot4 is wide. The training opponents also differ: there it was `net:8,bot1:1,bot4:1`.

**Deployment note.** The openebs zfs-localpv volume driver does not mount one volume into two pods at once, even on one node. The Job waited until the dev pod was deleted. The order is now: delete `durak-dev` before the Job, recreate it afterwards. Data on the volume is kept.

Logs: `results/2026-12-14-teremok-gpu-probe.*`.

### Two hours with the network playing the endgame (2026-12-14)

We wanted the network to play the whole game itself, without the exact solver. Compared two runs on `teremok`: both with `--canonical --shuffle` and opponents `net:48,bot1:1,bot4:1`.
- `b-long` — the solver plays the endgame for the network (as before). Stopped at minute 23 to switch modes.
- `n-long` — `--net-endgame`, 120 minutes.

**Speed.** Without the solver games run three times faster: ~50k decisions/s vs 15–22k. In two hours — 352M positions. The pool is almost entirely busy with bot moves; the GPU load averages 35% (up to 50%).

**Strength during training** (durak, vs bot1 / bot4):

| Minute | `b-long` (solver) | `n-long` (network) |
|---|---|---|
| 10 | 18.5% ± 2.4 / 57.0% ± 6.1 | 35.4% ± 2.9 / 70.3% ± 5.6 |
| 20 | 17.8% ± 2.3 / 53.5% ± 6.1 | 42.1% ± 3.0 / 71.5% ± 5.5 |
| 31–62 | — | ~47% / 71–77% |
| 120 | — | 44.7% ± 3.0 / 70.3% ± 5.6 |

**In two hours `n-long` did not get stronger, and against bot1 it got worse than at minute 10.** In training games against itself the network is the durak in 48%, against bot1 — in 41–50%.

**Where the loss is.** The same networks were checked on the same deals, separately with the network's endgame and with the solver's endgame (2048 games vs bot1, 512 vs bot4):

| Network | Solver plays the endgame | Network plays the endgame |
|---|---|---|
| `b-long`, 23 min | 18.8% ± 1.7 / 55.1% ± 4.3 | 48.9% ± 2.2 / 76.6% ± 3.7 |
| `n-long`, 10 min | 18.1% ± 1.7 / 56.4% ± 4.3 | 36.9% ± 2.1 / 70.7% ± 3.9 |
| `n-long`, 31 min | 30.6% ± 2.0 / 71.5% ± 3.9 | 47.7% ± 2.2 / 78.1% ± 3.6 |
| `n-long`, 120 min | 28.5% ± 2.0 / 67.6% ± 4.1 | 43.4% ± 2.1 / 70.9% ± 3.9 |

Conclusions:
- **The network plays the endgame badly.** Even after two hours, replacing the solver with the network costs 15 pp against bot1. A network trained with the solver cannot play endgames at all (+30 pp).
- **The middle game got worse.** At minute 10 with the solver, `n-long` plays like `b-long` (18%), and later worse (28–31%). Likely cause: the position value in the middle game is learned from an outcome that in self-play is decided by both sides' endgame mistakes. The network learns to play against a weak endgame, not an exact one. *Correction: the same drift also happens with the solver in the endgame (`s5-long`, `m8-long` below), so the network's endgame is not the cause here.*
- The two-handed endgame with an empty deck is deterministic and is solved exactly in milliseconds. Teaching it to the network does not pay; we keep the solver (`--net-endgame` is off by default).

Logs and summary: `results/2026-12-14-teremok-long/`.

### Searching all layouts with 1–2 cards in the deck (2026-12-14)

Question: can an exact value be computed before the deck runs out by going through all layouts the player cannot rule out? Measurement `nn/core/examples/late_bench.rs`: bots play two-handed, and positions are solved from the side of the player to move. In the container, 12 threads, search budget 300k positions.

**How many layouts.**
- With 1 card in the deck — it is the face-up trump, so counting gives the opponent's hand. There is one layout, information is complete, and the position can be solved exactly. But this happens in only 2–8% of games: usually the deck goes from 2 cards straight to 0.
- With 2 cards in the deck — the layout determines which of the unseen cards lies on top of the trump. ~5–6 layouts. In ~35% of positions the outcome depends on the layout.

**What it costs** (ms per position; with an empty deck — one solve per game):

| Games | Deck 0 | Deck 2: outcome of each layout | Deck 2: all moves in each layout | bot4 now (30 random layouts) |
|---|---|---|---|---|
| bot1–bot1 | 0.4 | 21 (2.9% of layouts unsolved) | 38 (6.9%) | — |
| bot4–bot1 | 0.6 | 21 (4.3%) | 35 (8.0%) | ~220 ms per game for all of bot4's moves |
| bot4–bot4 | 1.2 | 25 (7.8%) | 39 (12.6%) | ~600 ms per game |

Positions with a choice at 2 cards in the deck — 2.3–2.9 per game. With a budget of 1M there are almost no unsolved layouts (0.3%), but solving takes 50% longer.

**Conclusions:**
- **Not suitable as a value for training.** With 2 cards in the deck the average over layouts is not an exact value. The opponent knows its hand, and therefore knows the card in the deck, and we don't. The average assumes we move knowing the layout, so it is inflated. Meanwhile a position costs 20–50 times more per game than a solve with an empty deck. An exact value with 1 card almost never happens.
- **Useful for choosing a move.** Searching all 5–6 layouts is cheaper than bot4's 30 random guesses (they repeat the same 5–6 layouts), and without random noise. bot4's moves eat most of the pool in training, so this will speed it up. But then bot4 in Rust will diverge from TS.

Log: `results/2026-12-14-late-deck-bench.txt`.

### bot5: every layout instead of 30 guesses (2026-12-14)

bot5 exists only in Rust. It plays like bot4 except for one thing: two-handed with 1–2 cards in the deck it solves every possible layout (1 or ~5–6 of them) and plays the move that is best on average. bot4 in the same position makes 30 random guesses. If half of the layouts could not be solved, bot5 plays like bot4 without the search. A test checks that in all other positions bot4's and bot5's moves are the same.

| Tournament | Durak | Time per move |
|---|---|---|
| bot5 – bot4, 6000 games | 47.6% ± 1.3 – 46.9% ± 1.3 (draws 5.6%) | 1.74 ms – 10.47 ms |
| bot5 – bot1, 4000 games | 14.2% ± 1.1 – 79.0% | 1.48 ms |
| bot4 – bot1, 4000 games, same deals | 14.2% ± 1.1 – 78.9% | 8.44 ms |

**Same strength** (difference from bot4 within the noise), **a move is 6 times faster on average.** For training bot5 replaces bot4: same opponents, less load on the pool.

Log: `results/2026-12-14-bot5.txt`.

### Lightening the pool, and does the network know where the game is going (2026-12-14)

**Step 1: what the pool spends time on and how to lighten it.** Measurement `durak_train.bench` with network `b-long` on opponents `net:48,bot1:1,…`. In the container the network is computed on CPU, so the comparison must be of the pool's work per decision:

| Variant | Pool, µs per decision | Playing out endgames | Bot moves | One-off solves |
|---|---|---|---|---|
| bot4 (as in `b-long`) | 304 | 43% | 38% | 16% |
| bot5 | 202 | 64% | 8% | 23% |
| bot5, `--solve-vs-bot1` | 195 | 62% | 9% | 23% |
| bot5, solve budget 1M | 289 | 44% | 8% | 43% |
| bot5, budget 3M | 493 | 25% | 6% | 67% |
| **bot5, `--retry-solve`** | **85** | 1% | 19% | 67% |

- **Playing out against bot1 costs almost nothing.** With 2% of games against bot1, the `--solve-vs-bot1` flag saves only ~3%.
- **The expensive games are those where the solve at an empty deck did not fit in the budget (~5%).** They were played out, and on every network move the solver searched again and hit the budget again. A bigger budget does not help: there are fewer hard positions, but each solve is more expensive.
- **`--retry-solve`:** after a failure, the network's seat plays out the bout with bot4's moves without search, and on the next bout the solve is tried again on a smaller position. The pool load per decision is 3.6 times lower than in `b-long` (bot5 gives 1.5 times, retrying the solve another 2.4). In ~5% of games the endgame value is now slightly more approximate: for a couple of moves before the solve the network plays without search.

**Step 2: does the network know which endgame it is steering the game towards.** `durak_train.calibration`: the network plays against itself, the solver solves the endgame. For each of its moves, its value of the move is compared with how the game ended. R² = 1 − mean squared error / variance of outcomes: 0 — no better than always naming the average outcome, 1 — exact prediction. "Sign correct" — share of games with a winner where the sign of the value matched the outcome.

| Cards in the deck | `b-long` 10 min | `b-long` 23 min | `n-long` 10 min | `n-long` 120 min |
|---|---|---|---|---|
| 1–2 | 0.43 / 80% | 0.53 / 84% | 0.37 / 77% | 0.61 / 87% |
| 3–4 | 0.29 / 74% | 0.45 / 81% | 0.24 / 72% | 0.52 / 84% |
| 7–10 | 0.19 / 69% | 0.30 / 74% | 0.08 / 63% | 0.36 / 78% |
| 17–24 | 0.07 / 61% | 0.09 / 62% | 0.01 / 55% | 0.05 / 65% |

**Ceiling.** How predictable is the outcome at all with 2 cards in the deck, knowing everything except the layout? The exact solver's average over all layouts in bot5–bot5 games gives R² 0.67 and a correct sign in 86% (`late_bench`). This is an upper bound: the solver "sees" each layout.

Conclusions:
- **Just before the deck runs out, the network is almost at the ceiling.** The network that trained longer has, with 1–2 cards in the deck, R² 0.61 and 87% (ceiling 0.67 and 86%; positions and players differ, so the comparison is rough). The network has already learned the set of winning endgames, and an explicit table of groups would add little.
- **The farther from the end of the deck, the worse the prediction.** This is partly natural: many unknown cards lie ahead. But with training the prediction improves at all distances: 10 → 23 minutes of `b-long`, 10 → 120 minutes of `n-long`. So the main path is to train longer. `n-long` predicts well but plays badly: it trained with the network's endgame, so its values are about a different endgame.
- For a long run with the solver there are now `--retry-solve` and bot5. Expectedly the pool will stop being the bottleneck, and the speed on `teremok` will be limited by the network and training.

Logs: `results/2026-12-14-pool-cut.txt`, `results/2026-12-14-calibration.txt`.

### The network drifts after ~30M positions (2026-12-14)

Two runs on `teremok` with the solver in the endgame, bot5 and `--retry-solve`. Speed: ~55k decisions/s, 3 times faster than `b-long`.
- `s5-long` — opponents `net:48,bot1:1,bot5:1`, stopped at minute 76;
- `m8-long` — `net:8,bot1:1,bot5:1` (20% of games against bots), ~35k decisions/s, stopped at minute 49.

| | 10 min | 20 min | 30 min | 40+ min |
|---|---|---|---|---|
| `s5-long`, against bot1 / bot4 | 20.0% / 56.2% | 27.2% / 62.1% | 26.1% / 60.2% | 27–29% / 63–66% |
| `m8-long`, against bot1 / bot4 | **15.7% ± 2.2 / 52.0% ± 6.1** | 19.4% / 56.6% | 23.7% / 64.5% | 28.5% / 64.1% |

Both runs, like `n-long`, played best at 20–35M positions and worse after that. The training loss kept falling meanwhile. More games against bots does not help: in `m8-long` the network is worse even in its own training games against bot1 (17% → 28%). **The best network to date is `m8-long` at minute 10 (`step20126.pt`):** against bot1 it is at bot4's level (bot4 against bot1: 14.2%), against bot4 — 52% ± 6.

**Move choice with 1–2 cards in the deck does not drift** (`durak_train.choice`): the network picks the solver's best move in 74–78% of positions at every step; a random move would be best in ~49%.

**Mid-game style drifts** (`durak_train.style`, 2048 games against bot1):

| `m8-long` | Durak | Takes though it could defend | Beats with a trump though it could with a non-trump | Leads a trump with deck > 12 |
|---|---|---|---|---|
| step 20k | 16.2% | 16.1% | 2.0% | 0.1% |
| step 61k | 26.2% | 18.3% | 8.6% | 10.8% |
| step 99k | 29.1% | 31.1% | 8.8% | 8.0% |

In `s5-long` by the end the network takes in 37% of defences instead of 15%. The early and late networks choose different moves in about half of positions. The network starts giving away trumps early, and then takes.

Hypothesis: moves the network almost never makes (a trump with a full deck) are learned only from the 1% of random moves. Their value drifts upward, and the network starts playing them. To check: `--epsilon 0.05` and `--lr 1e-4`.

Logs and measurements: `results/2026-12-14-teremok-drift/`.

### Exact bench and re-evaluation of checkpoints (2026-12-14)

What changed in the bench (branch `d2`):

- **Deals come from their own generator.** Previously deals, the network's seat and the random guesses of bot3 and bot4 were drawn from one slot generator, and from the second game of a slot on, the layouts depended on the moves made. Check on the old behaviour: with different network moves, 86 deals out of 125 diverged. Now layouts depend only on `seed`.
- **Mirrored deals** (`mirror`): each deal is played twice with seats swapped; the interval is computed over pairs.
- **`durak_train.evaluate`** by default plays against bot1 and bot5 and compares each network with the first one on the same deals.

Cross-check with the old bench on `m8-long`, step 20126, without mirrored deals:

- against bot1 — 15.7% ± 2.2 on 1024 games, as in the run log (15.72%);
- against bot4 — 51.6% ± 6.1 on 256 games, 51.95% in the log. bot4's guesses now come from another stream, so an exact match is not expected here.

Re-evaluation: 5120 games per opponent per checkpoint (2560 mirrored pairs), the solver plays the endgame for the network, CPU, 6 threads. Tables show the durak rate of the network. "To the first checkpoint" is the difference from the run's first checkpoint on the same deals, in pp.

| `m8-long`, positions | Against bot1 | Against bot5 | To the first checkpoint: bot1 / bot5 |
|---|---|---|---|
| 20.6M (step 20126) | **16.1% ± 1.0** | **52.6% ± 1.3** | — |
| 41.9M | 19.8% ± 1.1 | 56.7% ± 1.3 | +3.7 ± 1.4 / +4.1 ± 1.8 |
| 62.8M | 24.2% ± 1.2 | 62.7% ± 1.3 | +8.0 ± 1.5 / +10.1 ± 1.8 |
| 84.2M | 30.2% ± 1.2 | 68.4% ± 1.2 | +14.0 ± 1.6 / +15.7 ± 1.8 |
| 101.1M (`last.pt`) | 27.8% ± 1.2 | 67.1% ± 1.2 | +11.7 ± 1.6 / +14.5 ± 1.8 |

| `s5-long`, positions | Against bot1 | Against bot5 | To the first checkpoint: bot1 / bot5 |
|---|---|---|---|
| 34.3M | 21.0% ± 1.1 | 54.5% ± 1.3 | — |
| 68.0M | 26.1% ± 1.2 | 63.5% ± 1.3 | +5.2 ± 1.6 / +9.0 ± 1.8 |
| 102.0M | 25.8% ± 1.2 | 61.6% ± 1.3 | +4.8 ± 1.6 / +7.1 ± 1.8 |
| 135.4M | 28.4% ± 1.2 | 63.5% ± 1.3 | +7.5 ± 1.6 / +9.0 ± 1.8 |
| 166.6M | 28.2% ± 1.2 | 65.2% ± 1.3 | +7.3 ± 1.6 / +10.7 ± 1.8 |
| 200.0M | 28.9% ± 1.2 | 65.4% ± 1.3 | +7.9 ± 1.6 / +10.9 ± 1.8 |
| 234.7M | 29.0% ± 1.2 | 63.2% ± 1.3 | +8.0 ± 1.6 / +8.8 ± 1.8 |
| 248.5M (`last.pt`) | 28.7% ± 1.2 | 63.5% ± 1.3 | +7.7 ± 1.7 / +9.0 ± 1.8 |

What we see:

- **Drift is confirmed and is not tied to bot1.** In `m8-long` between 21M and 84M positions the durak rate rose by 14.0 ± 1.6 pp against bot1 and by 15.7 ± 1.8 pp against bot5. It is visible already at 42M: +4.1 ± 1.8 pp against bot5.
- **`s5-long` drops once and then holds.** Between 34M and 68M positions: +9.0 ± 1.8 pp against bot5; after that up to 248M the rate stays between 61.6% and 65.4%.
- **More games against bots is worse.** At ~100M positions `m8-long` is the durak against bot5 in 67.1% ± 1.2 of games, `s5-long` in 61.6% ± 1.3.
- **The target is far off.** The best checkpoint is the durak against bot5 in 52.6% ± 1.3 of games; the original plan's target is at most 30%.

How much mirrored pairs help:

- **The outcomes of the two games of one deal are almost uncorrelated:** correlation from 0 to −0.06 against bot1 and from −0.04 to −0.10 against bot5.
- **The interval of the rate** over pairs is narrower than for the same number of independent games by 0–3% against bot1 and by 2–5% against bot5.
- **The interval of the difference between two networks** on the same deals is narrower than from two separate intervals by 0–2%: the networks diverge in their moves, and the games of one deal go differently.
- **Conclusion:** precision comes from the number of games, not from pairs. For the interval of the difference between two networks against bot5 to be ±1 pp, about 16.5k games per network are needed.

Cost of evaluation on CPU (6 threads): 5120 games — ~18 s against bot1 and ~55 s against bot5.

```sh
cd nn/train && ../.venv/bin/python -m durak_train.evaluate runs/m8-long/step*.pt runs/m8-long/last.pt --vs bot1:20,bot5:20 --threads 6
```

Logs: `results/2026-12-14-mirror-eval/` (`.txt` — output, `.jsonl` — the same numbers with intervals over pairs and for independent games).

### Hybrid: network, last-cards search, solver (2026-12-14)

How the hybrid plays (`Options::late_search`, in evaluation `PATH+late` or `--late-search`):

- **more than two cards in the deck** — the network moves;
- **1–2 cards in the deck** — search over all layouts that cannot be ruled out, as in bot5. If the search gave no move, the network moves;
- **empty deck** — the exact solver, as before.

Measurement on the best network (`m8-long`, step 20126): 16,384 games per opponent per variant, the same deals, mirrored pairs; search budget as in bot5, 200k positions per layout. Durak rate of the bot:

| Opponent | Bare network | Hybrid | Difference on the same deals |
|---|---|---|---|
| bot1 | 16.8% ± 0.6 | 15.8% ± 0.5 | −1.0 ± 0.3 pp |
| bot5 | 52.7% ± 0.7 | **47.4% ± 0.7** | **−5.3 ± 0.4 pp** |

- **The hybrid is stronger than the bare network** against both bots and plays bot5 on equal terms: durak in 47.4% of games, won 46.4%, draws 6.2%.
- **Here shared deals work.** The interval of the difference is ±0.4 pp versus ±1.0 from two separate intervals: the variants play the same while more than two cards are in the deck, and diverge only at the end. When comparing different networks, shared deals gave almost nothing.

How much work the search does (2560 games per row, CPU, 6 threads):

| Opponent | Network decisions with 1–2 cards in the deck, per game | Of them left to the network with search | Search time | 2560 games: without search → with it |
|---|---|---|---|---|
| bot1 | 1.44 | 0.19 (13%) | 24.8 ms | 7 s → 18 s |
| bot5 | 1.66 | 0.33 (20%) | 26.7 ms | 21 s → 31 s |

In 13–20% of such decisions the search gave no move, and the network moved. The cause is the budget of positions per layout (bot5's is 200k): if fewer than half of the layouts are solved within the budget, the search gives up.

**Search budget.** The same network, hybrid with different budgets, 16,384 games per opponent on the same deals. "Left to the network" is decisions with 1–2 cards in the deck per game in which the search gave up.

| Budget of positions per layout | Left to the network: bot5 / bot1 | Search time (bot5) | Durak against bot5 | To the 200k budget | Durak against bot1 | To the 200k budget |
|---|---|---|---|---|---|---|
| 200k, as in bot5 | 0.33 / 0.19 | 31 ms | 47.4% ± 0.7 | — | 15.8% ± 0.5 | — |
| 1M | 0.17 / 0.07 | 92 ms | **46.1% ± 0.7** | −1.3 ± 0.2 pp | 15.7% ± 0.5 | −0.15 ± 0.13 pp |
| 5M | 0.08 / 0.03 | 348 ms | 45.8% ± 0.7 | −1.6 ± 0.2 pp | 15.7% ± 0.5 | −0.15 ± 0.14 pp |

- **A 1M budget gives almost all of the gain** for three times the search time. Five times more again gives only −0.3 pp for four times the time.
- **The hybrid's default budget is now 1M** (`LATE_SEARCH_BUDGET`, flag `--late-budget`). bot5's budget is unchanged: it is the yardstick, we do not touch it.
- **Times in the table are inflated:** the cores were shared with other jobs. On free cores the search with a 200k budget took 27 ms. The longest search was not measured; this must be done before embedding in the web table.

**Conclusion:** the hybrid with a 1M budget is the baseline bot for the next steps. Against bot5 it is the durak in 46.1% ± 0.7 of games and wins 47.8%; relative to the bare network that is −6.6 pp (sum of the two differences on the same deals).

```sh
cd nn/train && ../.venv/bin/python -m durak_train.evaluate runs/m8-long/step20126.pt runs/m8-long/step20126.pt+late --vs bot1:64,bot5:64 --threads 6 --late-budget 200000
```

Logs: `results/2026-12-14-hybrid/` (`late-budget.txt` — budget comparison, `late-search-cost.txt` — search cost on free cores). Times in `m8-long-step20126.txt` are inflated: another job ran on the same cores in parallel.

### Drift: learning rate, random moves, buffer (2026-12-15)

Runs on `teremok`, 55 minutes each, with the `m8-long` settings (`--canonical --shuffle --opponents net:8,bot1:1,bot5:1 --retry-solve`), each with one parameter changed:

- `d2-eps05` — `--epsilon 0.05` instead of 0.01;
- `d2-lr1e4` — `--lr 1e-4` instead of 3e-4;
- `d2-buf2m` — `--buffer 2000000` instead of 200k.

Speed for all: ~35k decisions/s, about 2M positions per minute. Checkpoints evaluated locally: 5120 games per opponent, the same deals for all. The interval of each rate is ±1.3 pp against bot5 and ±0.9–1.2 against bot1.

Durak rate against bot5 over training:

| Run | ~20M | ~42M | ~63M | ~85M | ~105M | Last checkpoint | First → last, on the same deals |
|---|---|---|---|---|---|---|---|
| `m8-long` (unchanged) | 52.6% | 56.7% | 62.7% | 68.4% | 67.1% | 67.1% (101M) | +14.5 ± 1.8 pp |
| `d2-eps05` | 53.5% | 54.8% | 61.3% | 63.2% | 63.7% | 63.5% (116M) | +10.0 ± 1.8 pp |
| `d2-lr1e4` | 49.9% | 46.5% | 46.5% | 45.7% | 44.9% | **43.6%** (112.5M) | **−6.3 ± 1.8 pp** |
| `d2-buf2m` | 49.0% | 46.6% | 46.5% | 47.6% | 47.7% | 49.4% (110M) | +0.4 ± 1.8 pp |

Against bot1:

| Run | ~20M | ~42M | ~63M | ~85M | ~105M | Last checkpoint | First → last, on the same deals |
|---|---|---|---|---|---|---|---|
| `m8-long` (unchanged) | 16.1% | 19.8% | 24.2% | 30.2% | 27.8% | 27.8% | +11.7 ± 1.6 pp |
| `d2-eps05` | 17.1% | 19.0% | 25.3% | 24.8% | 25.5% | 27.5% | +10.4 ± 1.6 pp |
| `d2-lr1e4` | 16.7% | 14.1% | 14.6% | 12.6% | 12.4% | **11.5%** | **−5.1 ± 1.3 pp** |
| `d2-buf2m` | 13.8% | 13.0% | 12.7% | 14.4% | 15.1% | 15.5% | +1.8 ± 1.3 pp |

Style (`durak_train.style`, 2048 games against bot1), at the start / middle / end of the run:

| Run | Takes though it could defend | Beats with a trump though it could with a non-trump | Leads a trump |
|---|---|---|---|
| `m8-long` | 16.0% / 18.2% / 31.1% | 2.0% / 8.6% / 8.8% | 0.4% / 4.6% / 3.9% |
| `d2-eps05` | 10.6% / 22.6% / 30.9% | 3.1% / 9.0% / 8.6% | 1.2% / 4.4% / 3.0% |
| `d2-lr1e4` | 19.3% / 23.9% / 20.8% | 1.3% / 2.0% / 2.3% | 0.3% / 0.3% / 0.2% |
| `d2-buf2m` | 17.2% / 21.4% / 22.5% | 1.5% / 3.0% / 4.0% | 0.4% / 0.4% / 1.0% |

**New best network: `d2-lr1e4` at minute 55 (`step109870.pt`).** 16,384 games per opponent, hybrid with a 1M search budget:

| Bot | Durak against bot1 | Durak against bot5 | Won against bot5 |
|---|---|---|---|
| Previous best: hybrid on `m8-long`, step 20126 | 15.7% ± 0.5 | 46.1% ± 0.7 | 47.8% |
| `d2-lr1e4`, bare network | 11.7% ± 0.5 | 44.0% ± 0.7 | 50.2% |
| `d2-lr1e4`, hybrid | 11.1% ± 0.5 | **39.2% ± 0.7** | 55.3% |

New hybrid versus the previous one on the same deals: −6.9 ± 1.0 pp against bot5 and −4.6 ± 0.7 pp against bot1.

What we see:

- **A learning rate of 1e-4 removes drift** over 112M positions: the network does not weaken but grows against both bots, and the style does not change — needless trumps in defence 1–2%, trump leads 0.2–0.3%.
- **More random moves do not remove drift.** With `--epsilon 0.05` the network weakens and changes style the same way as `m8-long`: takes instead of defending, spends trumps. The hypothesis "rare moves are learned only from the 1% of random ones" was not confirmed.
- **Drift in `d2-eps05` is smaller than in `m8-long`** (+10.0 versus +14.5 pp against bot5), but it is a single run, and the spread between runs with identical settings has not been measured.
- **A 2M-position buffer slows drift a lot but does not remove it.** The best checkpoints are at 42–63M positions (46.5% against bot5, 12.7% against bot1). After that the network slides: from 63M to the end +2.9 ± 1.8 pp against bot5 and +2.9 ± 1.3 pp against bot1 on the same deals. Needless trumps in defence rise from 1.5% to 4.0% — the same sign as in `m8-long`, only weaker.
- **My interpretation:** drift is an instability of training itself, not a lack of exploration. What helps is whatever makes network updates gentler: a smaller learning rate and a buffer in which positions live longer.
- **Caveat on the 1e-4 learning rate:** with a three times smaller learning rate, drift might simply set in later. This was checked by continuing the run, see below.

**Continuation of `d2-lr1e4` for another 55 minutes** (`--resume auto`, up to 220M positions). 5120 games per opponent; difference from the checkpoint at 112.5M (minute 55) on the same deals:

| Positions | Against bot1 | Against bot5 | To the checkpoint at 112.5M: bot1 / bot5 |
|---|---|---|---|
| 112.5M (before the stop) | **11.5% ± 0.9** | **43.6% ± 1.3** | — |
| 133.2M | 13.8% ± 0.9 | 46.5% ± 1.3 | +2.3 ± 1.2 / +2.9 ± 1.8 |
| 154.1M | 14.5% ± 0.9 | 47.7% ± 1.3 | +2.9 ± 1.2 / +4.1 ± 1.8 |
| 174.3M | 13.6% ± 0.9 | 45.6% ± 1.3 | +2.1 ± 1.2 / +2.1 ± 1.8 |
| 194.0M | 12.9% ± 0.9 | 44.3% ± 1.3 | +1.4 ± 1.2 / +0.7 ± 1.8 |
| 214.2M | 13.9% ± 0.9 | 45.7% ± 1.3 | +2.4 ± 1.2 / +2.1 ± 1.8 |
| 220.0M (end) | 13.5% ± 0.9 | 44.6% ± 1.3 | +2.0 ± 1.2 / +1.0 ± 1.8 |

- **No drift like at learning rate 3e-4:** over 220M positions the network never moved more than 4 pp from its best checkpoint, while `m8-long` lost 15 over 100M.
- **No growth in the second hour either.** After resuming the network dipped (+4.1 ± 1.8 pp against bot5 at 154M) and by the end came back almost to its earlier level. Against bot1 at the end it is 2.0 ± 1.2 pp worse than before the stop.
- **Style during the dip shifted** in the same direction as with drift: at 133M the network took instead of defending in 29.6% of cases (20.8% before the stop, 19.6% at the end), needless trumps in defence 3.9% (2.3% and 3.3%).
- **What caused the dip cannot be told from one run.** Resuming starts with an empty buffer and new deals; but it may also be ordinary training fluctuation. The best network remains the checkpoint at minute 55.

Logs: `results/2026-12-14-drift-params/` (`*.txt` and `*.jsonl` — checkpoint evaluations, `*.style.txt` — style, `*.log.jsonl` and `*.gpu.csv` — run logs, `d2-lr1e4-hybrid.txt` — the new best network and the hybrid, `d2-lr1e4-more.txt` — the continuation, `d2-buf2m-slide.txt` — the slide of the buffer run).

### Long run: learning rate 1e-4 and a 2M buffer together (2026-12-15)

Run `d4-lr1e4-buf2m` on `teremok`: the `m8-long` settings plus `--lr 1e-4 --buffer 2000000`, two hours in one piece, no resumes. 249.0M positions, 243,148 steps, about 35k decisions per second.

Checkpoint evaluation: 5120 games per opponent, mirrored deals. Difference from the previous best network (`d2-lr1e4`, 112.5M positions) on the same deals; "−" means durak less often.

| Positions | Against bot1 | Against bot5 | To the previous best: bot1 / bot5 |
|---|---|---|---|
| previous best (`d2-lr1e4`) | 11.5% ± 0.9 | 43.6% ± 1.3 | — |
| 21.5M | 15.5% ± 1.0 | 50.2% ± 1.3 | +4.0 ± 1.3 / +6.6 ± 1.8 |
| 43.7M | 13.4% ± 0.9 | 46.8% ± 1.3 | +1.9 ± 1.2 / +3.2 ± 1.8 |
| 65.8M | 12.9% ± 0.9 | 44.5% ± 1.3 | +1.4 ± 1.2 / +0.9 ± 1.8 |
| 87.9M | 12.4% ± 0.9 | 43.7% ± 1.3 | +0.9 ± 1.2 / +0.1 ± 1.8 |
| 109.5M | 11.8% ± 0.9 | 42.8% ± 1.3 | +0.3 ± 1.2 / −0.8 ± 1.8 |
| 130.8M | 12.4% ± 0.9 | 43.6% ± 1.3 | +0.9 ± 1.2 / +0.0 ± 1.8 |
| 152.3M | 11.7% ± 0.9 | 43.1% ± 1.3 | +0.2 ± 1.2 / −0.5 ± 1.8 |
| 173.4M | 11.6% ± 0.9 | 42.9% ± 1.3 | +0.0 ± 1.2 / −0.8 ± 1.8 |
| 194.5M | 11.4% ± 0.8 | 42.2% ± 1.3 | −0.1 ± 1.2 / −1.4 ± 1.8 |
| 215.5M | 10.4% ± 0.8 | 41.0% ± 1.3 | −1.1 ± 1.2 / −2.6 ± 1.8 |
| 236.5M | 10.6% ± 0.8 | 40.8% ± 1.3 | −0.9 ± 1.2 / −2.9 ± 1.8 |
| 249.0M (end) | **10.6% ± 0.8** | **39.9% ± 1.3** | −0.9 ± 1.2 / **−3.7 ± 1.8** |

Style (against bot1, `durak_train.style`): at 21.5 / 109.5 / 215.5 / 249.0M positions the network takes instead of defending in 26.2 / 20.5 / 19.8 / 23.0% of cases, leads a trump in 0.4 / 0.8 / 0.3 / 0.3%, beats with a trump when it could beat with a plain card in 0.8 / 3.2 / 3.9 / 3.3%.

The last checkpoint on 16,384 games per opponent, alone and as a hybrid (with 1–2 cards in the deck — search, 1M-position budget):

| Bot | Against bot1 | Against bot5 | Wins against bot5 |
|---|---|---|---|
| network `d4-lr1e4-buf2m` | 10.7% ± 0.5 | 40.0% ± 0.7 | 54.6% |
| hybrid on it | 10.5% ± 0.5 | **36.3% ± 0.7** | 58.5% |
| difference on the same deals | −0.2 ± 0.3 | −3.7 ± 0.3 | |

**Conclusions:**
- **No drift; the network grows for the whole two hours.** From 110M to 249M positions the durak rate against bot5 fell from 42.8% to 39.9%. The run with only the 1e-4 learning rate did not grow after 112M; the one with only the buffer slid.
- **New best network: `runs/d4-lr1e4-buf2m/last.pt`:** against bot5 it is the durak 3.7 ± 1.8 pp less often than the previous best; against bot1 the difference is within the noise (−0.9 ± 1.2). Without any search it plays against bot5 like the previous hybrid (39.2% ± 0.7), and the hybrid on it gets 36.3% ± 0.7.
- **Growth is slow:** about 1 pp against bot5 per 50M positions in the second half of the run, and it had not stopped at the last checkpoint. If it did not slow down, about 480M positions would remain to the 30% target, i.e. 4 hours of compute. This is an estimate from one run, and growth usually slows down.
- **Which of the two helped — the combination or the absence of resumes — is not separated:** there is one run, no repeats with another seed.

Logs: `results/2026-12-15-long-run/` (`d4-lr1e4-buf2m.txt` — checkpoint evaluation, `-hybrid.txt` — last checkpoint and the hybrid, `.style.txt` — style, `.log.jsonl` and `.gpu.csv` — run log).

### Mid-game search: rollouts (2026-12-15)

**How it works.** While the deck still has cards, the network's move is chosen like this:
1. take its best moves (4 by default);
2. the hidden cards — the opponent's hand and the order of the deck — are dealt several times (16 by default), the same for all moves;
3. in each deal each move is tried, and the bout is played out: the network moves for both sides, each side sees only its own cards;
4. a rollout ends at the player's own first move in the next bout, where the network evaluates the position; if the deck has run out, the exact solver does;
5. the move with the best mean over the deals is played. With a threshold `z`, the network's move is replaced only if another one is better by `z` standard errors of the difference (the difference is computed pairwise over the deals).

Code: `nn/core/src/search.rs`, `nn/train/durak_train/search.py`; measurement — `evaluate.py PATH+search[:deals=16,top=4,bouts=1,z=1,guess=1]`.

**Two flaws in the scheme, found by measurements.** Neither caused crashes, only bad play:
- **Leaf on the opponent's move.** At first a rollout stopped at the start of the next bout, whoever was to move. If the opponent was to move, the network evaluated the position through his eyes, and he does not know the player's hand: a position evaluated at +0.73 after such a leaf was worth +0.09. The search preferred moves after which it would move again (leading with an ace instead of a six), and on 512 games against bot5 it was the durak in 63.1% versus 40.4% without search (+22.7 ± 6.1 pp). Now the leaf is always the player's own move.
- **Uniform deal of the hidden cards.** It ignores how the opponent has played and gives him a weaker hand than the real one. The measurement and the fix are below.

**How much the rollouts lie.** The network plays itself; for its move, the rollout evaluation (32 deals, one bout) is compared with the same evaluation on the real layout, 10,080 decisions:

| Cards in deck | Uniform deal | Deal by the network's guess |
|---|---|---|
| all decisions | +0.032 ± 0.004 | +0.000 ± 0.004 |
| 19–24 | +0.010 ± 0.005 | +0.003 ± 0.005 |
| 13–18 | +0.017 ± 0.006 | −0.002 ± 0.006 |
| 7–12 | +0.041 ± 0.008 | −0.004 ± 0.008 |
| 3–6 | +0.105 ± 0.022 | +0.006 ± 0.020 |
| 1–2 | +0.079 ± 0.050 | +0.010 ± 0.048 |

The scale runs from −1 (durak) to +1 (win); "+" means the rollouts promise more than comes out on the real cards. On the real layout the rollouts match the network's own evaluation (+0.002 ± 0.004), so the mechanics are right, and the overestimate comes from the deal.

**Hand guess.** `durak_train.guess` trains a second "head" on top of a finished network: from the position and the move history, the chance that each unseen card is in the opponent's hand. The rest of the network is frozen and plays move for move as before (checked on 2560 games: difference 0.0). For `d2-lr1e4` (12 minutes on CPU, 2.5M positions) the loss is 0.489 nats per card versus 0.532 when only the number of hidden cards is known; for `d4-lr1e4-buf2m` (10 minutes on GPU, 14.5M positions) — 0.479 versus 0.532. Hidden cards are dealt by these chances (`+search:guess=1`).

**Play with search, previous best network** (`d2-lr1e4`, 112.5M positions). 2560 games against bot5 each on the same deals, 16 deals, 4 candidate moves, one bout:

| Variant | Durak against bot5 | Versus the network without search |
|---|---|---|
| network without search | 44.1% ± 1.9 | — |
| search, uniform deal, no threshold | 37.1% ± 1.8 | −7.0 ± 2.5 |
| same with threshold 1 | 33.7% ± 1.7 | −10.5 ± 2.4 |
| deal by guess, no threshold | 36.6% ± 1.8 | −7.5 ± 2.5 |
| deal by guess, threshold 1 | 35.4% ± 1.8 | −8.8 ± 2.4 |
| search shown the opponent's real cards (for comparison only) | 23.9% ± 1.6 | −20.3 ± 2.4 |

Against bot1 (2560 games): without search 12.1% ± 1.3, with search (threshold 1) 12.7% ± 1.3, difference +0.6 ± 1.7; with the guess 12.8%, +0.7 ± 1.7.

**Play with search, new best network** (`d4-lr1e4-buf2m`, 249M positions), against bot5, 4 candidate moves, one bout. Measurements on the `teremok` GPU (8192 and 4096 games) and locally (2560). The difference in the last column is against the network without search on the deals of the same measurement: on 8192 games it got 38.9% ± 1.0, on 4096 — 39.6% ± 1.4, on 2560 — 38.6% ± 1.8:

| Variant | Games | Durak against bot5 | Versus the network without search |
|---|---|---|---|
| network without search | 8192 | 38.9% ± 1.0 | — |
| 16 deals, uniform, threshold 1 | 8192 | 32.5% ± 1.0 | −6.3 ± 1.3 |
| 16 deals, by guess, threshold 1 | 8192 | 33.3% ± 1.0 | −5.5 ± 1.3 |
| 16 deals, by guess, threshold 2 | 8192 | 32.8% ± 1.0 | −6.1 ± 1.2 |
| 16 deals, uniform, threshold 2 | 2560 | 33.9% ± 1.7 | −4.7 ± 2.2 |
| 16 deals, uniform, threshold 3 | 2560 | 34.9% ± 1.8 | −3.7 ± 1.8 |
| **64 deals, by guess, threshold 1** | 4096 | **31.3% ± 1.3** | **−8.3 ± 1.8** |
| 16 deals, uniform, threshold 1, 8 candidates | 2560 | 32.1% ± 1.7 | −6.5 ± 2.3 |
| 16 deals, uniform, threshold 1, two-bout rollout | 2560 | 35.2% ± 1.8 | −3.4 ± 2.4 |

**The combination: network, search, last-cards search, solver.** New best network, 8192 games per opponent on the same deals (`teremok` GPU); in parentheses — the difference against the network without search:

| Bot | Against bot1 | Against bot5 | Wins against bot5 |
|---|---|---|---|
| network | 10.5% ± 0.7 | 38.9% ± 1.0 | 55.2% |
| + last-cards search with 1–2 cards in the deck | 10.0% ± 0.6 (−0.5 ± 0.4) | 35.3% ± 1.0 (−3.6 ± 0.5) | 59.4% |
| + search: 16 deals, uniform, threshold 1 | 10.1% ± 0.6 (−0.4 ± 0.9) | 31.8% ± 1.0 (−7.0 ± 1.3) | 63.6% |
| + search: 64 deals, by guess, threshold 1 | not measured | **30.7% ± 0.9 (−8.2 ± 1.3)** | 64.7% |

**Cost.** Per decision the network evaluates about 150 positions with 16 deals and about 600 with 64. One move on CPU (one game, 4 threads): 54 ms with 16 deals, about 105 ms with 64, 234 ms with 256 deals and 8 candidates (worst move — 0.76 s). A measurement costs more: 8192 games with search on an RTX 3090 take about 15 minutes with 16 deals and about an hour with 64; locally 2560 games take 15–25 minutes.

**Conclusions:**
- **Search works against bot5.** On its own it takes off about 6 pp (16 deals) and about 8 pp (64 deals); on top of the last-cards search — another 3.5 pp with 16 deals and 4.6 with 64. The best combination (64 deals, guess) — 30.7% ± 0.9 with a target of at most 30%: the target is within the measurement noise, but not reached.
- **Against bot1 search gives nothing:** ±1 pp on both networks. In the rollouts the network itself moves for the opponent, and bot1 plays differently.
- **More deals seem to be needed; the rest can be left alone.** 64 deals versus 16: without the last-cards search −8.3 ± 1.8 versus −5.5 ± 1.3 pp, with it −8.2 ± 1.3 versus −7.0 ± 1.3. Both differences point the same way, but the first is at the edge of the noise and the second inside it; these variants were not compared deal by deal (the measurement records hold only totals). Eight candidates instead of four add nothing (−6.5 ± 2.3 versus −6.3 ± 1.3); a two-bout rollout is no better than a one-bout one (−3.4 ± 2.4) and twice as expensive.
- **The threshold is needed.** Without it the search changes the network's move in 36% of decisions, with threshold 1 — in 22–24%, and plays better (on the previous network 33.7% versus 37.1%). Thresholds 1 and 2 are indistinguishable, threshold 3 is worse. Threshold 1 is the default.
- **The hand guess removes the overestimate, but does not affect play with 16 deals:** −5.5 ± 1.3 versus −6.3 ± 1.3 pp without it. The guess itself is weak (0.48 nats per card versus 0.53): the head was trained on a frozen network.
- **The main reserve is knowing the opponent's hand.** With the real cards the same search takes off 20 pp, with a uniform deal — 7–10. How much of this gap can be taken honestly is unknown.

**Not done:**
- a guess trained together with the network (`dmc.py --guess`), and weighting deals by the moves the opponent has made;
- search with 256 deals: a move fits in a second, but a measurement on 8k games would take about 4 hours of GPU;
- repeats with other deal seeds in the rollouts;
- the local measurements against bot5 on the previous network were made before fixing a rare case (the deck has run out, but the solver did not fit in its budget — the leaf could fall on the opponent's move); the measurements on the new network — after.

Logs: `results/2026-12-15-rollouts/` (`d2-lr1e4-z.txt`, `d2-lr1e4-guess.txt`, `d2-lr1e4-bot1.txt` — previous network; `d4-gpu-a.txt`, `d4-gpu-b.txt`, `d4-gpu-c.txt`, `d4-gpu-d.txt` — new network on GPU; `d4-local.txt`, `d4-local-depth.txt` — new network locally; `deals-even-guess-real.txt` — overestimate; `d2-lr1e4-guess-head.txt`, `d4-guess-head.txt` — guess training; `latency-cpu.txt` — move time).

### Eight-hour run with a hand guess (2026-12-15)

Run `d4-guess-8h` on `teremok`: the settings of `d4-lr1e4-buf2m` plus `--guess 0.5` — a second head of the network learns to guess the opponent's hand together with the rest of the network. Eight hours in one piece, 916.7M positions, 895,239 steps, 33–35k decisions per second. Two questions: does the network keep growing past 249M positions, and does a guess trained together with the network help the search.

**Checkpoints.** 5120 games per opponent, mirrored deals. The difference is against the previous best network on the same deals; "−" means the durak less often.

| Positions | Against bot1 | Against bot5 | Versus the previous best: bot1 / bot5 |
|---|---|---|---|
| previous best (`d4-lr1e4-buf2m`, 249M) | 10.6% ± 0.8 | 39.9% ± 1.3 | — |
| 105M | 13.5% ± 0.9 | 43.4% ± 1.3 | +2.9 ± 1.2 / +3.4 ± 1.8 |
| 206M | 12.6% ± 0.9 | 41.3% ± 1.3 | +2.0 ± 1.2 / +1.4 ± 1.8 |
| 306M | 12.3% ± 0.9 | 39.9% ± 1.3 | +1.7 ± 1.1 / 0.0 ± 1.7 |
| 404M | 10.2% ± 0.8 | 41.9% ± 1.3 | −0.4 ± 1.1 / +2.0 ± 1.8 |
| 501M | 11.2% ± 0.9 | 39.8% ± 1.3 | +0.6 ± 1.2 / −0.1 ± 1.8 |
| 600M | 11.3% ± 0.9 | 41.0% ± 1.3 | +0.7 ± 1.2 / +1.1 ± 1.8 |
| 698M | 10.3% ± 0.8 | 39.8% ± 1.3 | −0.3 ± 1.1 / −0.2 ± 1.8 |
| 798M | 9.6% ± 0.8 | 39.4% ± 1.3 | −1.1 ± 1.1 / −0.6 ± 1.8 |
| 856M | 10.6% ± 0.8 | 38.6% ± 1.3 | 0.0 ± 1.1 / −1.3 ± 1.8 |
| 915M | 10.3% ± 0.8 | 40.5% ± 1.3 | −0.3 ± 1.1 / +0.6 ± 1.8 |
| 917M | 10.2% ± 0.8 | 41.3% ± 1.3 | −0.4 ± 1.1 / +1.4 ± 1.8 |

The evaluations within the run (46 points of 2560 games) say the same: means over five points against bot5 — 40.6% at 226–306M positions and 38.9% at 818–895M. In the training games against bot5 (with 1% random moves, about 44k games per mark) the network is the durak in 42.0% at 300M positions and in 40.2% at 900M.

**Training losses.** The move-value loss falls through the whole run: 0.76 at 20M positions, 0.71 at 250M, 0.69 at 300M, 0.62 at 500M, 0.60 at 900M. The fastest fall is between 300 and 500M positions, when strength was no longer growing. The guess loss has stood at 0.46 nats per unseen card since 200M positions.

**Style** (`durak_train.style`, against bot1):

| Positions | Takes when it could defend | Leads with a trump | Extra trumps in defence |
|---|---|---|---|
| 246M | 22.7% | 0.9% | 4.1% |
| 501M | 28.1% | 0.7% | 4.5% |
| 759M | 21.6% | 0.7% | 3.8% |
| 917M | 22.9% | 1.5% | 4.9% |

`d4-lr1e4-buf2m` had 3.2–3.9% extra trumps in defence.

**A guess trained together with the network.** Loss — 0.461 nats per card; the head trained on top of the finished network `d4-lr1e4-buf2m` had 0.479, no guess (only the number of cards known) — 0.532. How far the rollout evaluations diverge from the real layout (self-play, 32 deals, about 10k decisions; "+" means the rollouts promise more):

| Network | Uniform deal | Deal by guess |
|---|---|---|
| `d4-lr1e4-buf2m`, head trained on top | +0.043 ± 0.005 | +0.001 ± 0.004 |
| `d4-guess-8h`, last point | +0.044 ± 0.005 | +0.005 ± 0.004 |

**Search on the new network, GPU.** 8192 games against bot5, the same deals as in the measurements of the previous network (section "Mid-game search: rollouts"):

| Bot | `d4-lr1e4-buf2m` | `d4-guess-8h`, last point |
|---|---|---|
| network | 38.9% ± 1.0 | 39.6% ± 1.0 |
| + last-cards search with 1–2 cards in the deck | 35.3% ± 1.0 | 35.7% ± 1.0 |
| + search: 16 deals, uniform, threshold 1 | 31.8% ± 1.0 | 34.4% ± 1.0 |
| + search: 64 deals, by guess, threshold 1 | 30.7% ± 0.9 | 34.7% ± 1.0 |

The networks themselves do not differ on these deals: +0.8 ± 1.4 pp.

**Search on the new network, locally.** 2560 games against bot5 each on the same deals, 16 deals, threshold 1, no last-cards search; in parentheses — the difference against the same network without search. In the last row the search sees the real layout instead of deals (one rollout per move, no threshold) — this is a ceiling, not honest play:

| Variant | `d4-lr1e4-buf2m` | `d4-guess-8h`, 246M | `d4-guess-8h`, last point |
|---|---|---|---|
| network | 38.6% ± 1.8 | 41.5% ± 1.8 | 41.5% ± 1.8 |
| search, uniform deal | 32.3% (−6.3 ± 2.3) | 33.3% (−8.2 ± 2.3) | 35.1% (−6.4 ± 2.4) |
| search, deal by guess | not measured | 32.9% (−8.7 ± 2.3) | 37.0% (−4.5 ± 2.4) |
| search shown the opponent's real cards | 22.3% (−16.3 ± 2.3) | not measured | 27.3% (−14.2 ± 2.5) |

With the last-cards search on the last point: 37.4% ± 1.8 without search and 34.0% ± 1.8 with search (−7.5 ± 2.4 versus the network); `d4-lr1e4-buf2m` on the same deals — 34.3% and 31.7% (−6.9 ± 2.3).

**Conclusions:**
- **No drift even at 917M positions.** The settings `--lr 1e-4 --buffer 2000000` hold the network through the whole run, the style does not change.
- **But there is almost no growth after ~300M positions either.** No point is better than the previous best network beyond the noise. By the training games and the in-run evaluations the network gained about 1–2 pp against bot5 over 600M positions. Training length alone does not lift this scheme above ~40% against bot5.
- **The move-value loss fell, strength did not.** The network predicts the outcome of its own games ever more precisely, but does not play better against bot5. Why was not investigated.
- **A guess trained together with the network is more accurate than one trained on top, but does not help the search.** In self-play it removes the overestimate just like the trained-on-top one. In play against bot5 at the 246M point the search with it is no worse than without it, and at the last point it is worse: −4.5 versus −6.4 pp locally, and the combination with 64 deals by guess on GPU (34.7%) is no better than the combination with 16 uniform deals (34.4%). The differences are at the edge of the noise, the cause is unknown.
- **Plain search gives the new network as much as the previous one:** −6.4 ± 2.4 and −6.3 ± 2.3 pp. The ceiling with the opponent's real cards is also close: −14.2 ± 2.5 and −16.3 ± 2.3.
- **The best bot is unchanged:** `d4-lr1e4-buf2m` with search (64 deals by guess) and the last-cards search, 30.7% ± 0.9 against bot5. The combination on the last point of the new run is worse by 2.6–4.0 pp.

**Not done:**
- a repeat with another seed and a run of the same length without `--guess`: the effect of the guess on the network itself is not separated from the run length;
- the combination with search on intermediate points on 8192 games: local measurements on 2560 games tell apart only large differences;
- the cause of the falling move-value loss at unchanged strength.

Logs: `results/2026-12-15-guess-8h/` (`points.txt` — checkpoints; `d4-guess-8h.train.txt`, `d4-guess-8h.log.jsonl`, `d4-guess-8h.gpu.csv` — run log; `d4-guess-8h.style.txt` — style; `deals-even-guess-real.txt` — overestimate; `search-gpu.txt` — search on GPU; `search-local-last.txt`, `search-local-246m.txt`, `peek-new.txt`, `peek-prev.txt` — search locally).

### The bot without Python: network and search in Rust (2026-12-16)

The bot must eventually run in the browser, and there is neither PyTorch nor Python there. The first step is to remove them from play: compute the network in Rust and assemble the whole "position → move" chain there too. Everything here is native; the WebAssembly build and the browser measurement are the next steps.

**What was done:**
- **Export** (`durak_train.export`): the network weights in one file (5.1 MB, `float32`) and a file of check decisions with PyTorch's answers.
- **Network computation** (`nn/core/src/net.rs`): plain loops over `f32`, no libraries. Identical histories in a batch go through the LSTM once, the padding steps of a short history are precomputed, the move and history-entry embeddings are pre-multiplied by the first weights, layers after ReLU skip zeros.
- **Bot** (`nn/core/src/netbot.rs`): one call `NetBot::choose(game, history, seed)`. With an empty deck — bot4's exact endgame, with 1–2 cards — bot5's last-cards search, otherwise the network or rollouts of its best moves. The order and the move-choice rule are the same as in `play.py` and `search.py`.
- **Bench** (`cargo run --release --example netbot`): plays the bot against bot1 and bot5 on the same deals as `evaluate` and measures the time of each move.

The network is the same everywhere — the best one, `d4-lr1e4-buf2m/last.guess.pt`.

**Network: Rust versus PyTorch.** 2000 decisions (8464 moves) from games of the network against itself and against bot5, from the first move to the endgame:

| | Largest difference | Mean difference |
|---|---|---|
| move value | 1.5e-6 | 1.1e-7 |
| guess of an opponent's card (logit) | 1.3e-5 | 7e-7 |

The best move matched in all 2000 decisions. The median gap between the best move and the second is 0.05; they are closer than 1e-4 in 5 decisions.

**Play: Rust versus Python on CPU.** The same deals, seats and seeds; the outcome of each game is compared:

| Variant | Opponent | Games | Outcome matched |
|---|---|---|---|
| network | bot5 | 1024 | 1024 |
| network | bot1 | 1024 | 1024 |
| network and last-cards search | bot5 | 1024 | 1024 |
| search (16 deals) and last-cards search | bot5 | 512 | 512 |
| search (16 deals) | bot1 | 256 | 256 |
| search by guess (64 deals) and last-cards search | bot5 | 256 | 256 |

**The same 8192 games that were measured on GPU** (`results/2026-12-15-rollouts/d4-gpu-*`). The last column — in how many games the network was the durak:

| Variant | Opponent | Rust | GPU | Durak: Rust and GPU |
|---|---|---|---|---|
| network | bot5 | 38.8% ± 1.0 | 38.9% ± 1.0 | 3180 and 3183 |
| network | bot1 | 10.5% ± 0.7 | 10.5% ± 0.7 | 863 and 862 |
| network and last-cards search | bot5 | 35.3% ± 1.0 | 35.3% ± 1.0 | 2888 and 2889 |
| network and last-cards search | bot1 | 10.0% ± 0.6 | 10.0% ± 0.6 | 818 and 817 |
| search (16 deals) and last-cards search | bot5 | 31.8% ± 1.0 | 31.8% ± 1.0 | 2604 and 2607 |
| search (16 deals) and last-cards search | bot1 | 10.1% ± 0.6 | 10.1% ± 0.6 | 828 and 830 |
| search by guess (64 deals) and last-cards search | bot5 | 30.8% ± 1.0 | 30.7% ± 0.9 | 2521 and 2512 |

With PyTorch on CPU the outcomes match fully; with the GPU they differ in a handful of games: there the network is computed with different rounding. The bench on eight laptop threads goes through these 8192 games with search in 11 minutes with 16 deals and in 30 minutes with 64; on the `teremok` GPU it was 20 and 56 minutes.

**Move time.** Apple M4 Pro, native arm64 build in the container. The same 8192 games against bot5 for each variant; each move is computed in one thread, 8 games run at once. In a sample of 256 games strictly in one thread the medians are 15–25% lower (network move 0.13 ms, search 10 ms with 16 deals and 34 ms with 64). Times in milliseconds:

| Bot move | Per game | Median | 95% | 99% | Longest |
|---|---|---|---|---|---|
| network without search | 19–21 | 0.15 | 0.24 | 0.28 | 4 |
| search, 16 deals | 18.7 | 13 | 34 | 251 | 1544 |
| — 7 or more cards in the deck | 15.1 | 13 | 28 | 41 | 107 |
| — 3–6 cards in the deck | 3.6 | 17 | 266 | 693 | 1544 |
| search by guess, 64 deals | 18.8 | 44 | 107 | 863 | 7913 |
| — 7 or more cards in the deck | 15.2 | 43 | 90 | 129 | 336 |
| — 3–6 cards in the deck | 3.6 | 52 | 909 | 2792 | 7913 |
| last-cards search with 1–2 cards, gave a move | 1.6 | 12–14 | 170–176 | 340–360 | 659 |
| last-cards search gave no move, then network | 0.26 | 138 | 594 | 670 | 701 |
| last-cards search gave no move, then search (16 deals) | 0.26 | 207 | 1267 | 1815 | 2481 |
| last-cards search gave no move, then search (64 deals) | 0.29 | 239 | 4197 | 6030 | 7955 |
| solver move in the endgame | — | 0.01–0.06 | 0.5–30 | 4–32 | 46 |

The bot makes solver moves in the endgame when the endgame is played out move by move: against bot1, and where the budget was not enough to solve it in one go.

**Conclusions:**
- **The Rust network computation is correct:** values match PyTorch to the sixth digit, the outcomes of 4096 games on CPU — fully, the GPU figures on 8192 games are reproduced to within a few games.
- **The network is cheap for the browser.** A decision costs about 0.1 ms, a move with search — 10–13 ms with 16 deals and 34–44 ms with 64. The estimate before the measurement — a billion multiplications per move with search, at the 300 ms limit — turned out tens of times too high; which of the computation tricks gave how much was not investigated.
- **Long moves come not from the network but from the exact solver.** While the deck has 7 or more cards, the longest move with search is 0.1 s with 16 deals and 0.3 s with 64. With 3–6 cards the rollouts reach an empty deck, and each (64 or 256 per move) is solved exactly with a budget of 300k positions, up to 30–50 ms per rollout: hence 1.5 and 7.9 s. The last-cards search with 1–2 cards and a budget of 1M positions per layout gives no move in 14% of cases; the time is spent, and the move is chosen by the network or the search: up to 2.5 s with 16 deals and up to 8 s with 64.
- **Measurements with search no longer need a GPU.** The Rust bench repeats them on the laptop faster than `evaluate` on `teremok`.

**Not done:**
- the WebAssembly build and move time in the browser and on a phone; the native figures are a lower bound;
- budgets that would remove long moves (solver in rollouts, last-cards search, a time limit per move): how they change strength was not measured;
- the three-outcome network was checked against PyTorch only on random weights: no trained network of that kind exists.

Logs: `results/2026-12-16-rust-bot/` (`net-vs-pytorch.txt` — network check; `games-vs-python.txt` — outcome check against Python; `same-deals.txt`, `same-deals.jsonl` — 8192 games and move time; `time-1thread.txt`, `time-1thread.jsonl` — 256 games strictly in one thread, in the first part the endgame is played out move by move).

### Trial: training on search results (2026-12-16)

Search at play time takes off 6–8 pp against bot5 on any network, while training on game outcomes has hit a wall at ~40%. The trial's question: does the network grow if it is also trained on the search's evaluations.

**How it works** (`dmc.py --search-time 0.5 --search guess=1`):
- Half of the cycle time training spends on search: it takes up to 256 pending decisions and in each tries the network's four best moves in 16 deals by the hand guess.
- Each tried move becomes a training row: its value is fitted not to the game outcome but to the mean over the deals.
- 256 such rows are added to the 1024 ordinary rows of a batch, each with weight `--search-weight`.
- The games themselves run as without search.

**Three 2-hour runs** on the `teremok` GPU. All continue the best network (`d4-lr1e4-buf2m/last.guess.pt`, 249M positions) with its own settings: `--lr 1e-4 --buffer 2000000 --guess 0.5`, opponents `net:8,bot1:1,bot5:1`.

| Run | Search | Positions in 2 hours | Decisions with search |
|---|---|---|---|
| `d6-search-w8` | row weight 8 | 112M | 707k |
| `d6-control` | none | 225M | — |
| `d6-search-w1` | row weight 1 | 118M | 742k |

The comparison is at equal time, not at an equal number of positions: the runs with search played half as much. The search handled about 100 decisions per second at 150 positions per decision — three times slower than my estimate before the launch. Search rows are few (up to four per decision), so each one went into batches on average at least 10 times, an ordinary one — once.

**Strength without search.** Share of games against bot5 in which the network was the durak. Measured with the Rust bench on the laptop. Each run has five checkpoints: from minute 80 to minute 120 (the final one). Each minute has its own 32,768 games (±0.5 pp), the same for the three runs and for the starting network; the starting network is the same in every column.

| Network | 80 min | 90 | 100 | 110 | 120 | All five (163,840 games) |
|---|---|---|---|---|---|---|
| starting | 39.6 | 40.1 | 39.9 | 39.8 | 39.4 | 39.7% ± 0.2 |
| search, weight 8 | 38.9 | 39.4 | 38.4 | 38.6 | 38.9 | 38.8% ± 0.2 |
| control | 39.1 | 39.6 | 39.5 | 39.7 | 38.8 | 39.3% ± 0.2 |
| search, weight 1 | 39.0 | 38.4 | 38.8 | 38.5 | 38.5 | 38.6% ± 0.2 |

Difference on the same deals, over all five points:

| Comparison | Difference, pp |
|---|---|
| search, weight 8 − control | −0.5 ± 0.3 |
| search, weight 1 − control | −0.7 ± 0.3 |
| search, weight 8 − search, weight 1 | +0.2 ± 0.3 |
| control − starting | −0.4 ± 0.3 |
| search, weight 8 − starting | −0.9 ± 0.3 |
| search, weight 1 − starting | −1.1 ± 0.3 |

On the final networks alone no difference from the control is visible (+0.0 ± 0.7 and −0.4 ± 0.7): the final point of the control run is the best of its five. Against bot1 the final networks on 8192 games: 10.8% (weight 8), 10.1% (control), 9.8% (weight 1) versus 10.5% for the starting one; the differences from the starting one are within ±0.9.

**With search on top of the network.** Final networks, search on 16 deals and the last-cards search, 8192 games against bot5:

| Network | Durak | Search changes the network's move |
|---|---|---|
| starting | 31.8% ± 1.0 | in 21.8% of decisions |
| search, weight 8 | 31.5% ± 1.0 | in 19.5% |
| control | 31.3% ± 1.0 | in 22.4% |
| search, weight 1 | 31.1% ± 1.0 | in 22.2% |

The differences between the networks on the same deals are within ±1.3 pp.

**What the training logs show:**
- **With weight 8 the network moves closer to the search, with weight 1 it does not.** Share of decisions where the search picks another move: 24.9% → 23.7% over two hours with weight 8 and 26.0% → 26.3% with weight 1. Distance between the search's and the network's evaluations: 0.093 → 0.085 and 0.096 → 0.094.
- **Weight 8 knocks the network off at first.** The first three checkpoints of the run — 42.1%, 40.6%, 42.5% against bot5 (2560 games, ±1.8); in the training games over the first 20 minutes — 42.9% ± 0.4 versus 41.6–41.8% for the other two. By minute 40 the run recovers.
- **The training games against bot5 show the same picture as the exact measurement, but larger:** 1.1 pp versus 0.5–0.7. They have 1% random moves and no mirrored deals, but 40–80k games per 20-minute window. Over the last 40 minutes: 39.6% ± 0.3 (weight 8), 40.7% ± 0.2 (control), 39.5% ± 0.3 (weight 1).
- **The loss on game outcomes** falls in the control run (0.71 → 0.66) and stays flat in the runs with search: 0.74 → 0.73 with weight 8 and 0.71 → 0.71 with weight 1. They have half as many positions.

**Conclusions:**
- **Training on search results gives a gain, but a small one.** Over two hours the networks with search are 0.5–0.7 pp better than the control (±0.3) and 0.9–1.1 pp better than the starting one. The control run in the same time and on twice as many positions gave 0.4 ± 0.3.
- **This is a small share of what search gives at play time** (6–8 pp). Search on top of the new networks works as before; the best bot is unchanged.
- **The search-row weight did not affect strength** (+0.2 ± 0.3). With weight 8 the network is closer to the search, but plays worse for the first half hour.
- **The value scale did not drift.** The search's evaluations rest on the network's own evaluations, and this was the main risk; over two hours there is no drift in any run.
- **The starting network on 163,840 games — 39.7% ± 0.2 against bot5.** The earlier 38.8–38.9% ± 1.0 on 8192 games were on the lucky side of the noise.

**Caveats:**
- one run per variant and one seed: the spread between identical runs is not measured, and the ± in the tables is only the spread of the deals in the measurement. Both runs with search are better than the control, but there is only one control;
- two hours is little: in the training games the weight-8 run was still improving towards the end (40.3% → 39.8% → 39.4% over 20-minute windows), the control had stood still since minute 60 (40.5–40.7%);
- the new networks were not measured with search by guess on 64 deals (the best bot);
- search in training was slow (707–742k decisions per run versus 112–118M played); what happens with a larger share of search rows was not checked.

Logs: `results/2026-12-16-search-training/` (`d6-*.train.txt`, `d6-*.log.jsonl`, `d6-*.gpu.csv` — training; `net-vs-pytorch.txt` — check of the final networks against PyTorch; `bare.*` and `search16-late.*` — final networks; `last-40-minutes.*` — five points of each run; `same-deals.txt` and `last-40-minutes-same-deals.txt` — differences on the same deals).

### Exact solver budgets (2026-12-16)

The bot's long moves come from the exact solver (see "The bot without Python: network and search in Rust"). Rollouts with 3–6 cards in the deck run to an empty deck and are solved exactly with a budget of 300k positions per rollout; the last-cards search with 1–2 cards runs with a budget of 1M positions per layout. For the browser these moves have to be shortened. Here we measured how much strength a smaller budget costs.

**How we measured.** The best network (`d4-lr1e4-buf2m/last.guess.net`), the Rust bench, the same 8192 mirrored games against bot5 as in earlier measurements. The base is search on 16 deals with the last-cards search and default budgets. Each setting changes one budget. The difference from the base is computed on the same deals, so its spread is several times smaller than that of the rates themselves (each rate is ± 1.0).

| Setting | Durak | Difference from base, pp | Different outcome, % of games |
|---|---|---|---|
| base: solver 300k, last-cards search 1M | 31.8% | — | — |
| solver in rollout 100k | 31.9% | +0.11 ± 0.12 | 0.3 |
| solver 30k | 31.9% | +0.15 ± 0.17 | 0.7 |
| solver 10k | 32.0% | +0.22 ± 0.27 | 1.9 |
| solver 3k | 32.1% | +0.33 ± 0.33 | 2.9 |
| no solver: the network evaluates the rollout at the empty deck | 32.8% | +0.98 ± 0.43 | 4.8 |
| last-cards search 300k | 32.0% | +0.22 ± 0.17 | 0.8 |
| last-cards search 100k | 32.7% | +0.87 ± 0.30 | 2.3 |
| last-cards search 30k | 32.7% | +0.93 ± 0.31 | 2.8 |
| no last-cards search: search also with 1–2 cards | 32.5% | +0.71 ± 0.31 | 2.6 |

The last-cards search gives no move when even one layout does not fit in the budget: at 1M this is 14% of its calls, at 300k — 19%, at 100k — 32%, at 30k — 53%.

**The best bot** (search by hand guess on 64 deals and last-cards search) with a solver budget of 10k on the same games:

| Setting | Durak | Difference, pp | Different outcome, % of games | Whole measurement |
|---|---|---|---|---|
| solver 300k | 30.8% ± 1.0 | — | — | 29 min |
| solver 10k | 31.0% ± 1.0 | +0.27 ± 0.27 | 1.9 | 19 min |

The base here was replayed by the program after the core was reworked for the browser, and gave the same number of games where the network was the durak as the earlier measurement: 2521 of 8192.

**Move time** at two solver budgets in rollouts, milliseconds. Native build, M4 Pro, 8 games running at once, each move in one thread:

| Bot move | Budget | Median | 95% | 99% | Longest |
|---|---|---|---|---|---|
| search on 16 deals, 3–6 cards in the deck | 300k | 17 | 266 | 693 | 1544 |
| | 10k | 15 | 35 | 52 | 136 |
| last-cards search gave no move, then search on 16 deals | 300k | 207 | 1267 | 1815 | 2481 |
| | 10k | 115 | 641 | 742 | 1026 |
| search by hand guess on 64 deals, 3–6 cards in the deck | 300k | 50 | 881 | 2751 | 7657 |
| | 10k | 50 | 115 | 175 | 378 |
| last-cards search gave no move, then search on 64 deals | 300k | 230 | 4140 | 5893 | 7923 |
| | 10k | 249 | 769 | 849 | 969 |

Other moves do not depend on this budget: search with 7 or more cards in the deck — up to 0.12 s on 16 deals and up to 0.36 s on 64; last-cards search that gave a move — up to 0.7 s.

**Conclusions:**
- **The solver budget in rollouts can be lowered from 300k to 10k positions.** The loss is +0.22 ± 0.27 pp on 16 deals and +0.27 ± 0.27 on 64: each at the edge of the noise, both of the same sign, so it probably exists, but is on the order of a quarter of a point. The longest move with search becomes 11–20 times shorter: 0.14 s instead of 1.5 s on 16 deals and 0.38 s instead of 7.7 s on 64.
- **No solver in rollouts at all is worse:** +0.98 ± 0.43 against the base and +0.76 ± 0.38 against the 10k budget.
- **The last-cards search budget must not be lowered.** The whole last-cards search gives 0.71 ± 0.31 pp here; at 300k, 0.49 ± 0.29 of it remains, and at 100k and 30k the last-cards search is no better than playing without it (+0.16 ± 0.26 and +0.22 ± 0.18 against playing without it).
- **The longest move with budgets of 10k and 1M is about a second natively:** this is a last-cards search that gave no move, plus the search after it. Such a move happens about once in four games; its median is 0.1–0.25 s.

**Caveats:**
- one network, one opponent (bot5), two-player play;
- the times of the other settings on 16 deals are inflated in the log: while they were measured, the machine was busy with builds and checks. The time table uses only measurements on an idle machine; load does not affect durak rates;
- combinations of budgets (for example, solver 10k and last-cards search 300k) and a time limit per move were not measured.

Logs: `results/2026-12-16-solver-limits/` (`sweep16.txt`, `sweep16.jsonl` — nine settings on 16 deals; `guess64.txt`, `guess64.jsonl` — the best bot; `compare.txt` — differences on the same deals).

### The bot in the browser: WebAssembly (2026-12-16)

The same Rust bot is built for WebAssembly and plays in the browser: both on the measurement page and in the game itself from `web/`.

**What was done:**
- **Core** (`nn/core`): the pool of training games and `rayon` are behind the `parallel` build feature (on by default); the three parallel search loops got a sequential variant. The bench game was moved to `duel.rs`, so that the native bench and WebAssembly play the same games.
- **Module** (`nn/wasm`, `wasm-bindgen`, SIMD on): 334 KB plus a 4.9 MB weights file. Built by `nn/wasm/build.sh` into `web/wasm/`.
- **Measurement page** `web/bench.html`: the bot in a Web Worker plays bench games against bot5 and shows the time of each kind of move. For the phone it is served over https by `nn/wasm/serve.py` (why — see below).
- **Game** (`web/local-worker.js`): a "neural network" opponent appeared in the lobby. A one-on-one game runs entirely in the browser: the rules are run by the engine from the same module, the server only serves files. Three levels: network, search on 16 deals, search by hand guess on 64; all have the last-cards search and the solver in the endgame (later a single level on the new network was kept — see "Eight hours of training on search results"). Budgets are from the section "Exact solver budgets": 10k positions per rollout and 1M per layout.

**Cross-check with the native build** in Node 24 (the same V8 engine as in Chromium). Network against PyTorch on 2000 check decisions: values within 1.5e-6, hand guess — 1.3e-5, the best move the same in all 2000. Games against bot5 on bench deals, the outcome of each is compared:

| Variant | Games | Outcome matched |
|---|---|---|
| network | 2048 | 2048 |
| search (16 deals) and last-cards search | 256 | 256 |
| search by hand guess (64 deals) and last-cards search | 96 | 96 |

**Cross-check of the rules against the TS engine** (`test/wasm.test.ts`): 200 random games are played in both engines with the same moves; after each move the table view from both seats, the list of legal moves and the events match. The table in the browser is drawn by the same code as the server one.

**Move time in the browser.** Headless Chromium 159, M4 Pro, one thread, idle machine; 256 bench games per level, budgets 10k and 1M. Time in milliseconds:

| Bot move | Moves | Median | 95% | 99% | Longest |
|---|---|---|---|---|---|
| network without search | 5361 | 0.1 | 0.3 | 0.3 | 0.5 |
| search, 16 deals | 4836 | 10.7 | 24 | 35 | 66 |
| — 3–6 cards in the deck | 933 | 13.3 | 31 | 44 | 66 |
| search by hand guess, 64 deals | 4958 | 34.9 | 76 | 109 | 196 |
| — 3–6 cards in the deck | 944 | 40.6 | 93 | 144 | 196 |
| last-cards search with 1–2 cards, gave a move | 411–451 | 8.5–9.8 | 136–207 | 279–305 | 544 |
| last-cards search gave no move, then search (16 deals) | 50 | 104 | 503 | 708 | 708 |
| last-cards search gave no move, then search (64 deals) | 74 | 375 | 676 | 746 | 756 |
| solver move in the endgame | 39–116 | 0.1–0.2 | 19–29 | 21–29 | 29 |

The page clock ticks in steps of 0.1 ms, so the time of a network move without search is coarse. The module compiles in 2 ms, the bot is ready from the weights in 4–7 ms.

With the old budgets (300k and 1M) in Node, the longest move with search took 1.4 s on 16 deals (256 games) and 12.4 s on 64 (96 games), and after a last-cards search that gave no move — 2.6 and 6.4 s.

**Phone.** iPhone 13 mini (2021), Brave browser — on iPhone it is the same WebKit engine as in Safari. Page over https, 16 games per level, the same budgets. Time in milliseconds; the page clock in WebKit ticks in steps of 1 ms:

| Bot move | Moves | Median | 95% | 99% | Longest |
|---|---|---|---|---|---|
| network without search (mean 0.4) | 323 | < 1 | 1 | 1 | 1 |
| search, 16 deals | 277 | 27 | 68 | 93 | 98 |
| search by hand guess, 64 deals | 303 | 91 | 189 | 232 | 323 |
| last-cards search with 1–2 cards, gave a move | 21–40 | 17–22 | 126–191 | 210–260 | 260 |
| last-cards search gave no move, then search (16 deals) | 2 | — | — | — | 584 |
| endgame solved once | 16 | 0–1 | 2–6 | 6–46 | 46 |

The same 16 games in WebKit on M4 (Playwright build, headless): search on 16 deals — 10 ms median and 39 ms longest, the whole level in 5 s against 12 s on the phone. The number of moves, positions per decision and game outcomes matched on the phone, in WebKit and in Chromium.

**Over plain http, WebKit computes without JIT.** The first phone measurement went over `http://` to the Mac's address on the local network and came out tens of times slower. The cause reproduced on M4. Network without search, 16 games:

| Where and how the page is opened | Whole level | Network move, mean | Longest solver move |
|---|---|---|---|
| iPhone, `http://` to a local network address | 42 s | 15.8 ms | 1110 ms |
| iPhone, `https://`, self-signed certificate | 1 s | 0.40 ms | 36 ms |
| M4, WebKit, `http://` to a local network address | 12 s | 5.7 ms | 296 ms |
| M4, WebKit, `http://localhost` | 1 s | 0.13 ms | 13 ms |
| M4, WebKit, `https://localhost`, self-signed certificate | 1 s | 0.14 ms | 14 ms |
| M4, WebKit with JIT off (`JSC_useJIT=false`) | 13 s | 5.8 ms | 299 ms |
| M4, Chromium, `http://` to a local network address | 1 s | 0.14 ms | 20 ms |

Search on 16 deals in WebKit without JIT on M4 — 428 ms median and up to 3.9 s instead of 10 ms and 0.25 s. In Chromium with only the baseline compiler (`--liftoff-only`) the slowdown is just 2.5 times, so it is the interpreter specifically. The measurement page now records in its result whether it was opened over http or https, and warns if the origin is insecure.

**Conclusions:**
- **WebAssembly here is no slower than the native build.** Median moves with search — 10.7 and 34.9 ms against 10 and 34 ms natively in one thread. The pre-measurement estimate — 1.2–2 times slower — was not confirmed.
- **With a 10k budget there are no long moves on a computer.** The longest move over 256 games is 0.76 s at the strongest level: the last-cards search gave no move, and search followed it. Search itself — up to 0.2 s.
- **A 2021 phone is about 2.5 times slower than M4, and that is enough.** A move with search — 27 ms on 16 deals and 91 ms on 64 median, 99% of moves — under 0.1 and 0.25 s. The plan's median target (under 300 ms) is met with a margin of three times or more.
- **The worst move on the phone is not properly measured.** Over 16 games per level the longest is 0.58 s, but there were only three moves after a last-cards search that gave no move. If the computer's tail (0.71–0.76 s, about 1% of moves) is multiplied by 2.5, it comes to up to 1.9 s — above the 1 s target. This is an estimate, not a measurement.
- **The page must reach players over https.** Over plain http from another device, Safari and all browsers on iPhone compute without JIT: the network without search still plays (16 ms per move), search does not (seconds per move). Chromium does not slow down over http.
- **Strength of the levels** from bench measurements on 8192 games against bot5 (the outcomes in WebAssembly are the same): network with last-cards search — 35.3% ± 1.0, search on 16 deals — 32.0% ± 1.0, search by hand guess on 64 — 31.0% ± 1.0.

**What was not done:**
- on the phone, 16 games per level: the tail of move time is not measured. Android and Firefox were not checked at all, nor real Safari on Mac (only the WebKit build for Playwright and Brave on iPhone);
- that WebKit turns off JIT on an insecure origin is seen in the measurements and described in one third-party blog; I did not find it in the WebKit documentation;
- in the game itself, move time was measured on one game: at the strongest level no bot move exceeded the 0.7 s pause that the page holds anyway;
- the game in the browser is only one-on-one with default rules, without a game record; reloading the page starts a new game. The page and files are still served by a Node server.

Logs: `results/2026-12-16-wasm/` (`node-vs-native.txt` — cross-check of the network and games in Node, also times with the old budgets; `chromium-m4-solve10k.txt` — measurement in Chromium; `iphone13mini-https.txt` and `iphone13mini-http-partial.txt` — phone; `engines-m4.txt` — Chromium and WebKit on M4 as is, without the optimizing compiler, without JIT, over http and https).

### Eight hours of training on search results (2026-12-16)

The two-hour trial gave about 1 pp. The question of this run: does the gain accumulate if we train longer.

**Run** `d6-search-w1-8h` on the `teremok` GPU: continues the trial network with weight 1 (`d6-search-w1/last.pt`) with the same settings — `--search-time 0.5 --search guess=1 --search-weight 1`, `--lr 1e-4 --buffer 2000000 --guess 0.5`, opponents `net:8,bot1:1,bot5:1`. Eight hours: minutes 240–720 by the network's counter (before them — 120 minutes of `d4-lr1e4-buf2m` and 120 minutes of the trial). 468M positions played; search processed 2.9M decisions (100 per second, 152 positions each).

**Strength without search.** Rate of games against bot5 where the network was the durak; Rust bench. The five last checkpoints of the run (minutes 688, 698, 709, 719 and the final one, 720), each on its own 32,768 games (±0.5) — on the same five sets as the starting network and the trial:

| Network | Set 1 | 2 | 3 | 4 | 5 | All five (163,840 games) |
|---|---|---|---|---|---|---|
| starting (`d4-lr1e4-buf2m`) | 39.6 | 40.1 | 39.9 | 39.8 | 39.4 | 39.7% ± 0.2 |
| after the trial: 2 hours with search | 39.0 | 38.4 | 38.8 | 38.5 | 38.5 | 38.6% ± 0.2 |
| after this run: 10 hours with search | 36.5 | 35.6 | 35.8 | 35.9 | 35.8 | 35.9% ± 0.2 |

On the same deals the result is better than the starting network by **3.8 ± 0.3 pp** and better than the trial by 2.7 ± 0.3. Against bot1 the final network is at 9.1% ± 0.6 versus 10.5% for the starting one (−1.5 ± 0.9, 8192 games).

**Curve.** One checkpoint for roughly every hour, all on one set of 32,768 games (±0.5; difference from the starting network on the same deals — ±0.7). Alongside — the training games themselves against bot5 over the same hour (130–138k games, ±0.3; they have 1% random moves and no mirrored deals):

| Hours with search | Minute | Durak against bot5 | Difference from starting | In training games over the previous hour |
|---|---|---|---|---|
| 0 | 120 | 39.4 | — | — |
| 2 (end of trial) | 240 | 38.5 | −0.9 | — |
| 3 | 302 | 37.6 | −1.7 | 39.8 |
| 4 | 365 | 37.1 | −2.3 | 39.1 |
| 5 | 427 | 36.8 | −2.5 | 38.5 |
| 6 | 490 | 37.1 | −2.3 | 38.0 |
| 7 | 552 | 35.8 | −3.5 | 37.9 |
| 8 | 615 | 36.1 | −3.2 | 37.6 |
| 9 | 677 | 36.0 | −3.4 | 37.4 |
| 10 | 720 | 35.8 | −3.5 | 37.4 |

**With search on top of the network.** The final and starting networks in three bot variants, 8192 games against bot5, the same deals:

| Bot | Starting network | Final network | Difference on the same deals |
|---|---|---|---|
| network and last-cards search | 35.3% ± 1.0 | 32.3% ± 1.0 | −3.0 ± 1.3 |
| same plus search on 16 deals | 31.8% ± 1.0 | 31.1% ± 1.0 | −0.7 ± 1.3 |
| same plus search by hand guess on 64 deals | 30.8% ± 1.0 | 31.5% ± 1.0 | +0.8 ± 1.3 |

How much search adds to "network and last-cards search" on the same deals: for the starting network — 3.5 ± 1.3 pp (16 deals) and 4.5 ± 1.3 (64 by hand guess), for the final one — 1.2 ± 1.2 and 0.7 ± 1.3. Yet search changes the network's move just as often: in 21.7% of decisions on 16 deals and in 26.1% on 64 (for the starting one 21.8% and 25.5%).

**What the training log shows:**
- **The loss on game outcomes falls:** 0.690 in the first hour, 0.674 in the last. The hand guess loss — 0.468 → 0.459 nats.
- **By these measures the network does not get closer to the search:** search picks a different move in 26.5% of decisions in the first hour and in 25.9% in the last; the distance between search values and network values — 0.096 → 0.095.
- **No drift:** the evaluations during training go down without jumps; against bot1 — 9.9% in the first hour and 9.1% in the last (±0.5).

**Conclusions:**
- **The gain accumulates.** Over ten hours of training with search, the network without search became better by 3.8 ± 0.3 pp against bot5: 39.7% → 35.9%. This is the first move off the ~40% plateau on which training on game outcomes alone stood for 900M positions.
- **Growth slowed toward the end.** The last three hourly points — 36.1%, 36.0%, 35.8% at ±0.5; in training games — 37.6%, 37.4%, 37.4%. Whether it has stopped cannot be told from these points.
- **The bot with search did not get stronger.** The best bot on the new network — 31.1–31.5% against 30.8–31.8% on the old one, differences within ±1.3. The network has learned most of what this search gives: on top of it, search adds about 1 pp instead of 3.5–4.5.
- **Further growth runs into the search itself.** The teacher (16 deals, four moves, one bout) is now barely stronger than the student. To keep training, search must get stronger: more deals, deals that account for the opponent's moves, rollouts deeper than one bout.
- **In the browser the new network strengthens only the level without search** — by 3 pp. The three levels on it are almost equal: 32.3%, 31.1%, 31.5%.

**What was changed in the browser after the run** (the user's decision: one network, the strongest). The weights `web/wasm/net.bin` are the final network of this run. There is no level choice in the lobby any more: the "neural network" opponent is the network with search on 16 deals, last-cards search and the solver in the endgame, the best of the three variants by point estimate (31.1% ± 1.0 against bot5; it differs from the other two within the noise). The WebAssembly build on the new network was cross-checked against the native one in Node: network values within 2.4e-6 of PyTorch and the same best move in all 2000 check decisions; the outcome is the same in each of 2048 games by the network and 768 games with search on 16 deals and last-cards search.

**Caveats:**
- one run and one seed; ± in the tables is only the deal noise of the measurement;
- there was no control run for the same eight hours without search. The reference points are the trial's control run (two hours, −0.4 ± 0.3) and the earlier eight-hour run without search (`d4-guess-8h`, plateau ~40%);
- comparisons of bots with search are on 8192 games: "did not get stronger" means "within ±1.3 pp";
- everything was measured against bot5 and bot1. The new network did not play the old one directly;
- why search by hand guess on the new network is not better than search on 16 deals (+0.4 ± 1.2) was not investigated. The hand guess in it is trained together with the network, as in `d4-guess-8h`, where such a hand guess did not help search either.

Logs: `results/2026-12-16-search-training-8h/` (`d6-search-w1-8h.train.txt`, `.log.jsonl`, `.gpu.csv` — training; `log-summary.txt` — log by hour; `net-vs-pytorch.txt` — cross-check of the final network; `last-40-minutes.*` — the five last points; `curve.*` — hourly points; `late.*` and `search.*` — bots with last-cards search and search; `same-deals.txt` — all comparisons on the same deals; `wasm-vs-native.txt` — cross-check of the WebAssembly build on the new network).

### What the opponent's moves say about its hand (2026-12-16)

**Why.** Search that is shown the opponent's real cards plays 10 pp better than honest search (22.3% against 32.3% durak, section "Mid-game search: rollouts"). The network's hand guess is weak, and deals drawn from it did not improve play. We checked whether more can be learned about the hand by weighting deals by how well they explain the opponent's moves already made: someone who took a six instead of beating it most likely had no cheap card to beat it with.

**How it works.** `nn/core/src/belief.rs`. `Watch` stores what the seat has seen: the opponent's decisions, the cards it played and how many cards it drew. For a guess about the opponent's unseen cards, its hand at the moment of each of its decisions is reconstructed. When exactly it drew each card is unknown — this is sampled uniformly among the variants compatible with what was seen (a card played before a draw could not have come with it). Then the network evaluates the moves the opponent would have had with such a hand; the probability of the move made is taken as exp(value / temperature) with a share of random choice. The weight of a deal is the product of probabilities over the opponent's decisions in the last few bouts.

**Measurement without play** (`nn/core/examples/belief.rs`). The network `d6-search-w1-8h` with the last-cards search plays 192 games (96 slots of 2). At each of its decisions with a choice and a non-empty deck, the unseen cards are dealt 512 times uniformly, the deals are weighted, and the result is compared with the real hand. The measure is the same one the hand guess head trains on: cross-entropy of "this card is with the opponent" in nats per unseen card, lower is better. In parentheses — the difference and its spread across slots. We swept 5 windows (from the current bout to the whole game), 5 temperatures and 3 shares of random choice; the table shows the best setting for each row, chosen on the same data, so the weighting numbers are rather overstated.

| How the hand is guessed | Against bot5, 4057 decisions | Network against itself, 4665 decisions |
|---|---|---|
| only the opponent's card count | 0.522 | 0.537 |
| network's hand guess | 0.440 (−0.083 ± 0.009 vs. card count) | 0.466 (−0.072 ± 0.011) |
| uniform deals weighted by moves | 0.510 (−0.012 ± 0.004 vs. card count) | 0.461 (−0.076 ± 0.009) |
| deals by hand guess, weighted by moves | 0.445 (**+0.006 ± 0.001 vs. hand guess**, worse) | 0.452 (**−0.014 ± 0.005 vs. hand guess**) |
| ceiling: the same, but weights by bot5's own rules | 0.437 (−0.003 ± 0.002 vs. hand guess) | — |

The second measure is by how many nats the real hand becomes more probable than under a uniform deal, on average per decision. There are on average 15.6 unseen cards, 4.0 of them with the opponent: that is about 7 nats of uncertainty (1820 layouts for 16 and 4).

| | Against bot5 | Network against itself |
|---|---|---|
| network's hand guess | +1.18 | +0.98 |
| hand guess and weights by moves (model — the network) | no better than the hand guess | +1.64 |
| hand guess and weights by bot5's rules (ceiling) | +1.35 | — |

**Conclusions:**

- **The threshold was not passed; the direction is closed.** Before the measurement the threshold was 0.03 nats per card beyond the hand guess. Result: against bot5 weighting spoils the hand guess (+0.006 ± 0.001); in the network's self-play it gives −0.014 ± 0.005.
- **The mechanism is right; the opponent model is what gets in the way.** When the opponent is the network itself, weighted uniform deals guess the hand no worse than the trained hand guess (−0.076 against −0.072). Against bot5 the same weights give −0.012: bot5 plays differently from the network, and the best temperature there is five times higher.
- **The hand guess already takes almost everything the moves say about the hand.** Even if the bot is told exactly how the opponent plays (weights by bot5's own rules), 0.003 nats per card is added to the hand guess, or 0.17 nats per hand out of about 7. The hand guess itself gives 1.2 nats.
- **The 10 pp reserve from knowing the hand cannot be taken honestly.** The opponent's hand is determined mainly by what it drew from the deck, not by how it played. The conclusion "the main reserve is knowing the opponent's hand" from the rollouts section remains true as a ceiling, but not as a plan.

**What was not done:** play with weighted deals was not measured on the bench — with such a gain in guessing there is no point (deals by a hand guess that gives 1.2 nats did not improve play). An opponent model trained on its moves was not tried: the ceiling with exact rules shows that it too would give little.

Logs: `results/2026-12-16-belief/` (`bot5.txt`, `self.txt` — full tables for all settings and by the number of cards in the deck; `belief.jsonl` — totals).

### Network against network, and averaging the last checkpoints (2026-12-16/17)

**Why.** The bot was measured only against bot5, and the latest ideas moved that number by less than the measurement can resolve (±1.0–1.3 pp). Two things here: a second yardstick, network against network, and a cheap check of whether the network gets better if we average the weights of a run's last checkpoints.

**What was done:**
- **The bench plays network against network** (`nn/core/examples/netbot.rs`; the game itself is `Duel::against_net` in `duel.rs`): `--vs net:N --opponent WEIGHTS`, the opponent has its own settings, `--opponent-search` and `--opponent-late`. Slots, deal seeds and mirrored pairs are the same as against bots, so the deals match the measurements against bot5. The durak rate, the interval over pairs, `--out` and `--results` are computed for the first network. With an empty deck both bots play the exact endgame, and it is solved once. The rollout deals of the two bots come from different seeds.
- **The new build reproduces earlier measurements game for game.** The outcome grids before and after the change matched on four sets of settings (network against bot5 and bot1; search on 16 deals with last-cards search; search by hand guess on 64 deals with `--play-out` against bot5 and bot3; `--no-mirror` against bot4; 1344 games in total) and on the 32,768 games of the final network against bot5 from the section on the eight hours of training.
- **The network against itself splits games exactly in half.** Without search, 32,768 games: durak in 15,627, won 15,627, draws 1514, i.e. 47.69% = (100% − 4.62%) / 2. With last-cards search on both sides, 8192 games: 3901, 3901 and 390. This is as it should be: without rollouts there is no randomness in the moves, and the two games of a mirrored pair go move for move the same.
- **Four new tests** in `duel.rs`: the same seeds give the same games, and a mirrored pair is one deal with seats swapped; a bot against its twin without rollouts gets opposite outcomes within a pair, and an endgame solved once gives the same outcome as one played out move by move; swapping the networks' seats yields the same games, seen from the other side; the rollout seeds of the two bots differ, and the first bot's are the same as against a bot.
- **Weight averaging** (`nn/train/durak_train/average.py`): `python -m durak_train.average runs/A --last K` writes `runs/A/avgK.pt`. A checkpoint holds the network settings, the weights, the optimizer state and the run counters. Only the weights are averaged, all checkpoints with equal weight. All 23 tensors are floating-point: the network has no normalization layers, so there are no accumulated statistics either. The optimizer state does not go into the average: the mean of Adam moments is not the moments of the mean. The counters are taken from the last checkpoint; the steps of the averaged checkpoints are written into the `averaged` field. Each average was exported to `.net` and checked against PyTorch: values within 5e-6, the same best move in all 2000 check decisions.

**Network against network.** The final network is `d6-search-w1-8h/last.net`. The starting one is `d4-lr1e4-buf2m/last.guess.net`: training on search results started from it, and before that it was the best. The trial network is `d6-search-w1/last.net` (two hours with search); the eight-hour run continued it. Both sides have the same settings. Deals are the slots and seeds of the measurements against bot5: without search, seeds 7000001…7000005 with 32,768 games each; with last-cards search, 7000001 and 7000002; with search, 8192 games of seed 7000001.

| Final network against | Settings of both sides | Games | Final is durak | Opponent is durak | Draws | Difference in durak rates | The same two networks against bot5 |
|---|---|---|---|---|---|---|---|
| starting | no search | 163,840 | 44.0% ± 0.2 | 50.6% ± 0.2 | 5.5% | **−6.6 ± 0.4** | −3.8 ± 0.3 |
| trial network | no search | 163,840 | 45.3% ± 0.2 | 49.6% ± 0.2 | 5.1% | **−4.3 ± 0.4** | −2.7 ± 0.3 |
| starting | last-cards search | 65,536 | 45.3% ± 0.4 | 49.1% ± 0.4 | 5.6% | **−3.8 ± 0.7** | −3.0 ± 1.3 |
| starting | last-cards search and search on 16 deals | 8192 | 46.9% ± 1.0 | 48.7% ± 1.0 | 4.5% | **−1.8 ± 2.0** | −0.7 ± 1.3 |

"Difference in durak rates" is the share of games where the final network was left the durak, minus the share where the opponent was; the interval is over mirrored pairs. The last column is the difference in durak rates of the same two networks in the measurements against bot5 from the section on the eight hours. The numbers in these two columns are not on one scale: in direct play one network's loss is the other's win, and the difference accrues from both sides. What is worth comparing is the sign and whether the difference exceeds its interval.

**Weight averaging: how many checkpoints to take.** The run `d6-search-w1-8h` left 46 checkpoints roughly every 10 minutes and the final one (`last`, a minute and a half after the last of them). The average of the last K checkpoints, `last` included, without search against bot5, on the same five sets of 32,768 games as in the section on the eight hours (seeds 7000001…7000005, 163,840 games per row, ±0.2). The final network was played on all five sets for comparison. First 2, 3, 5 and 8 checkpoints were measured; the rate fell with each extension, so 12, 16, 24 and 32 were added.

| Checkpoints in the average | Run minutes | Durak against bot5 | Difference from `last.net` on the same deals |
|---|---|---|---|
| 1 (`last.net`) | 720 | 35.9% | — |
| 2 | 719–720 | 35.6% | −0.3 ± 0.2 |
| 3 | 708–720 | 35.0% | −0.9 ± 0.3 |
| 5 | 687–720 | 34.2% | −1.7 ± 0.3 |
| 8 | 656–720 | 33.7% | −2.2 ± 0.3 |
| 12 | 614–720 | 33.5% | −2.4 ± 0.3 |
| 16 | 573–720 | 33.2% | −2.7 ± 0.3 |
| 24 | 489–720 | **33.0%** | **−3.0 ± 0.3** |
| 32 | 406–720 | 33.1% | −2.8 ± 0.3 |

The five last checkpoints individually, each on its own set, gave 35.94% ± 0.22. The averaged weights of these same five checkpoints on the same sets: 34.23% ± 0.22, better by 1.71 ± 0.27 pp. Adjacent rows against each other: 16 checkpoints are better than 12 by 0.26 ± 0.20, 24 better than 16 by 0.26 ± 0.22, 32 worse than 24 by 0.13 ± 0.21.

The checkpoints themselves are far apart: adjacent ones, 10 minutes of training apart, differ by 10.4% of the weight vector's length; `last` and the checkpoint a minute and a half before it by 2.8%; checkpoints an hour apart by 24%.

**Check on fresh deals.** The best K was chosen on the same games it was measured on, and that flatters the choice. So the average of 24 checkpoints (the lowest rate in the table) and `last.net` were played on five more new sets, seeds 7000011…7000015, 163,840 games each:

| Network | Durak against bot5, fresh deals |
|---|---|
| `last.net` | 36.0% ± 0.2 |
| average of 24 checkpoints (`avg24.net`) | 33.2% ± 0.2 |
| difference on the same deals | **−2.8 ± 0.3** |

On the sets where K was chosen it was −3.0 ± 0.3: the choice flattered almost nothing.

**The average against other networks directly.** The "network against network" bench, the first network is `avg24.net`:

| Opponent | Settings of both sides | Games | Average is durak | Opponent is durak | Draws | Difference in durak rates |
|---|---|---|---|---|---|---|
| `last.net` | no search | 163,840 | 42.0% ± 0.2 | 53.1% ± 0.2 | 4.9% | **−11.1 ± 0.4** |
| `last.net` | last-cards search and search on 16 deals | 8192 | 44.1% ± 1.0 | 51.8% ± 1.0 | 4.1% | **−7.8 ± 1.9** |
| starting | no search | 32,768 | 38.2% ± 0.5 | 56.5% ± 0.5 | 5.3% | **−18.2 ± 1.0** |

The second row is a bot with the same settings as in the browser (final network, last-cards search, search on 16 deals; the solver budgets here are the bench ones) against the same bot on the averaged weights. In the third row there is one set, seed 7000001; on it the final network beats the starting one by 6.1 ± 1.0.

**The average under search against bot5**, on the same 8192 games on which `last.net` was measured in the section on the eight hours:

| Bot | `last.net` | Average of 24 checkpoints | Difference on the same deals |
|---|---|---|---|
| network without search (first 8 games of each slot out of 32) | 35.2% ± 1.0 | 32.6% ± 1.0 | −2.7 ± 1.3 |
| network and last-cards search | 32.3% ± 1.0 | 30.2% ± 1.0 | −2.1 ± 1.2 |
| the same plus search on 16 deals | 31.1% ± 1.0 | **29.4% ± 1.0** | −1.8 ± 1.2 |

Search changes the averaged network's move in 20.4% of decisions (for `last.net`, in 21.7%).

**Conclusions:**
- **Training on search results made the network stronger in general, not only against bot5.** In direct play without search the final network is the durak in 44.0% of games, the starting one in 50.6%: a difference of 6.6 ± 0.4 pp. The final network beats the trial network by 4.3 ± 0.4. The order is the same as against bot5: starting, trial, final.
- **The more last-cards search and search compute for the network, the smaller its edge.** With last-cards search on both sides, 3.8 ± 0.7 pp; with last-cards search and search, 1.8 ± 2.0, i.e. on 8192 games indistinguishable from zero. Against bot5 the picture is the same (3.0 ± 1.3 and 0.7 ± 1.3). Both yardsticks agree: the network got stronger; the bot with search on it is within the noise.
- **Averaging the weights of the last checkpoints gives about 3 pp without a single minute of training.** On fresh deals the average of 24 checkpoints is 33.2% ± 0.2 against bot5 versus 36.0% for the final network: −2.8 ± 0.3. For comparison: eight hours of training with search gave 2.7 from the trial to the final.
- **Take 16–32 checkpoints, i.e. the last 2.5–5 hours of training.** Up to 16 checkpoints each extension helps, then a plateau: 16, 24 and 32 checkpoints give 33.2%, 33.0% and 33.1%, the differences between them within the noise. Five checkpoints capture only 1.7 pp of the three.
- **The averaged network is stronger under search too.** A bot with last-cards search and search on it beats the same bot on the final network by 7.8 ± 1.9 pp. Search reduced the final network's edge over the starting one to 1.8 ± 2.0, while this one stayed far outside its interval. Against bot5 the same bot gets 29.4% ± 1.0 versus 31.1% for the final one (−1.8 ± 1.2 on the same deals): by the point estimate below the 30% target, but the target falls inside the interval.
- **A run's last checkpoint is a poor estimate of what the network has learned.** In 10 minutes of training the weights move by a tenth of their length, and the five last checkpoints play the same within the noise. The average of four hours of checkpoints plays better than each of them by about 3 pp.

**Caveats:**
- one run; on other runs (`d4-*`, the trial) averaging was not measured;
- K was chosen from eight values; on fresh deals only K = 24 was confirmed. The average of all 47 checkpoints of the run was built but not measured: by a rule set in advance, it would go into measurement only if 32 checkpoints turned out better than 24;
- under search the average played against bot5 once, 8192 games. With search by hand guess on 64 deals it was not measured. The hand guess in the averaged network is the average of the weights of its "head"; the accuracy of such a guess was not checked;
- comparisons of networks under search are on 8192 games; the difference in rates is known to ±2 pp. The final network did not play the trial network with last-cards search or with search: a game of two networks with last-cards search takes 2.7 times longer than against bot5;
- training further from the averaged weights was not tried. Such a checkpoint has no optimizer state; training will start its moments from zero;
- the browser has the old weights (`last.net`); WebAssembly was not rebuilt.

**Time.** On 12 threads of an M4 Pro: 32,768 games of two networks without search take a minute and a half, with last-cards search on both sides 30 minutes, 8192 games with last-cards search and search on both sides 27–29 minutes; 32,768 games of a network against bot5 a little over three minutes. All measurements in this section took about six hours.

Logs: `results/2026-12-16-net-vs-net/` (`old-runs-reproduce.txt`: grids before and after the change; `self.*`: the network against itself; `bare.*`, `late.*`, `search16.*`: the final network against the starting and the trial network; `net-vs-net.txt`: summary of all network-against-network games over mirrored pairs; `average.txt`: which checkpoints went into each average, and the check against PyTorch; `average-bot5.*`: averages against bot5; `average-fresh.*`: fresh deals; `average-same-deals.txt`: all differences on the same deals; `average-h2h.*`: the average against `last.net` and the starting network; `average-search.*`, `average-search-same-deals.txt`: the average with last-cards search and search against bot5). The outcome grids stayed in the container, in `/tmp/nvn/`; the `avgK.pt`, `.net`, `.cases` files are in `nn/train/runs/d6-search-w1-8h/`.

### Averaged weights under search on fresh deals (2026-12-17)

A check of the measurement above: `avg24.net` and `last.net` with `--late --search deals=16` against bot5 on two new seeds, 8192 games each, the same deals within a row. Intervals are 95%. Log and summary: `results/2026-12-17-average-search-fresh/`.

| Seed | `last.net`, durak | `avg24.net`, durak | Difference |
|---|---|---|---|
| 7000001 (earlier measurement) | 31.1% ± 1.0 | 29.4% ± 1.0 | −1.8 ± 1.2 |
| 7000021 | 32.3% ± 1.0 | 31.0% ± 1.0 | −1.3 ± 1.3 |
| 7000022 | 31.8% ± 1.0 | 30.6% ± 0.9 | −1.2 ± 1.2 |
| two fresh together | 32.1% ± 0.7 | 30.8% ± 0.7 | −1.3 ± 0.9 |
| all three | 31.7% ± 0.6 | 30.3% ± 0.6 | −1.4 ± 0.7 |

- Averaged weights are stronger than the last checkpoint under search too: −1.3 ± 0.9 pp on fresh deals. That is about half the gain without search (−2.8).
- The 30% target is not reached: on fresh deals 30.8% ± 0.7. The earlier 29.4% was a lucky set of deals.
- Since 2026-12-17 the browser plays `avg24.net` (build `5397cd9de48cc0c3`): in Node 2048 games against bot5 matched the native ones, values within 3e-6 of PyTorch.

### Four hours of training from averaged weights (2026-12-17)

**Run** `d7-avg24-lr3e5` on the `teremok` GPU: start from `d6-search-w1-8h/avg24.pt` (no optimizer state), the eight-hour run's settings, learning rate `--lr 3e-5` instead of `1e-4`. Four hours, minutes 720–960 by the network's counter, 233M positions, 24 checkpoints and the final one. Averages are of the last K checkpoints of this run, `last` included. Intervals are 95%, the deals in a table are the same.

Without search against bot5, 65,536 games per row (seeds 7000001 and 7000002):

| Network | Durak | Difference from start |
|---|---|---|
| start, `d6 avg24.net` | 33.0% ± 0.35 | — |
| `last.net` | 33.2% ± 0.3 | +0.2 ± 0.4 |
| `avg8.net` | 32.2% ± 0.3 | −0.8 ± 0.4 |
| `avg16.net` | 32.1% ± 0.3 | −0.9 ± 0.4 |
| `avg24.net` | 32.3% ± 0.3 | −0.7 ± 0.4 |

With `--late --search deals=16` against bot5, 16,384 games per row (seeds 7000021 and 7000022; `avg16` chosen by the table above, on other deals):

| Network | Durak | Difference from start |
|---|---|---|
| `d6 last.net` | 32.1% ± 0.7 | +1.3 ± 0.9 |
| start, `d6 avg24.net` | 30.8% ± 0.7 | — |
| `d7 avg16.net` | 29.6% ± 0.7 | −1.2 ± 0.8 |

- Training from the average with a smaller learning rate made the network stronger: −0.9 ± 0.4 without search and −1.2 ± 0.8 under search.
- The smaller learning rate did not remove the end-of-training noise: the last checkpoint is no better than the start; again only averaging gives the gain.
- The bot with search: 29.6% ± 0.7: the 30% target is reached by the point estimate, the top of the interval is 30.3%.

Logs: `results/2026-12-17-train-from-average/` (`d7-avg24-lr3e5.train.txt`: training; `average.txt`: which checkpoints went into the averages, and the check against PyTorch; `bare-bot5.txt`, `bare-same-deals.txt`: without search; `search16.txt`, `search-same-deals.txt`: with search).

### Eight more hours from averaged weights (2026-12-18)

**Run** `d8-avg16-lr3e5` on the `teremok` GPU: start from `d7-avg24-lr3e5/avg16.pt`, same settings, learning rate `--lr 3e-5`. Eight hours, minutes 960–1440 by the network's counter, 468M positions, 46 checkpoints and the final one. Averages are of the last K checkpoints of this run, `last` included. Intervals are 95%, the deals in a table are the same.

Without search against bot5, 65,536 games per row (seeds 7000001 and 7000002):

| Network | Durak | Difference from start |
|---|---|---|
| start, `d7 avg16.net` | 32.1% ± 0.3 | — |
| `last.net` | 32.4% ± 0.35 | +0.3 ± 0.4 |
| `avg8.net` | 31.5% ± 0.3 | −0.7 ± 0.4 |
| `avg16.net` | 31.5% ± 0.3 | −0.6 ± 0.4 |
| `avg24.net` | 31.4% ± 0.3 | −0.8 ± 0.4 |

With `--late --search deals=16` against bot5, 16,384 games per row (seeds 7000021 and 7000022; `avg24` chosen by the table above, on other deals):

| Network | Durak | Difference from start |
|---|---|---|
| start, `d7 avg16.net` | 29.6% ± 0.7 | — |
| `d8 avg24.net` | 29.2% ± 0.7 | −0.4 ± 0.8 |

- Without search the network got stronger: −0.8 ± 0.4. That is as much as the previous four hours gave: growth has slowed by half.
- Under search the gain is within the noise: −0.4 ± 0.8. Point estimate 29.2%, top of the interval 29.8%.
- The last checkpoint again is no better than the start; only averaging gives the gain.

Logs: `results/2026-12-18-train-from-average-8h/` (`d8-avg16-lr3e5.train.txt`: training; `average.txt`: which checkpoints went into the averages, and the check against PyTorch; `bare-bot5.txt`, `bare-start.txt`: without search; `search16.txt`: with search; `same-deals.txt`: comparison on the same deals).

## How to reproduce

The commands for every measurement are in `CLAUDE.md`; run names and their settings are in the training logs in `results/`. Network weights are not in git.
