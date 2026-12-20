//! Many two-player games at once for self-play training (Deep Monte Carlo, as in DouZero).
//!
//! Every game always waits for one network decision. The caller reads all of them with
//! `observe`, evaluates every legal move in one batch, and answers with `step`. In between
//! the games play on by themselves: bot opponents, moves with no choice, and one-on-one
//! with the deck gone the exact endgame solver (bot4's endgame play) instead of the network.
//! Finished games turn the network's decisions into samples labelled with the final
//! result for that player: +1 win, 0 draw, -1 durak.

use crate::bots::{LATE_DECK, basic_move, bot_move, late_deck_search};
use crate::cards::{self, Card};
use crate::encode::{ACTION_DIM, HIST_LEN, STATE_DIM, TOKEN_DIM, Token, action_code, encode_history, encode_state};
use crate::endgame::{SolveOptions, solve_endgame};
use crate::game::{Action, Game, Phase, Rules};
use crate::rng::Rng;
use crate::search::{Rollouts, Root};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

pub use crate::bots::LATE_SEARCH_BUDGET;
/// Games that cycle past this many moves are abandoned without samples.
pub use crate::duel::MAX_MOVES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Player {
    /// The network: both seats in self-play.
    Net,
    /// A bot of level 1, 3, 4 or 5.
    Bot(u8),
}

/// How the games are played.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Once the deck is empty, solve the position once and end the game with its exact
    /// result instead of playing it out move by move. The same result either way when
    /// both sides would play the endgame exactly (the network's seat always does, and
    /// bots 3 and 4); against bot1 the game is still played out. If the search runs out
    /// of budget the game is played out as well.
    pub solve_at_empty: bool,
    /// Most positions the one-off solve may visit (bot4's own limit per move is 300 000).
    pub solve_budget: u32,
    /// The network plays the endgame too: with the deck empty its seat still waits for the
    /// network instead of playing bot4's exact endgame, and nothing is solved
    /// (`solve_at_empty` does not apply). Bots keep their own endgame play.
    pub net_endgame: bool,
    /// With `solve_at_empty`, end games against bot1 the same way: the exact result is
    /// what the position is worth against best play, not what bot1 would have let the
    /// network get away with, and the endgame is not played out.
    pub solve_vs_bot1: bool,
    /// When the one-off solve runs out of budget, do not play the game out with a search
    /// on every move: the network's seat plays bot4's moves without search until the bout
    /// ends, then the solve is tried again on the smaller position, and so on.
    pub retry_solve: bool,
    /// Play every deal twice, the second time with the seats swapped: rounds 2k and 2k + 1
    /// of a slot have the same deck and opponent. For measuring against bots: both sides
    /// get every deal from both seats (measured: the interval of the share gets 2-5%
    /// narrower, no more).
    pub mirror: bool,
    /// With one or two cards in the deck the network's seat plays bot5's move: every deal
    /// it cannot rule out solved exactly, the move best on average. The network decides
    /// only where that search gives nothing. Such moves are not samples.
    pub late_search: bool,
    /// Most positions `late_search` may visit in one deal.
    pub late_budget: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            solve_at_empty: false,
            solve_budget: 300_000,
            net_endgame: false,
            solve_vs_bot1: false,
            retry_solve: false,
            mirror: false,
            late_search: false,
            late_budget: LATE_SEARCH_BUDGET,
        }
    }
}

/// Where the pool's time went (summed over threads) and how often.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// All work on games in the pool.
    pub busy_ns: u64,
    /// Exact endgame moves for the network's seat (bot4's endgame play), one per move.
    pub endgame_ns: u64,
    pub endgame_moves: u64,
    /// With `late_search`: searches over the last cards of the deck for the network's
    /// seat, and how many gave a move.
    pub late_ns: u64,
    pub late_searches: u64,
    pub late_moves: u64,
    /// Bot opponents' moves.
    pub bot_ns: u64,
    pub bot_moves: u64,
    /// One-off solves with `solve_at_empty`, and how many ran out of budget.
    pub solve_ns: u64,
    pub solves: u64,
    pub solves_failed: u64,
    /// Encoding observations (on the caller's thread, inside `observe`).
    pub observe_ns: u64,
    /// Network decisions handed out.
    pub decisions: u64,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.busy_ns += o.busy_ns;
        self.endgame_ns += o.endgame_ns;
        self.endgame_moves += o.endgame_moves;
        self.late_ns += o.late_ns;
        self.late_searches += o.late_searches;
        self.late_moves += o.late_moves;
        self.bot_ns += o.bot_ns;
        self.bot_moves += o.bot_moves;
        self.solve_ns += o.solve_ns;
        self.solves += o.solves;
        self.solves_failed += o.solves_failed;
        self.observe_ns += o.observe_ns;
        self.decisions += o.decisions;
    }
}

fn nanos(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

/// Network decisions with the final result, in flat arrays (row-major).
#[derive(Clone, Debug, Default)]
pub struct Samples {
    /// `len * STATE_DIM`
    pub state: Vec<f32>,
    /// `len * HIST_LEN * TOKEN_DIM`
    pub hist: Vec<i64>,
    /// `len * ACTION_DIM`: the move played.
    pub action: Vec<i64>,
    /// `len`: the opponent's hand at that moment (bit c = card c), hidden from the player;
    /// a target for learning to guess it.
    pub opp_hand: Vec<i64>,
    /// `len`
    pub reward: Vec<f32>,
}

impl Samples {
    pub fn len(&self) -> usize {
        self.reward.len()
    }
    pub fn is_empty(&self) -> bool {
        self.reward.is_empty()
    }
    fn append(&mut self, other: &mut Samples) {
        self.state.append(&mut other.state);
        self.hist.append(&mut other.hist);
        self.action.append(&mut other.action);
        self.opp_hand.append(&mut other.opp_hand);
        self.reward.append(&mut other.reward);
    }
}

/// A finished game: which opponent, and the result for the network's seat (seat 0 in self-play).
/// `game` and `round` say which slot played it and the how-manyth game of that slot it was:
/// counting the first k rounds of every slot gives a sample that does not favour short games.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub opponent: usize,
    pub result: i8,
    pub game: usize,
    pub round: u32,
    /// The network's seat (0 in self-play).
    pub seat: u8,
    /// A fingerprint of the deck order: the same number means the same deal.
    pub deal: u64,
    /// The game cycled past `MAX_MOVES` and was dropped (result 0, no samples).
    pub abandoned: bool,
}

/// What a game starts from: the shuffled deck, the opponent and the network's seat.
#[derive(Clone, Debug)]
struct Deal {
    deck: Vec<Card>,
    opponent: usize,
    net_seat: usize,
}

impl Deal {
    fn new(rng: &mut Rng, opponents: &[Player]) -> Deal {
        let mut deck = cards::new_deck();
        rng.shuffle(&mut deck);
        let opponent = rng.below(opponents.len());
        let net_seat = rng.below(2);
        Deal { deck, opponent, net_seat }
    }

    /// The same deck and opponent with the seats swapped.
    fn mirrored(&self) -> Deal {
        Deal { net_seat: 1 - self.net_seat, ..self.clone() }
    }

    /// FNV-1a over the deck order.
    fn id(&self) -> u64 {
        self.deck.iter().fold(0xcbf2_9ce4_8422_2325, |h, &c| (h ^ c as u64).wrapping_mul(0x0100_0000_01b3))
    }

    /// The next deal of a slot: a new one, or with `mirror` the last one again, seats swapped.
    fn next(deals: &mut Rng, again: &mut Option<Deal>, mirror: bool, opponents: &[Player]) -> Deal {
        if let Some(deal) = again.take() {
            return deal;
        }
        let deal = Deal::new(deals, opponents);
        if mirror {
            *again = Some(deal.mirrored());
        }
        deal
    }

    /// The game and who sits where.
    fn open(self, opponents: &[Player]) -> (Game, [Player; 2]) {
        let mut players = [opponents[self.opponent]; 2];
        players[self.net_seat] = Player::Net;
        (Game::new(2, Rules::default(), self.deck, false).expect("valid deck"), players)
    }
}

/// Decisions waiting for the network, one per game handed out, in flat arrays.
#[derive(Clone, Debug, Default)]
pub struct Observation {
    /// The games these decisions belong to; pass them back to `step`.
    pub ids: Vec<i64>,
    /// `games * STATE_DIM`
    pub state: Vec<f32>,
    /// `games * HIST_LEN * TOKEN_DIM`
    pub hist: Vec<i64>,
    /// `total moves * ACTION_DIM`: legal moves of all games, game after game.
    pub actions: Vec<i64>,
    /// `games + 1`: the moves of game i are rows `offsets[i]..offsets[i + 1]` of `actions`.
    pub offsets: Vec<i64>,
}

struct Slot {
    index: usize,
    round: u32,
    seed: u64,
    /// Deals only: decks, opponents and seats do not depend on how the games went, so
    /// two networks measured with the same seed play the same deals.
    deals: Rng,
    /// With `Options::mirror`: the deal to play next, the last one with the seats swapped.
    again: Option<Deal>,
    /// The fingerprint of the current deal.
    deal: u64,
    /// The bots' guesses; a stream of its own for every game.
    rng: Rng,
    game: Game,
    players: [Player; 2],
    opponent: usize,
    history: Vec<Token>,
    moves: u32,
    /// Decisions of each seat in the current game; rewards filled in at the end.
    trajectory: [Samples; 2],
    /// Legal moves of the pending decision.
    legal: Vec<Action>,
    finished: Samples,
    outcomes: Vec<Outcome>,
    options: Options,
    /// The one-off solve of this game failed: play it out.
    play_out: bool,
    /// With `retry_solve`: the bout in which the one-off solve last failed.
    failed_bout: Option<u32>,
    stats: Stats,
}

impl Slot {
    fn new(index: usize, seed: u64, opponents: &[Player], options: Options) -> Slot {
        let mut deals = Rng::new(seed);
        let mut again = None;
        let deal = Deal::next(&mut deals, &mut again, options.mirror, opponents);
        let (id, opponent) = (deal.id(), deal.opponent);
        let (game, players) = deal.open(opponents);
        Slot {
            index,
            round: 0,
            seed,
            deals,
            again,
            deal: id,
            rng: Rng::stream(seed, 0),
            game,
            players,
            opponent,
            history: Vec::with_capacity(256),
            moves: 0,
            trajectory: [Samples::default(), Samples::default()],
            legal: Vec::with_capacity(40),
            finished: Samples::default(),
            outcomes: Vec::new(),
            options,
            play_out: false,
            failed_bout: None,
            stats: Stats::default(),
        }
    }

    /// Start game number `self.round` of this slot.
    fn reset(&mut self, opponents: &[Player]) {
        let deal = Deal::next(&mut self.deals, &mut self.again, self.options.mirror, opponents);
        self.deal = deal.id();
        self.opponent = deal.opponent;
        (self.game, self.players) = deal.open(opponents);
        self.rng = Rng::stream(self.seed, self.round as u64);
        self.history.clear();
        self.moves = 0;
        self.play_out = false;
        self.failed_bout = None;
        for t in &mut self.trajectory {
            *t = Samples::default();
        }
    }

    fn play(&mut self, seat: u8, a: Action) {
        let new_bout = self.game.phase() == Phase::Attack && self.game.table().is_empty();
        self.history.push(Token { seat, action: a, new_bout });
        self.game.act(seat, a).expect("legal move");
        self.moves += 1;
    }

    /// Play on until the network has a real choice to make.
    fn advance(&mut self, opponents: &[Player]) {
        loop {
            if self.moves >= MAX_MOVES {
                self.record(0, true);
                self.reset(opponents);
                continue;
            }
            let Some(seat) = self.game.actor() else {
                self.finish(self.game.durak());
                self.reset(opponents);
                continue;
            };
            if self.game.deck_count() == 0 && self.solve_now(seat) {
                self.reset(opponents);
                continue;
            }
            let a = match self.players[seat as usize] {
                Player::Bot(level) => {
                    let t = Instant::now();
                    let a = bot_move(&self.game, level, &mut self.rng);
                    self.stats.bot_ns += nanos(t);
                    self.stats.bot_moves += 1;
                    a
                }
                Player::Net if self.game.deck_count() == 0 && !self.options.net_endgame => {
                    let t = Instant::now();
                    let a = if self.failed_bout == Some(self.game.bout_no()) {
                        basic_move(&self.game, 4)
                    } else {
                        bot_move(&self.game, 4, &mut self.rng)
                    };
                    self.stats.endgame_ns += nanos(t);
                    self.stats.endgame_moves += 1;
                    a
                }
                Player::Net => match self.late_move() {
                    Some(a) => a,
                    None => {
                        self.game.legal_actions(&mut self.legal);
                        if self.legal.len() > 1 {
                            return;
                        }
                        self.legal[0]
                    }
                },
            };
            self.play(seat, a);
        }
    }

    /// With `late_search` and one or two cards in the deck: bot5's move for the seat to act.
    fn late_move(&mut self) -> Option<Action> {
        if !self.options.late_search || !(1..=LATE_DECK).contains(&self.game.deck_count()) {
            return None;
        }
        let t = Instant::now();
        let a = late_deck_search(&self.game, self.options.late_budget);
        self.stats.late_ns += nanos(t);
        self.stats.late_searches += 1;
        self.stats.late_moves += a.is_some() as u64;
        a
    }

    fn record(&mut self, result: i8, abandoned: bool) {
        let seat = if self.players[0] == Player::Net { 0 } else { 1 };
        let o = Outcome {
            opponent: self.opponent,
            result,
            game: self.index,
            round: self.round,
            seat,
            deal: self.deal,
            abandoned,
        };
        self.outcomes.push(o);
        self.round += 1;
    }

    /// With `solve_at_empty`: solve the position for `seat` (the deck is empty) and end the
    /// game with its value. False when it does not apply or the search ran out of budget.
    fn solve_now(&mut self, seat: u8) -> bool {
        let bot1 = self.options.solve_vs_bot1;
        let exact = |p: Player| matches!(p, Player::Net | Player::Bot(3..=5)) || bot1 && p == Player::Bot(1);
        if !self.options.solve_at_empty
            || self.options.net_endgame
            || self.play_out
            || self.failed_bout == Some(self.game.bout_no())
            || !self.players.iter().all(|&p| exact(p))
        {
            return false;
        }
        let t = Instant::now();
        // With the deck gone, the opponent's hand is everything this seat has not seen.
        let theirs = self.game.hand(1 - seat as usize);
        let opts = SolveOptions { budget: self.options.solve_budget, ..SolveOptions::default() };
        let solution = solve_endgame(&self.game, seat, theirs, &opts);
        self.stats.solve_ns += nanos(t);
        self.stats.solves += 1;
        let Some(s) = solution else {
            self.stats.solves_failed += 1;
            if self.options.retry_solve {
                self.failed_bout = Some(self.game.bout_no());
            } else {
                self.play_out = true;
            }
            return false;
        };
        let durak = match s.value {
            0 => None,
            v if v > 0 => Some(1 - seat),
            _ => Some(seat),
        };
        self.finish(durak);
        true
    }

    fn finish(&mut self, durak: Option<u8>) {
        for seat in 0..2 {
            let reward = match durak {
                None => 0,
                Some(d) if d as usize == seat => -1,
                Some(_) => 1,
            };
            if seat == 0 && self.players[0] == Player::Net || seat == 1 && self.players[0] != Player::Net {
                self.record(reward, false);
            }
            let t = &mut self.trajectory[seat];
            t.reward.fill(reward as f32);
            self.finished.append(t);
        }
    }

    /// The pending decision's seat.
    fn seat(&self) -> usize {
        self.game.actor().expect("a pending decision") as usize
    }

    fn step(&mut self, choice: usize, opponents: &[Player]) {
        let seat = self.seat();
        let a = self.legal[choice];
        let t = &mut self.trajectory[seat];
        let n = t.state.len();
        t.state.resize(n + STATE_DIM, 0.0);
        encode_state(&self.game, seat, &mut t.state[n..]);
        let n = t.hist.len();
        t.hist.resize(n + HIST_LEN * TOKEN_DIM, 0);
        encode_history(&self.history, seat, &mut t.hist[n..]);
        t.action.extend_from_slice(&action_code(a));
        t.opp_hand.push(self.game.hand(1 - seat) as i64);
        t.reward.push(0.0);
        self.play(seat as u8, a);
        self.advance(opponents);
    }
}

/// Where a game is: playing on in the pool, waiting to be observed, or handed to the caller.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Running,
    Ready,
    Out,
}

struct Shared {
    opponents: Vec<Player>,
    slots: Vec<Mutex<Slot>>,
    status: Mutex<(Vec<Status>, VecDeque<usize>)>,
    ready: Condvar,
    samples: Mutex<Samples>,
    outcomes: Mutex<Vec<Outcome>>,
    stats: Mutex<Stats>,
}

impl Shared {
    /// Run `work` on game `i` in the pool, then collect what it finished and mark it ready.
    fn spawn(self: &Arc<Self>, i: usize, work: impl FnOnce(&mut Slot, &[Player]) + Send + 'static) {
        let me = Arc::clone(self);
        rayon::spawn(move || {
            {
                let mut slot = me.slots[i].lock().unwrap();
                let t = Instant::now();
                work(&mut slot, &me.opponents);
                slot.stats.busy_ns += nanos(t);
                me.stats.lock().unwrap().add(&std::mem::take(&mut slot.stats));
                if !slot.finished.is_empty() {
                    me.samples.lock().unwrap().append(&mut slot.finished);
                }
                if !slot.outcomes.is_empty() {
                    me.outcomes.lock().unwrap().append(&mut slot.outcomes);
                }
            }
            let mut st = me.status.lock().unwrap();
            st.0[i] = Status::Ready;
            st.1.push_back(i);
            me.ready.notify_all();
        });
    }
}

/// Many games at once. Games play on in a thread pool between the network's decisions,
/// so a slow one (an endgame search, bot4 guessing the last cards) holds up nobody:
/// `observe` hands out only the games that are already waiting for the network.
pub struct VecEnv {
    shared: Arc<Shared>,
}

impl VecEnv {
    /// `games` games at once; each new game picks its opponent from `opponents` at random
    /// and the network's seat at random. Each game has its own random stream, so given the
    /// same choices it plays the same way whatever the batches were. Deals come from a
    /// stream of their own: the decks, opponents and seats of a slot are the same whatever
    /// moves are played.
    pub fn new(games: usize, seed: u64, opponents: Vec<Player>) -> VecEnv {
        VecEnv::with_options(games, seed, opponents, Options::default())
    }

    pub fn with_options(games: usize, seed: u64, opponents: Vec<Player>, options: Options) -> VecEnv {
        assert!(games > 0, "no games");
        assert!(!opponents.is_empty(), "no opponents");
        for p in &opponents {
            if let Player::Bot(l) = p {
                assert!(crate::bots::LEVELS.contains(l), "bot level {l} is not available");
            }
        }
        let slots = (0..games)
            .map(|i| {
                let seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(i as u64);
                Mutex::new(Slot::new(i, seed, &opponents, options))
            })
            .collect();
        let shared = Arc::new(Shared {
            opponents,
            slots,
            status: Mutex::new((vec![Status::Running; games], VecDeque::new())),
            ready: Condvar::new(),
            samples: Mutex::new(Samples::default()),
            outcomes: Mutex::new(Vec::new()),
            stats: Mutex::new(Stats::default()),
        });
        for i in 0..games {
            shared.spawn(i, |slot, opponents| slot.advance(opponents));
        }
        VecEnv { shared }
    }

    pub fn games(&self) -> usize {
        self.shared.slots.len()
    }

    pub fn opponents(&self) -> &[Player] {
        &self.shared.opponents
    }

    /// Pending decisions of at least `min` games (fewer only when fewer games are not
    /// already handed out), waiting for them as needed; every ready game is included.
    pub fn observe(&self, min: usize) -> Observation {
        let ids: Vec<usize> = {
            let mut st = self.shared.status.lock().unwrap();
            let free = st.0.iter().filter(|&&s| s != Status::Out).count();
            let min = min.clamp(1, free.max(1));
            while st.1.len() < min && free > 0 {
                st = self.shared.ready.wait(st).unwrap();
            }
            let ids: Vec<usize> = st.1.drain(..).collect();
            for &i in &ids {
                st.0[i] = Status::Out;
            }
            ids
        };
        let t = Instant::now();
        let n = ids.len();
        let mut obs = Observation {
            ids: ids.iter().map(|&i| i as i64).collect(),
            state: vec![0.0; n * STATE_DIM],
            hist: vec![0; n * HIST_LEN * TOKEN_DIM],
            actions: Vec::new(),
            offsets: Vec::with_capacity(n + 1),
        };
        obs.offsets.push(0);
        for (k, &i) in ids.iter().enumerate() {
            let slot = self.shared.slots[i].lock().unwrap();
            let seat = slot.seat();
            encode_state(&slot.game, seat, &mut obs.state[k * STATE_DIM..(k + 1) * STATE_DIM]);
            let h = HIST_LEN * TOKEN_DIM;
            encode_history(&slot.history, seat, &mut obs.hist[k * h..(k + 1) * h]);
            for &a in &slot.legal {
                obs.actions.extend_from_slice(&action_code(a));
            }
            obs.offsets.push((obs.actions.len() / ACTION_DIM) as i64);
        }
        let mut stats = self.shared.stats.lock().unwrap();
        stats.observe_ns += nanos(t);
        stats.decisions += n as u64;
        obs
    }

    /// Play the chosen moves (an index into each game's legal moves) in the games handed
    /// out by `observe`; they play on in the pool to their next decision.
    pub fn step(&self, ids: &[i64], choices: &[usize]) -> Result<(), String> {
        if ids.len() != choices.len() {
            return Err(format!("{} choices for {} games", choices.len(), ids.len()));
        }
        {
            let mut st = self.shared.status.lock().unwrap();
            for (&i, &c) in ids.iter().zip(choices) {
                let i = usize::try_from(i).ok().filter(|&i| i < st.0.len()).ok_or(format!("no game {i}"))?;
                if st.0[i] != Status::Out {
                    return Err(format!("game {i} is not waiting for a move"));
                }
                let n = self.shared.slots[i].lock().unwrap().legal.len();
                if c >= n {
                    return Err(format!("game {i}: move {c} of {n}"));
                }
            }
            for &i in ids {
                st.0[i as usize] = Status::Running;
            }
        }
        for (&i, &c) in ids.iter().zip(choices) {
            self.shared.spawn(i as usize, move |slot, opponents| slot.step(c, opponents));
        }
        Ok(())
    }

    /// Rollouts from pending decisions of an observation (by id): `tries[k]` are the moves
    /// of decision `ids[k]` to try, as indices into its legal moves; see `search`. The
    /// deals of a decision depend on `seed`, its slot, round and place in the game, not on
    /// what else is in the call. `guess`: 36 logits for every decision, the chance that
    /// the opponent holds each card (`search::Root::guess`); None deals evenly.
    pub fn rollouts(
        &self,
        ids: &[i64],
        tries: &[Vec<usize>],
        deals: usize,
        bouts: u32,
        seed: u64,
        guess: Option<&[f32]>,
    ) -> Result<Rollouts, String> {
        if deals == 0 || bouts == 0 {
            return Err("no deals or no bouts".into());
        }
        if guess.is_some_and(|g| g.len() != ids.len() * 36) {
            return Err(format!("the guess is not 36 values for each of {} games", ids.len()));
        }
        let (mut roots, solve_budget) = self.roots(ids, tries, seed)?;
        if let Some(guess) = guess {
            for (root, logits) in roots.iter_mut().zip(guess.chunks(36)) {
                root.guess = Some(logits.to_vec());
            }
        }
        Ok(Rollouts::new(roots, deals, bouts, solve_budget))
    }

    /// Diagnostics only: `rollouts` with one deal for every decision, the cards as they
    /// really lie (`search::Rollouts::peeking`).
    pub fn rollouts_peeking(&self, ids: &[i64], tries: &[Vec<usize>], bouts: u32) -> Result<Rollouts, String> {
        if bouts == 0 {
            return Err("no bouts".into());
        }
        let (roots, solve_budget) = self.roots(ids, tries, 0)?;
        Ok(Rollouts::peeking(roots, bouts, solve_budget))
    }

    /// The pending decisions `ids` as roots of a search, and the solver's budget.
    fn roots(&self, ids: &[i64], tries: &[Vec<usize>], seed: u64) -> Result<(Vec<Root>, u32), String> {
        if ids.len() != tries.len() {
            return Err(format!("moves to try for {} of {} games", tries.len(), ids.len()));
        }
        let mut roots = Vec::with_capacity(ids.len());
        let mut solve_budget = 0;
        let st = self.shared.status.lock().unwrap();
        for (&i, tries) in ids.iter().zip(tries) {
            let i = usize::try_from(i).ok().filter(|&i| i < st.0.len()).ok_or(format!("no game {i}"))?;
            if st.0[i] != Status::Out {
                return Err(format!("game {i} is not waiting for a move"));
            }
            let slot = self.shared.slots[i].lock().unwrap();
            if let Some(&t) = tries.iter().find(|&&t| t >= slot.legal.len()) {
                return Err(format!("game {i}: move {t} of {}", slot.legal.len()));
            }
            let place = (slot.round as u64) << 32 | slot.history.len() as u64;
            roots.push(Root {
                game: slot.game.clone(),
                history: slot.history.clone(),
                legal: slot.legal.clone(),
                tries: tries.clone(),
                seed: Rng::stream(seed ^ slot.seed, place).next_u64(),
                guess: None,
            });
            solve_budget = slot.options.solve_budget;
        }
        Ok((roots, solve_budget))
    }

    /// For pending decisions of an observation (by id): with one or two cards in the deck,
    /// the value of each legal move, in the observation's order, averaged over every deal
    /// the network's seat cannot rule out (`bots::late_deck_values`); None elsewhere or
    /// when the deals could not be solved. Diagnostics only: this is slow.
    pub fn late_values(&self, ids: &[i64]) -> Vec<Option<Vec<f32>>> {
        use rayon::prelude::*;
        ids.par_iter()
            .map(|&i| {
                let slot = self.shared.slots[i as usize].lock().unwrap();
                let values = crate::bots::late_deck_values(&slot.game)?;
                slot.legal
                    .iter()
                    .map(|a| values.iter().find(|v| v.0 == *a).map(|v| v.1 as f32))
                    .collect::<Option<Vec<f32>>>()
            })
            .collect()
    }

    /// Samples of the games finished since the last call.
    pub fn take_samples(&self) -> Samples {
        std::mem::take(&mut *self.shared.samples.lock().unwrap())
    }

    /// Where the time went since the last call.
    pub fn take_stats(&self) -> Stats {
        std::mem::take(&mut *self.shared.stats.lock().unwrap())
    }

    /// Games finished or abandoned since the last call.
    pub fn take_outcomes(&self) -> Vec<Outcome> {
        std::mem::take(&mut *self.shared.outcomes.lock().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random choices, each game from its own stream so the result does not depend on batching.
    fn run(env: &VecEnv, decisions: usize, min: usize) {
        run_seeded(env, decisions, min, 1000);
    }

    fn run_seeded(env: &VecEnv, decisions: usize, min: usize, choice_seed: u64) {
        let mut rngs: Vec<Rng> = (0..env.games() as u64).map(|i| Rng::new(choice_seed + i)).collect();
        let mut done = 0;
        while done < decisions {
            let obs = env.observe(min);
            let choices: Vec<usize> = obs
                .ids
                .iter()
                .zip(obs.offsets.windows(2))
                .map(|(&i, w)| rngs[i as usize].below((w[1] - w[0]) as usize))
                .collect();
            env.step(&obs.ids, &choices).unwrap();
            done += choices.len();
        }
    }

    #[test]
    fn random_play_gives_consistent_samples() {
        let env = VecEnv::new(16, 3, vec![Player::Net, Player::Bot(1), Player::Bot(4)]);
        run(&env, 6000, 8);
        let s = env.take_samples();
        let outcomes = env.take_outcomes();
        assert!(outcomes.len() > 20, "{} games finished", outcomes.len());
        assert!(outcomes.iter().all(|o| !o.abandoned));
        // Every slot reports its games in order, round after round.
        for g in 0..env.games() {
            let rounds: Vec<u32> = outcomes.iter().filter(|o| o.game == g).map(|o| o.round).collect();
            assert!(rounds.iter().enumerate().all(|(k, &r)| r == k as u32), "slot {g}: {rounds:?}");
        }
        assert_eq!(s.state.len(), s.len() * STATE_DIM);
        assert_eq!(s.hist.len(), s.len() * HIST_LEN * TOKEN_DIM);
        assert_eq!(s.action.len(), s.len() * ACTION_DIM);
        assert_eq!(s.opp_hand.len(), s.len());
        assert!(s.opp_hand.iter().all(|&h| h != 0 && h >> 36 == 0));
        assert!(s.reward.iter().all(|r| [-1.0, 0.0, 1.0].contains(r)));
        // Random play against bot4 loses most games.
        let vs4: Vec<_> = outcomes.iter().filter(|o| o.opponent == 2).collect();
        let lost = vs4.iter().filter(|o| o.result == -1).count();
        assert!(lost * 2 > vs4.len(), "lost {lost} of {}", vs4.len());
    }

    #[test]
    fn every_decision_has_a_choice() {
        let env = VecEnv::new(32, 9, vec![Player::Net]);
        let obs = env.observe(32);
        assert_eq!(obs.ids.len(), 32);
        assert_eq!(obs.offsets.len(), 33);
        assert!(obs.offsets.windows(2).all(|w| w[1] - w[0] >= 2));
        assert_eq!(obs.actions.len() as i64, obs.offsets[32] * ACTION_DIM as i64);
        // Games handed out cannot be observed again, nor stepped twice.
        assert!(env.step(&obs.ids[..1], &[0]).is_ok());
        assert!(env.step(&obs.ids[..1], &[0]).is_err());
    }

    /// Outcomes by (slot, round) and every sample, after `decisions` random choices.
    fn play_all(options: Options, opponents: Vec<Player>, decisions: usize) -> (Vec<Outcome>, Samples, Stats) {
        let env = VecEnv::with_options(32, 21, opponents, options);
        run(&env, decisions, 32);
        env.observe(32); // let every game reach its next decision
        let mut outcomes = env.take_outcomes();
        outcomes.sort_by_key(|o| (o.game, o.round));
        (outcomes, env.take_samples(), env.take_stats())
    }

    #[test]
    fn solving_at_empty_deck_gives_the_same_games() {
        // Both seats play the endgame exactly, so solving once gives the result playing out
        // would; the random streams do not depend on endgame play, so the next deals match.
        let opponents = vec![Player::Net, Player::Bot(4)];
        let (a, sa, played) = play_all(Options::default(), opponents.clone(), 4000);
        let (b, sb, solved) = play_all(Options { solve_at_empty: true, ..Options::default() }, opponents, 4000);
        assert!(solved.solves > 50, "{} solves", solved.solves);
        assert_eq!(played.solves, 0);
        assert!(solved.endgame_moves * 3 < played.endgame_moves, "{solved:?} vs {played:?}");
        let n = a.len().min(b.len());
        assert!(n > 50);
        let key = |o: &Outcome| (o.game, o.round, o.opponent, o.result);
        let differ = a[..n].iter().zip(&b[..n]).filter(|(x, y)| key(x) != key(y)).count();
        assert_eq!(differ, 0, "{differ} of {n} games differ");
        // Samples: the same decisions with the same rewards (finished games may come in a different order).
        let rows = |s: &Samples| {
            let mut v: Vec<(Vec<u32>, Vec<i64>, i64)> = (0..s.len())
                .map(|i| {
                    let st = s.state[i * STATE_DIM..(i + 1) * STATE_DIM].iter().map(|x| x.to_bits()).collect();
                    (st, s.hist[i * HIST_LEN * TOKEN_DIM..(i + 1) * HIST_LEN * TOKEN_DIM].to_vec(), s.reward[i] as i64)
                })
                .collect();
            v.sort();
            v
        };
        let (ra, rb) = (rows(&sa), rows(&sb));
        let common = ra.iter().filter(|r| rb.binary_search(r).is_ok()).count();
        assert_eq!((common, ra.len()), (rb.len(), rb.len()), "samples in common");
    }

    #[test]
    fn games_against_bot1_and_bot5_can_end_at_empty_deck() {
        let solve = Options { solve_at_empty: true, ..Options::default() };
        // bot5 plays the endgame exactly, like bot4.
        let (_, _, s) = play_all(solve, vec![Player::Bot(5)], 2000);
        assert!(s.solves > 20 && s.endgame_moves < s.solves * 3, "{s:?}");
        // bot1 does not: its games are played out unless asked.
        let (_, _, played) = play_all(solve, vec![Player::Bot(1)], 2000);
        assert_eq!(played.solves, 0);
        let (o, _, cut) = play_all(Options { solve_vs_bot1: true, ..solve }, vec![Player::Bot(1)], 2000);
        assert!(cut.solves > 50, "{cut:?}");
        assert!(cut.endgame_moves * 3 < played.endgame_moves, "{cut:?} vs {played:?}");
        assert!(o.len() > 50);
    }

    #[test]
    fn a_failed_solve_is_tried_again_next_bout() {
        // A small budget makes many solves fail.
        let tight = Options { solve_at_empty: true, solve_budget: 2_000, ..Options::default() };
        let (_, _, out) = play_all(tight, vec![Player::Net], 3000);
        let (o, s, retry) = play_all(Options { retry_solve: true, ..tight }, vec![Player::Net], 3000);
        assert!(out.solves_failed > 20, "{out:?}");
        // Retrying: more solves (the same game more than once), fewer searched endgame moves.
        assert!(retry.solves > out.solves && retry.solves_failed > out.solves_failed, "{retry:?} vs {out:?}");
        assert!(retry.endgame_ns * 2 < out.endgame_ns, "{retry:?} vs {out:?}");
        assert!(o.len() > 20 && s.len() > 500, "{} outcomes, {} samples", o.len(), s.len());
    }

    #[test]
    fn the_network_can_play_the_endgame() {
        let deck = |obs: &Observation, k: usize| obs.state[k * STATE_DIM + 8 * 36 + 4];
        let options = Options { net_endgame: true, solve_at_empty: true, ..Options::default() };
        let env = VecEnv::with_options(32, 5, vec![Player::Net, Player::Bot(1)], options);
        let mut rngs: Vec<Rng> = (0..32).map(|i| Rng::new(500 + i)).collect();
        let mut empty = 0;
        for _ in 0..300 {
            let obs = env.observe(16);
            empty += (0..obs.ids.len()).filter(|&k| deck(&obs, k) == 0.0).count();
            let choices: Vec<usize> = obs
                .ids
                .iter()
                .zip(obs.offsets.windows(2))
                .map(|(&i, w)| rngs[i as usize].below((w[1] - w[0]) as usize))
                .collect();
            env.step(&obs.ids, &choices).unwrap();
        }
        assert!(empty > 100, "only {empty} decisions with the deck empty");
        let stats = env.take_stats();
        assert_eq!((stats.endgame_moves, stats.solves), (0, 0), "{stats:?}");
        assert!(env.take_outcomes().len() > 20);
        // By default the network's seat plays bot4's endgame: no decision with the deck empty.
        let env = VecEnv::new(32, 5, vec![Player::Net]);
        for _ in 0..300 {
            let obs = env.observe(16);
            assert!((0..obs.ids.len()).all(|k| deck(&obs, k) > 0.0));
            env.step(&obs.ids, &vec![0; obs.ids.len()]).unwrap();
        }
    }

    /// (slot, round) and (deal, network's seat, opponent) of every finished game, in order.
    type Dealt = ((usize, u32), (u64, u8, usize));

    fn dealt(options: Options, opponents: Vec<Player>, choice_seed: u64, decisions: usize) -> Vec<Dealt> {
        let env = VecEnv::with_options(16, 33, opponents, options);
        run_seeded(&env, decisions, 16, choice_seed);
        env.observe(16);
        let mut v: Vec<Dealt> =
            env.take_outcomes().iter().map(|o| ((o.game, o.round), (o.deal, o.seat, o.opponent))).collect();
        v.sort();
        v
    }

    fn find(v: &[Dealt], key: (usize, u32)) -> Option<(u64, u8, usize)> {
        v.binary_search_by_key(&key, |e| e.0).ok().map(|i| v[i].1)
    }

    #[test]
    fn deals_do_not_depend_on_the_moves() {
        // bot4 guesses the last cards of the deck at random, more or fewer times as the game
        // goes; the next deals must not move with it.
        let opponents = vec![Player::Bot(4), Player::Bot(1)];
        let a = dealt(Options::default(), opponents.clone(), 1000, 3000);
        let b = dealt(Options::default(), opponents, 2000, 3000);
        let common: Vec<_> = a.iter().filter_map(|&(key, x)| find(&b, key).map(|y| (key, x, y))).collect();
        let later = common.iter().filter(|(key, ..)| key.1 >= 3).count();
        assert!(later > 30, "{later} games of round 3 and later to compare");
        let differ = common.iter().filter(|(_, x, y)| x != y).count();
        assert_eq!(differ, 0, "{differ} of {} deals differ", common.len());
    }

    /// Decisions handed to the network with one or two cards in the deck, of all handed out.
    fn late_decisions(options: Options) -> (usize, usize, Stats) {
        let env = VecEnv::with_options(32, 5, vec![Player::Bot(1)], options);
        let mut rng = Rng::new(77);
        let (mut late, mut all) = (0, 0);
        while all < 6000 {
            let obs = env.observe(32);
            // The deck size is the first scalar of the state, after the card sets and the trump suit.
            let decks = obs.state.chunks(STATE_DIM).map(|s| (s[STATE_DIM - 10] * 24.0).round() as usize);
            late += decks.filter(|d| (1..=LATE_DECK).contains(d)).count();
            all += obs.ids.len();
            let choices: Vec<usize> = obs.offsets.windows(2).map(|w| rng.below((w[1] - w[0]) as usize)).collect();
            env.step(&obs.ids, &choices).unwrap();
        }
        (late, all, env.take_stats())
    }

    #[test]
    fn rollouts_start_from_the_pending_decisions() {
        use crate::search::Values;
        // Random choices and values: what the rollouts return for a decision.
        let values = |env: &VecEnv, ids: &[i64], tries: &[Vec<usize>]| -> Values {
            let mut r = env.rollouts(ids, tries, 3, 1, 5, None).unwrap();
            let mut rng = Rng::new(11);
            loop {
                let b = r.observe();
                if b.offsets.len() == 1 {
                    return r.values();
                }
                let choices: Vec<usize> = b.offsets.windows(2).map(|w| rng.below((w[1] - w[0]) as usize)).collect();
                r.step(&choices, &vec![0.25; choices.len()]).unwrap();
            }
        };
        let env = VecEnv::new(8, 3, vec![Player::Bot(1)]);
        run(&env, 40, 8);
        let obs = env.observe(8);
        let tries: Vec<Vec<usize>> = obs.offsets.windows(2).map(|w| (0..(w[1] - w[0]) as usize).collect()).collect();
        let all = values(&env, &obs.ids, &tries);
        let moves: usize = tries.iter().map(Vec::len).sum();
        assert!(all.value.len() >= moves && all.value.len() <= 3 * moves);
        // One decision alone gets the same deals and so the same values as in the crowd.
        let alone = values(&env, &obs.ids[2..3], &tries[2..3]);
        let of_2: Vec<f32> = (0..all.value.len()).filter(|&i| all.root[i] == 2).map(|i| all.value[i]).collect();
        assert_eq!(alone.value.len(), of_2.len());
        // The games themselves are untouched: they go on from the same decisions.
        let again = env.rollouts(&obs.ids, &tries, 3, 1, 5, None).unwrap();
        assert_eq!(again.len(), env.rollouts(&obs.ids, &tries, 3, 1, 5, None).unwrap().len());
        env.step(&obs.ids, &vec![0; obs.ids.len()]).unwrap();
        // Not for games that are playing on, nor for moves that are not there.
        assert!(env.rollouts(&obs.ids[..1], &tries[..1], 3, 1, 5, None).is_err());
        let obs = env.observe(8);
        assert!(env.rollouts(&obs.ids[..1], &[vec![99]], 3, 1, 5, None).is_err());
        assert!(env.rollouts(&obs.ids[..1], &[vec![0]], 0, 1, 5, None).is_err());
        assert!(env.rollouts_peeking(&obs.ids[..1], &[vec![0]], 0).is_err());
        // A guess: 36 logits a decision.
        assert!(env.rollouts(&obs.ids[..2], &vec![vec![0]; 2], 3, 1, 5, Some(&[0.0; 72])).is_ok());
        assert!(env.rollouts(&obs.ids[..2], &vec![vec![0]; 2], 3, 1, 5, Some(&[0.0; 36])).is_err());
        // Peeking: one deal a move.
        assert_eq!(env.rollouts_peeking(&obs.ids[..3], &vec![vec![0]; 3], 1).unwrap().len(), 3);
    }

    #[test]
    fn late_search_plays_the_last_cards_of_the_deck() {
        let (late, all, stats) = late_decisions(Options::default());
        assert!(late * 20 > all, "the network decides with one or two cards in the deck: {late} of {all}");
        assert_eq!(stats.late_searches, 0);
        let (late, all, stats) = late_decisions(Options { late_search: true, ..Options::default() });
        // The network is asked only where the search gave no move.
        assert!(stats.late_moves > 300, "{} moves by the search", stats.late_moves);
        assert!(late as u64 <= stats.late_searches - stats.late_moves, "{late} late decisions of {all}");
        // Random play piles up big hands, which the search gives up on more often than real play.
        assert!(
            late * 4 < stats.late_moves as usize,
            "{late} late decisions, {} moves by the search",
            stats.late_moves
        );
    }

    #[test]
    fn mirrored_deals_come_in_pairs() {
        let opponents = vec![Player::Bot(1), Player::Bot(5)];
        let mirrored = dealt(Options { mirror: true, ..Options::default() }, opponents.clone(), 1000, 4000);
        let plain = dealt(Options::default(), opponents, 1000, 2000);
        let (mut pairs, mut matched) = (0, 0);
        for &((game, round), (deal, seat, opponent)) in mirrored.iter().filter(|e| e.0.1 % 2 == 0) {
            let Some(second) = find(&mirrored, (game, round + 1)) else { continue };
            assert_eq!(second, (deal, 1 - seat, opponent), "slot {game}, rounds {round} and {}", round + 1);
            pairs += 1;
            // Pair k of a slot is its deal k without mirroring.
            if let Some(same) = find(&plain, (game, round / 2)) {
                assert_eq!(same, (deal, seat, opponent));
                matched += 1;
            }
            // The next pair is another deal.
            if let Some(next) = find(&mirrored, (game, round + 2)) {
                assert_ne!(next.0, deal);
            }
        }
        assert!(pairs > 30 && matched > 30, "{pairs} pairs, {matched} matched");
    }

    #[test]
    fn batching_does_not_change_the_games() {
        // Every game sees the same choices whatever the batches, so it plays the same.
        let play = |min: usize| {
            let env = VecEnv::new(8, 11, vec![Player::Net, Player::Bot(1)]);
            let mut rngs: Vec<Rng> = (0..8).map(|i| Rng::new(1000 + i)).collect();
            let mut per_game: Vec<Vec<i64>> = vec![Vec::new(); 8];
            for _ in 0..2000 {
                let obs = env.observe(min);
                let choices: Vec<usize> = obs
                    .ids
                    .iter()
                    .zip(obs.offsets.windows(2))
                    .map(|(&i, w)| rngs[i as usize].below((w[1] - w[0]) as usize))
                    .collect();
                for (k, &i) in obs.ids.iter().enumerate() {
                    per_game[i as usize].extend_from_slice(
                        &obs.state[k * STATE_DIM..][..STATE_DIM].iter().map(|&x| (x * 24.0) as i64).collect::<Vec<_>>(),
                    );
                }
                env.step(&obs.ids, &choices).unwrap();
            }
            per_game
        };
        let (a, b) = (play(1), play(8));
        for (x, y) in a.iter().zip(&b) {
            let n = x.len().min(y.len());
            assert!(n >= 20 * STATE_DIM, "too few decisions to compare");
            assert_eq!(x[..n], y[..n]);
        }
    }
}
