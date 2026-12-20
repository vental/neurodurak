//! Rollouts for the network's decisions before the last cards of the deck.
//!
//! For a decision of the network: deal the cards its seat cannot see at random several
//! times (the opponent's hidden cards and the order of the deck), try the candidate moves
//! in every such deal, and play each on with the network deciding for both seats, each
//! from what that seat sees, until the bout is over and the deciding seat is to move
//! again. There the network values the position for that seat; once the deck is gone the
//! exact solver does. The caller averages over the deals. Every move of a decision is
//! tried in the same deals, so two moves can be compared deal by deal.
//!
//! A rollout never ends on the opponent's move: the network would value that position
//! from what the opponent sees, and what only the deciding seat knows, its own hand,
//! would be lost. (Measured: ending at the first move of the next bout whoever makes it,
//! the search prefers moves that keep the lead and loses 23 p.p. against bot5.)
//!
//! The deals come from what the deciding seat knows and a seed, never from the cards
//! the opponent really holds. By default every deal it cannot rule out is as likely as
//! any other; with a guess (`Root::guess`, the network's guess of the opponent's hand)
//! the cards the opponent is thought to hold are dealt to it more often.
//!
//! ```text
//! let mut r = env.rollouts(&obs.ids, &tries, 16, 1, seed)?;
//! loop {
//!     let batch = r.observe();
//!     if batch.offsets.len() == 1 { break; }
//!     // for every row: the best move by the network and its value
//!     r.step(&choices, &values)?;
//! }
//! let values = r.values();
//! ```

use crate::cards::{Card, CardSet, bit, cards_of};
use crate::counting::unseen;
use crate::encode::{ACTION_DIM, HIST_LEN, STATE_DIM, TOKEN_DIM, Token, action_code, encode_history, encode_state};
use crate::endgame::{SolveOptions, solve_endgame};
use crate::game::{Action, Game, Phase};
use crate::rng::Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// A loop over independent items: the first form with threads (the `parallel` feature),
/// the second without. Both do the same work in the same order for every item.
#[cfg(feature = "parallel")]
macro_rules! each {
    ($parallel:expr, $serial:expr) => {
        $parallel
    };
}
#[cfg(not(feature = "parallel"))]
macro_rules! each {
    ($parallel:expr, $serial:expr) => {
        $serial
    };
}

/// A decision to search from: a two-player game waiting for a move with a choice.
pub struct Root {
    pub game: Game,
    pub history: Vec<Token>,
    /// Legal moves of the decision, in the observation's order.
    pub legal: Vec<Action>,
    /// The moves to try: indices into `legal`.
    pub tries: Vec<usize>,
    /// Seed of this decision's deals.
    pub seed: u64,
    /// For every card (36 values), the logit of the chance that the opponent holds it, as
    /// the deciding seat guesses; only the cards that seat has not seen are looked at.
    /// None: every deal is as likely as any other.
    pub guess: Option<Vec<f32>>,
}

/// Positions waiting for the network, in flat arrays like `env::Observation`.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    /// `rows * STATE_DIM`
    pub state: Vec<f32>,
    /// `rows * HIST_LEN * TOKEN_DIM`
    pub hist: Vec<i64>,
    /// `total moves * ACTION_DIM`: legal moves of all rows, row after row.
    pub actions: Vec<i64>,
    /// `rows + 1`: the moves of row i are rows `offsets[i]..offsets[i + 1]` of `actions`.
    pub offsets: Vec<i64>,
    /// `rows`: true where the rollout ends here and only the value of the position is
    /// wanted (the best move's value); false where the best move is played.
    pub leaf: Vec<bool>,
}

/// What the rollouts found: one entry per decision, move tried and deal.
#[derive(Clone, Debug, Default)]
pub struct Values {
    /// Index of the decision among those given to `Rollouts::new`.
    pub root: Vec<u32>,
    /// The move tried: an index into that decision's legal moves.
    pub action: Vec<u32>,
    /// The deal, the same for every move of a decision.
    pub deal: Vec<u32>,
    /// For the deciding seat, from -1 (durak) to +1 (win).
    pub value: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// The network chooses a move.
    Decide,
    /// The network values the position, the rollout ends.
    Leaf,
    Done(f32),
}

struct Sub {
    root: u32,
    action: u32,
    deal: u32,
    /// The deciding seat of the root: values are for it.
    seat: u8,
    /// The rollout ends at the first move of `seat` in a bout after this one.
    last_bout: u32,
    game: Game,
    history: Vec<Token>,
    legal: Vec<Action>,
    state: State,
    /// The deck is gone and the position was too big for the solver.
    unsolved: bool,
}

impl Sub {
    fn play(&mut self, seat: u8, a: Action) {
        let new_bout = self.game.phase() == Phase::Attack && self.game.table().is_empty();
        self.history.push(Token { seat, action: a, new_bout });
        self.game.act(seat, a).expect("legal move");
    }

    fn value_for_root(&self, actor: u8, value: f32) -> f32 {
        if actor == self.seat { value } else { -value }
    }

    /// Play on until the network is needed or the value is known.
    fn advance(&mut self, solve_budget: u32) {
        loop {
            let Some(actor) = self.game.actor() else {
                let v = match self.game.durak() {
                    None => 0.0,
                    Some(d) if d == self.seat => -1.0,
                    Some(_) => 1.0,
                };
                self.state = State::Done(v);
                return;
            };
            if self.game.deck_count() == 0 && !self.unsolved {
                // Nothing is hidden any more: the exact value.
                let theirs = self.game.hand(1 - actor as usize);
                let opts = SolveOptions { budget: solve_budget, ..SolveOptions::default() };
                if let Some(s) = solve_endgame(&self.game, actor, theirs, &opts) {
                    self.state = State::Done(self.value_for_root(actor, s.value.signum() as f32));
                    return;
                }
                // Too big to solve: the network's value at the seat's next move, wherever in
                // the bout that is, and no more tries to solve on the way there.
                self.unsolved = true;
            }
            let ends = actor == self.seat && (self.unsolved || self.game.bout_no() > self.last_bout);
            self.game.legal_actions(&mut self.legal);
            if ends {
                self.state = State::Leaf;
                return;
            }
            if self.legal.len() > 1 {
                self.state = State::Decide;
                return;
            }
            let a = self.legal[0];
            self.play(actor, a);
        }
    }
}

/// Uniform in (0, 1).
fn unit(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Put `hidden` of `cards` first, drawn by the guess: card c is in with chance
/// sigmoid(logits[c] + shift) independently of the others, given that exactly `hidden`
/// are in; the shift makes `hidden` the expected number.
fn draw_hand(cards: &mut [Card], hidden: usize, logits: &[f32], rng: &mut Rng) {
    if hidden == 0 || hidden >= cards.len() {
        return;
    }
    let chance = |c: Card, shift: f64| 1.0 / (1.0 + (-(logits[c as usize] as f64 + shift)).exp());
    let (mut low, mut high) = (-60.0, 60.0);
    for _ in 0..50 {
        let mid = (low + high) / 2.0;
        let expected: f64 = cards.iter().map(|&c| chance(c, mid)).sum();
        if expected < hidden as f64 { low = mid } else { high = mid }
    }
    let shift = (low + high) / 2.0;
    let mut held = vec![false; cards.len()];
    let mut found = false;
    for _ in 0..64 {
        for (h, &c) in held.iter_mut().zip(cards.iter()) {
            *h = unit(rng) < chance(c, shift);
        }
        if held.iter().filter(|&&h| h).count() == hidden {
            found = true;
            break;
        }
    }
    if !found {
        // Rare: the highest `hidden` logits with Gumbel noise, nearly the same law.
        let mut keyed: Vec<(f64, usize)> =
            cards.iter().enumerate().map(|(i, &c)| (logits[c as usize] as f64 - (-unit(rng).ln()).ln(), i)).collect();
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
        held.fill(false);
        keyed.iter().take(hidden).for_each(|&(_, i)| held[i] = true);
    }
    let (mut hand, mut rest): (Vec<Card>, Vec<Card>) = (Vec::new(), Vec::new());
    for (&c, &h) in cards.iter().zip(&held) {
        if h { hand.push(c) } else { rest.push(c) }
    }
    cards[..hidden].copy_from_slice(&hand);
    cards[hidden..].copy_from_slice(&rest);
}

/// The hidden cards as `seat` may think they lie, `deals` times: the opponent's hand and
/// the deck. One deal when nothing is left to guess; none when the counts do not add up.
/// `guess`: see `Root::guess`.
fn deals(g: &Game, seat: usize, deals: usize, rng: &mut Rng, guess: Option<&[f32]>) -> Vec<(CardSet, Vec<Card>)> {
    let opp = 1 - seat;
    let mut unseen: Vec<Card> = cards_of(unseen(g, seat)).collect();
    let known = g.known(opp);
    let Some(hidden) = (g.hand(opp).count_ones() as usize).checked_sub(known.count_ones() as usize) else {
        return Vec::new();
    };
    // The face-up trump is the bottom of the deck; the unseen cards fill the rest.
    let above = g.deck_count().saturating_sub(1);
    if unseen.len() != hidden + above {
        return Vec::new();
    }
    let n = if above == 0 || hidden == 0 && above == 1 { 1 } else { deals };
    (0..n)
        .map(|_| {
            rng.shuffle(&mut unseen);
            if let Some(logits) = guess {
                draw_hand(&mut unseen, hidden, logits, rng);
            }
            let theirs = unseen[..hidden].iter().fold(known, |m, &c| m | bit(c));
            let mut deck: Vec<Card> = g.deck().first().copied().into_iter().collect();
            deck.extend_from_slice(&unseen[hidden..]);
            (theirs, deck)
        })
        .collect()
}

/// Rollouts of many decisions at once; see the module's description.
pub struct Rollouts {
    subs: Vec<Sub>,
    /// Rows of the last `observe`: indices into `subs`.
    pending: Vec<usize>,
    solve_budget: u32,
}

impl Rollouts {
    /// `deals` deals of the hidden cards for every decision, each move in `Root::tries`
    /// tried in every one; a rollout goes on until `bouts` bouts are over, counting the
    /// one the decision is in, and the deciding seat is to move. `solve_budget`: positions
    /// the solver may visit once the deck is gone.
    pub fn new(roots: Vec<Root>, deals_each: usize, bouts: u32, solve_budget: u32) -> Rollouts {
        Rollouts::start(roots, Some(deals_each), bouts, solve_budget)
    }

    /// For diagnostics only: one deal for every decision, the cards as they really lie.
    /// What the rollouts would say if the seat could see through the cards.
    pub fn peeking(roots: Vec<Root>, bouts: u32, solve_budget: u32) -> Rollouts {
        Rollouts::start(roots, None, bouts, solve_budget)
    }

    fn start(roots: Vec<Root>, deals_each: Option<usize>, bouts: u32, solve_budget: u32) -> Rollouts {
        assert!(deals_each != Some(0) && bouts > 0, "no deals or no bouts");
        let mut subs: Vec<Sub> = Vec::new();
        for (r, root) in roots.iter().enumerate() {
            assert_eq!(root.game.players, 2, "rollouts are for two players");
            let seat = root.game.actor().expect("a pending decision");
            let mut rng = Rng::new(root.seed);
            let dealt = match deals_each {
                Some(n) => deals(&root.game, seat as usize, n, &mut rng, root.guess.as_deref()),
                None => vec![(root.game.hand(1 - seat as usize), root.game.deck().to_vec())],
            };
            for &t in &root.tries {
                let a = root.legal[t];
                for (d, (theirs, deck)) in dealt.iter().enumerate() {
                    let mut sub = Sub {
                        root: r as u32,
                        action: t as u32,
                        deal: d as u32,
                        seat,
                        last_bout: root.game.bout_no() + bouts - 1,
                        game: root.game.with_hidden(1 - seat as usize, *theirs, deck.clone()),
                        history: root.history.clone(),
                        legal: Vec::new(),
                        state: State::Decide,
                        unsolved: false,
                    };
                    sub.play(seat, a);
                    subs.push(sub);
                }
            }
        }
        each!(subs.par_iter_mut(), subs.iter_mut()).for_each(|s| s.advance(solve_budget));
        Rollouts { subs, pending: Vec::new(), solve_budget }
    }

    /// How many positions were set up: decisions x moves tried x deals.
    pub fn len(&self) -> usize {
        self.subs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.subs.is_empty()
    }

    /// The positions waiting for the network; no rows when every rollout is over.
    pub fn observe(&mut self) -> Batch {
        self.pending = (0..self.subs.len()).filter(|&i| !matches!(self.subs[i].state, State::Done(_))).collect();
        let n = self.pending.len();
        let h = HIST_LEN * TOKEN_DIM;
        let mut batch = Batch {
            state: vec![0.0; n * STATE_DIM],
            hist: vec![0; n * h],
            actions: Vec::new(),
            offsets: Vec::with_capacity(n + 1),
            leaf: Vec::with_capacity(n),
        };
        let subs = &self.subs;
        let rows = each!(
            self.pending.par_iter().zip(batch.state.par_chunks_mut(STATE_DIM)).zip(batch.hist.par_chunks_mut(h)),
            self.pending.iter().zip(batch.state.chunks_mut(STATE_DIM)).zip(batch.hist.chunks_mut(h))
        );
        rows.for_each(|((&i, state), hist)| {
            let sub = &subs[i];
            let actor = sub.game.actor().expect("a pending position") as usize;
            encode_state(&sub.game, actor, state);
            encode_history(&sub.history, actor, hist);
        });
        batch.offsets.push(0);
        for &i in &self.pending {
            let sub = &self.subs[i];
            for &a in &sub.legal {
                batch.actions.extend_from_slice(&action_code(a));
            }
            batch.offsets.push((batch.actions.len() / ACTION_DIM) as i64);
            batch.leaf.push(sub.state == State::Leaf);
        }
        batch
    }

    /// For every row of the last `observe`: the best move by the network (an index into
    /// the row's moves) and its value for the seat to act. A leaf takes the value (it is
    /// always the deciding seat's move), the others play the move and go on.
    pub fn step(&mut self, choices: &[usize], values: &[f32]) -> Result<(), String> {
        let n = self.pending.len();
        if choices.len() != n || values.len() != n {
            return Err(format!("{} choices and {} values for {n} rows", choices.len(), values.len()));
        }
        let mut orders: Vec<Option<(usize, f32)>> = vec![None; self.subs.len()];
        for (k, &i) in self.pending.iter().enumerate() {
            let moves = self.subs[i].legal.len();
            if choices[k] >= moves {
                return Err(format!("row {k}: move {} of {moves}", choices[k]));
            }
            orders[i] = Some((choices[k], values[k]));
        }
        self.pending.clear();
        let budget = self.solve_budget;
        each!(self.subs.par_iter_mut().zip(orders.par_iter()), self.subs.iter_mut().zip(orders.iter())).for_each(
            |(sub, order)| {
                let Some((choice, value)) = *order else { return };
                let actor = sub.game.actor().expect("a pending position");
                if sub.state == State::Leaf {
                    debug_assert_eq!(actor, sub.seat, "a leaf is the deciding seat's move");
                    sub.state = State::Done(value);
                } else {
                    let a = sub.legal[choice];
                    sub.play(actor, a);
                    sub.advance(budget);
                }
            },
        );
        Ok(())
    }

    /// The values of the rollouts that are over (all of them once `observe` gives no rows).
    pub fn values(&self) -> Values {
        let mut v = Values::default();
        for sub in &self.subs {
            if let State::Done(value) = sub.state {
                v.root.push(sub.root);
                v.action.push(sub.action);
                v.deal.push(sub.deal);
                v.value.push(value);
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Rules;

    /// A game played at random to a decision with a choice and `deck` cards in the deck,
    /// with its history.
    fn position(seed: u64, deck: std::ops::RangeInclusive<usize>) -> (Game, Vec<Token>, Vec<Action>) {
        let mut rng = Rng::new(seed);
        loop {
            let mut cards = crate::cards::new_deck();
            rng.shuffle(&mut cards);
            let mut g = Game::new(2, Rules::default(), cards, false).unwrap();
            let mut history = Vec::new();
            let mut legal = Vec::new();
            let stop = 4 + rng.below(20);
            for moves in 0.. {
                let Some(actor) = g.actor() else { break };
                g.legal_actions(&mut legal);
                if moves >= stop && legal.len() > 1 && deck.contains(&g.deck_count()) {
                    return (g, history, legal);
                }
                let a = legal[rng.below(legal.len())];
                let new_bout = g.phase() == Phase::Attack && g.table().is_empty();
                history.push(Token { seat: actor, action: a, new_bout });
                g.act(actor, a).unwrap();
            }
        }
    }

    fn root(seed: u64, deck: std::ops::RangeInclusive<usize>) -> Root {
        let (game, history, legal) = position(seed, deck);
        let tries = (0..legal.len()).collect();
        Root { game, history, legal, tries, seed: 1000 + seed, guess: None }
    }

    /// Run the rollouts with random moves and values; the batches seen on the way.
    fn run(r: &mut Rollouts, seed: u64) -> usize {
        let mut rng = Rng::new(seed);
        let mut batches = 0;
        loop {
            let b = r.observe();
            let rows = b.offsets.len() - 1;
            if rows == 0 {
                return batches;
            }
            assert_eq!(b.state.len(), rows * STATE_DIM);
            assert_eq!(b.leaf.len(), rows);
            assert!(b.offsets.windows(2).all(|w| w[1] > w[0]), "a row without moves");
            let choices: Vec<usize> = b.offsets.windows(2).map(|w| rng.below((w[1] - w[0]) as usize)).collect();
            let values: Vec<f32> = (0..rows).map(|_| rng.below(201) as f32 / 100.0 - 1.0).collect();
            r.step(&choices, &values).unwrap();
            batches += 1;
            assert!(batches < 1000, "rollouts do not end");
        }
    }

    #[test]
    fn deals_keep_what_the_seat_knows() {
        for seed in 0..200 {
            let (g, ..) = position(seed, if seed % 4 == 0 { 0..=2 } else { 0..=24 });
            let seat = g.actor().unwrap() as usize;
            let opp = 1 - seat;
            // Every other position with a guess, here a random one.
            let mut noise = Rng::new(seed);
            let guess: Vec<f32> = (0..36).map(|_| noise.below(800) as f32 / 100.0 - 4.0).collect();
            let guess = (seed % 2 == 1).then_some(&guess[..]);
            let dealt = deals(&g, seat, 8, &mut Rng::new(seed), guess);
            assert!(!dealt.is_empty(), "seed {seed}: the counts do not add up");
            let hidden = unseen(&g, seat);
            for (theirs, deck) in &dealt {
                assert_eq!(theirs.count_ones(), g.hand(opp).count_ones());
                assert_eq!(theirs & g.known(opp), g.known(opp));
                assert_eq!(theirs & !(g.known(opp) | hidden), 0, "a card the seat has seen elsewhere");
                assert_eq!(deck.len(), g.deck_count());
                assert_eq!(deck.first(), g.deck().first());
                let above = deck.iter().skip(1).fold(0, |m, &c| m | bit(c));
                assert_eq!(above & theirs, 0);
                assert_eq!((above | theirs) & hidden, hidden, "an unseen card is nowhere");
                g.with_hidden(opp, *theirs, deck.clone());
            }
            if g.deck_count() > 2 {
                assert!(dealt.iter().any(|d| d != &dealt[0]), "seed {seed}: every deal is the same");
            }
        }
    }

    #[test]
    fn deals_do_not_depend_on_the_hidden_cards() {
        // Deal the hidden cards another way: the seat sees the same, so it must guess the same.
        for seed in 0..100 {
            let (g, ..) = position(seed, 3..=24);
            let seat = g.actor().unwrap() as usize;
            let other = deals(&g, seat, 1, &mut Rng::new(77 + seed), None).remove(0);
            let twin = g.with_hidden(1 - seat, other.0, other.1);
            let guess: Vec<f32> = (0..36).map(|c| (c % 5) as f32 - 2.0).collect();
            let guess = (seed % 2 == 1).then_some(&guess[..]);
            let a = deals(&g, seat, 6, &mut Rng::new(seed), guess);
            let b = deals(&twin, seat, 6, &mut Rng::new(seed), guess);
            assert_eq!(a, b, "seed {seed}");
        }
    }

    #[test]
    fn deals_follow_the_guess() {
        let mut checked = 0;
        for seed in 0..40 {
            let (g, ..) = position(seed, 6..=24);
            let seat = g.actor().unwrap() as usize;
            let opp = 1 - seat;
            let hidden_cards: Vec<Card> = cards_of(unseen(&g, seat)).collect();
            let hidden = (g.hand(opp) & !g.known(opp)).count_ones() as usize;
            if hidden < 2 || hidden_cards.len() < hidden + 4 {
                continue;
            }
            checked += 1;
            // How often each unseen card is dealt to the opponent in 4000 deals.
            let share = |guess: &[f32]| -> Vec<f64> {
                let dealt = deals(&g, seat, 4000, &mut Rng::new(seed), Some(guess));
                hidden_cards
                    .iter()
                    .map(|&c| dealt.iter().filter(|d| d.0 & bit(c) != 0).count() as f64 / 4000.0)
                    .collect()
            };
            let even = hidden as f64 / hidden_cards.len() as f64;
            // The same logit for every card: as without a guess.
            assert!(share(&[0.7; 36]).iter().all(|s| (s - even).abs() < 0.04), "seed {seed}");
            // One card surely held, one surely not, one likely: always, never, more often.
            let (sure, never, likely) = (hidden_cards[0], hidden_cards[1], hidden_cards[2]);
            let mut guess = vec![0.0; 36];
            guess[sure as usize] = 30.0;
            guess[never as usize] = -30.0;
            guess[likely as usize] = 1.5;
            let s = share(&guess);
            assert_eq!((s[0], s[1]), (1.0, 0.0), "seed {seed}");
            assert!(s[2] > s[3] + 0.1 && s[3..].iter().all(|x| (x - s[3]).abs() < 0.05), "seed {seed}: {s:?}");
            // Chances that add up to the hidden cards come out as they are.
            let p: Vec<f64> = (0..hidden_cards.len())
                .map(|i| {
                    if i < 2 * hidden {
                        0.4
                    } else {
                        0.2 * hidden as f64 / (hidden_cards.len() - 2 * hidden).max(1) as f64
                    }
                })
                .collect();
            if hidden_cards.len() > 2 * hidden {
                let mut guess = vec![0.0; 36];
                for (i, &c) in hidden_cards.iter().enumerate() {
                    guess[c as usize] = (p[i] / (1.0 - p[i])).ln() as f32;
                }
                let s = share(&guess);
                assert!(s.iter().zip(&p).all(|(s, p)| (s - p).abs() < 0.05), "seed {seed}: {s:?} for {p:?}");
            }
        }
        assert!(checked > 20, "{checked} positions checked");
    }

    #[test]
    fn rollouts_give_a_value_for_every_move_and_deal() {
        let roots: Vec<Root> = (0..40).map(|seed| root(seed, if seed % 4 == 0 { 0..=2 } else { 0..=24 })).collect();
        let expect: usize = roots
            .iter()
            .map(|r| {
                let seat = r.game.actor().unwrap() as usize;
                r.tries.len() * deals(&r.game, seat, 5, &mut Rng::new(r.seed), None).len()
            })
            .sum();
        let moves: Vec<usize> = roots.iter().map(|r| r.legal.len()).collect();
        let mut r = Rollouts::new(roots, 5, 1, 300_000);
        assert_eq!(r.len(), expect);
        let batches = run(&mut r, 3);
        assert!(batches > 0);
        let v = r.values();
        assert_eq!(v.value.len(), expect);
        assert!(v.value.iter().all(|x| (-1.0..=1.0).contains(x)));
        let mut seen = std::collections::HashSet::new();
        for i in 0..expect {
            assert!((v.action[i] as usize) < moves[v.root[i] as usize]);
            assert!(seen.insert((v.root[i], v.action[i], v.deal[i])), "twice the same rollout");
        }
    }

    #[test]
    fn a_rollout_ends_at_its_seats_move_after_the_bout() {
        // With one bout: a leaf is the deciding seat's first move in a later bout; in a
        // later bout the network decides for the opponent only.
        let roots: Vec<Root> = (0..30).map(|seed| root(seed, 6..=24)).collect();
        let bouts: Vec<u32> = roots.iter().map(|r| r.game.bout_no()).collect();
        let mut r = Rollouts::new(roots, 4, 1, 300_000);
        let mut rng = Rng::new(9);
        let (mut leaves, mut others) = (0, 0);
        loop {
            let b = r.observe();
            if b.offsets.len() == 1 {
                break;
            }
            for (k, &i) in r.pending.iter().enumerate() {
                let sub = &r.subs[i];
                let later = sub.game.bout_no() > bouts[sub.root as usize] || sub.unsolved;
                let own = sub.game.actor() == Some(sub.seat);
                assert_eq!(b.leaf[k], later && own, "a leaf is the seat's first move after its bout");
                leaves += b.leaf[k] as usize;
                others += (later && !own) as usize;
            }
            let choices: Vec<usize> = b.offsets.windows(2).map(|w| rng.below((w[1] - w[0]) as usize)).collect();
            r.step(&choices, &vec![0.5; choices.len()]).unwrap();
        }
        assert!(leaves > 100 && others > 20, "{leaves} leaves, {others} moves of the opponent after the bout");
        // A leaf's value is the seat's own: it comes back as it was given.
        let v = r.values();
        assert!(v.value.iter().all(|x| [-1.0, 0.0, 0.5, 1.0].contains(x)));
        assert!(v.value.iter().filter(|&&x| x == 0.5).count() >= leaves);
        // More bouts: the rollouts take longer.
        let longer = |bouts| {
            let roots: Vec<Root> = (0..30).map(|seed| root(seed, 6..=24)).collect();
            run(&mut Rollouts::new(roots, 4, bouts, 300_000), 9)
        };
        assert!(longer(3) > longer(1));
    }

    #[test]
    fn peeking_plays_the_real_deal() {
        let roots: Vec<Root> = (0..20).map(|seed| root(seed, 3..=24)).collect();
        let games: Vec<Game> = roots.iter().map(|r| r.game.clone()).collect();
        let moves: usize = roots.iter().map(|r| r.tries.len()).sum();
        let r = Rollouts::peeking(roots, 1, 300_000);
        assert_eq!(r.len(), moves, "one deal a move");
        for sub in &r.subs {
            let g = &games[sub.root as usize];
            // Cards are drawn from the end: what is left of the deck is the real deck's start.
            let left = sub.game.deck();
            assert_eq!(left, &g.deck()[..left.len()]);
        }
        // Random deals do not keep the deck.
        let roots: Vec<Root> = (0..20).map(|seed| root(seed, 3..=24)).collect();
        let r = Rollouts::new(roots, 1, 1, 300_000);
        let kept = |sub: &Sub| sub.game.deck() == &games[sub.root as usize].deck()[..sub.game.deck().len()];
        assert!(r.subs.iter().filter(|s| !kept(s)).count() > r.len() / 2);
    }

    #[test]
    fn with_the_deck_gone_the_solver_gives_the_value() {
        // Positions with an empty deck: one deal, and a rollout the solver has the budget
        // for is over without the network.
        let (mut solved, mut unsolved) = (0, 0);
        for seed in 0..40 {
            let (g, history, legal) = position(seed, 0..=0);
            let tries: Vec<usize> = (0..legal.len()).collect();
            let moves = tries.len();
            // A small budget for every other position, so that some are not solved.
            let budget = if seed % 2 == 0 { 100_000 } else { 300 };
            let mut r = Rollouts::new(vec![Root { game: g, history, legal, tries, seed, guess: None }], 8, 1, budget);
            assert_eq!(r.len(), moves, "nothing to guess: one deal");
            let waiting = r.observe().offsets.len() - 1;
            let v = r.values();
            assert_eq!(v.value.len() + waiting, moves);
            assert!(v.value.iter().all(|x| [-1.0, 0.0, 1.0].contains(x)));
            solved += v.value.len();
            unsolved += waiting;
            // What the solver gave up on ends at the seat's own move, as any rollout does.
            let seat = r.subs[0].seat;
            loop {
                let b = r.observe();
                if b.offsets.len() == 1 {
                    break;
                }
                for (k, &i) in r.pending.iter().enumerate() {
                    assert!(r.subs[i].unsolved);
                    assert_eq!(b.leaf[k], r.subs[i].game.actor() == Some(seat));
                }
                r.step(&vec![0; b.leaf.len()], &vec![0.5; b.leaf.len()]).unwrap();
            }
            assert_eq!(r.values().value.len(), moves);
        }
        assert!(solved > 20 && unsolved > 20, "{solved} rollouts solved at the empty deck, {unsolved} not");
    }
}
