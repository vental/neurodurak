//! Exact play for two players at the end of the game, the same search as the TypeScript
//! solver it was ported from (TypeScript, horizon "game" only; an earlier version of this project, not published):
//! the same move order, memo and position budget, so it visits the same positions and gives
//! up in the same places.
//!
//! Cards still in play (hands, table, deck) are numbered from 0 in order of cost,
//! cheapest first, so a hand fits one 32-bit mask and its bits come out in the order
//! moves are tried. Positions with more than 32 such cards are not searched.

use crate::cards::{Card, CardSet, beats, bit, cards_of, rank, suit};
use crate::game::{Action, Game, Phase};
use rustc_hash::FxHashMap;
use std::cell::RefCell;

thread_local! {
    /// Memo tables kept between searches on the same thread: clearing keeps their memory,
    /// which saves allocating and touching fresh pages for every search.
    static TABLES: RefCell<(FxHashMap<State, u8>, FxHashMap<State, i8>)> = RefCell::default();
}

#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// Most positions to visit.
    pub budget: u32,
    /// Attack cards allowed in later bouts.
    pub bout_max: usize,
    /// The deck, when it is not empty: index 0 is the face-up trump, cards are drawn
    /// from the end. The caller has to guess the order of cards it has not seen.
    pub deck: Vec<Card>,
    /// Cards each player draws up to.
    pub hand_size: usize,
    /// Among moves of equal value, prefer the one that does best against an opponent
    /// who always plays its cheapest card.
    pub tiebreak: bool,
}

impl Default for SolveOptions {
    fn default() -> Self {
        SolveOptions { budget: 300_000, bout_max: 6, deck: Vec::new(), hand_size: 6, tiebreak: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Solution {
    pub action: Action,
    /// +1 we win, 0 draw, -1 we are the durak, with best play on both sides.
    pub value: i8,
    /// With `tiebreak`: the result against cheapest-card play, keeping `value` guaranteed.
    pub vs_cheapest: Option<i8>,
}

const ATTACK: u8 = 0;
const DEFEND: u8 = 1;
const THROW: u8 = 2;
/// A card number to play or beat with, or one of these.
const TAKE: u8 = 100;
const PASS: u8 = 101;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct State {
    /// Hands as masks of card numbers: 0 = us, 1 = them.
    h0: u32,
    h1: u32,
    n0: u8,
    n1: u8,
    /// Who attacks: 0 = us, 1 = them.
    att: u8,
    phase: u8,
    /// Every card on the table.
    table: u32,
    /// Ranks on the table, one bit per rank.
    ranks: u16,
    /// Attack cards on the table.
    attacks: u8,
    /// Attack cards not beaten.
    open: u8,
    /// The card to beat in the defend phase, else -1.
    target: i8,
    taking: bool,
    limit: u8,
    /// Cards left in the deck; the next one drawn is `deck[d - 1]`.
    d: u8,
}

/// The position after a move, or the final value when the game ends.
#[derive(Clone, Copy)]
enum Next {
    State(State),
    Value(i8),
}

/// Moves in the order they are tried; at most 32 cards plus take or pass.
struct Moves {
    list: [u8; 34],
    len: usize,
}

impl Moves {
    fn push(&mut self, m: u8) {
        self.list[self.len] = m;
        self.len += 1;
    }
    fn as_slice(&self) -> &[u8] {
        &self.list[..self.len]
    }
}

struct OutOfBudget;

/// Best move for `seat` against the one remaining opponent, whose hand is `theirs`.
/// None when the position is not a two-player endgame or the search runs out of budget.
pub fn solve_endgame(g: &Game, seat: u8, theirs: CardSet, opts: &SolveOptions) -> Option<Solution> {
    rank_moves(g, seat, theirs, opts, true)?.into_iter().next()
}

/// Every legal move with its value, best first (ties in order of cost). With
/// `stop_at_win` the list may end at the first winning move. None when the position
/// is not a two-player endgame or the search runs out of budget.
pub fn rank_moves(
    g: &Game,
    seat: u8,
    theirs: CardSet,
    opts: &SolveOptions,
    stop_at_win: bool,
) -> Option<Vec<Solution>> {
    if g.actor() != Some(seat) || g.is_over() {
        return None;
    }
    if opts.deck.len() != g.deck_count() {
        return None;
    }
    let mut active = (0..g.players).filter(|&s| !g.is_out(s));
    let (a, b) = (active.next()?, active.next()?);
    if active.next().is_some() {
        return None;
    }
    let opp = if a == seat as usize { b } else { a };
    if g.hand(opp).count_ones() != theirs.count_ones() {
        return None;
    }

    let hand = g.hand(seat as usize);
    let mut table_cards: CardSet = 0;
    let mut n_table = 0;
    for p in g.table() {
        table_cards |= bit(p.attack);
        n_table += 1;
        if let Some(d) = p.defense {
            table_cards |= bit(d);
            n_table += 1;
        }
    }
    let n_live = (hand.count_ones() + theirs.count_ones()) as usize + n_table + opts.deck.len();
    if n_live > 32 {
        return None;
    }
    let trump = g.trump_suit;
    let cost = |c: Card| rank(c) as u32 + if suit(c) == trump { 100 } else { 0 };
    let mut live: CardSet = hand | theirs | table_cards;
    for &c in &opts.deck {
        live |= bit(c);
    }
    let mut cards: Vec<Card> = cards_of(live).collect();
    cards.sort_by_key(|&c| (cost(c), suit(c)));
    let mut num = [u8::MAX; 36];
    for (i, &c) in cards.iter().enumerate() {
        num[c as usize] = i as u8;
    }
    let mask = |set: CardSet| cards_of(set).fold(0u32, |m, c| m | (1 << num[c as usize]));

    let open_pair = g.table().iter().find(|p| p.defense.is_none());
    let state = State {
        h0: mask(hand),
        h1: mask(theirs),
        n0: hand.count_ones() as u8,
        n1: theirs.count_ones() as u8,
        att: if g.attacker() == seat { 0 } else { 1 },
        phase: match g.phase() {
            Phase::Attack => ATTACK,
            Phase::Defend => DEFEND,
            _ => THROW,
        },
        table: mask(table_cards),
        ranks: cards_of(table_cards).fold(0u16, |m, c| m | (1 << rank(c))),
        attacks: g.table().len() as u8,
        open: g.table().iter().filter(|p| p.defense.is_none()).count() as u8,
        target: match (g.phase(), open_pair) {
            (Phase::Defend, Some(p)) => num[p.attack as usize] as i8,
            _ => -1,
        },
        taking: g.taking(),
        limit: g.bout_limit().min(u8::MAX as usize) as u8,
        d: opts.deck.len() as u8,
    };
    let deck: Vec<u8> = opts.deck.iter().map(|&c| num[c as usize]).collect();
    let mut solver = Solver::new(&cards, trump, deck, opts);
    let to_action = |m: u8| match m {
        TAKE => Action::Take,
        PASS => Action::Pass,
        _ if state.phase == DEFEND => {
            Action::Beat { card: cards[m as usize], target: Some(cards[state.target as usize]) }
        }
        _ => Action::Attack(cards[m as usize]),
    };

    let mut out: Vec<(Solution, Next)> = Vec::new();
    for &m in solver.moves(&state).as_slice() {
        let next = solver.apply(&state, m);
        let value = solver.value(next).ok()?;
        out.push((Solution { action: to_action(m), value, vs_cheapest: None }, next));
        if stop_at_win && value == 1 {
            break;
        }
    }
    if out.is_empty() {
        return None;
    }
    out.sort_by_key(|o| std::cmp::Reverse(o.0.value));
    if opts.tiebreak {
        solver.left = opts.budget as i64;
        let best = out[0].0.value;
        let mut complete = true;
        for o in out.iter_mut().filter(|o| o.0.value == best) {
            let v = if best == 1 { Ok(1) } else { solver.vs_cheapest(o.1) };
            match v {
                Ok(v) => o.0.vs_cheapest = Some(v),
                Err(OutOfBudget) => {
                    complete = false;
                    break;
                }
            }
        }
        if complete {
            out.sort_by(|a, b| {
                b.0.value.cmp(&a.0.value).then(b.0.vs_cheapest.unwrap_or(-2).cmp(&a.0.vs_cheapest.unwrap_or(-2)))
            });
        }
    }
    Some(out.into_iter().map(|o| o.0).collect())
}

struct Solver {
    /// Rank of each card number.
    rank: Vec<u8>,
    /// For each card number, the mask of cards that beat it.
    beaten_by: Vec<u32>,
    deck: Vec<u8>,
    left: i64,
    bout_max: u8,
    hand_size: u8,
    /// What the yes/no searches proved, per position: bit 0 set = "at least 0" is known,
    /// bit 1 its answer; bits 2 and 3 the same for "at least 1".
    proven: FxHashMap<State, u8>,
    cheap_memo: FxHashMap<State, i8>,
}

impl Drop for Solver {
    fn drop(&mut self) {
        let mut proven = std::mem::take(&mut self.proven);
        let mut cheap = std::mem::take(&mut self.cheap_memo);
        proven.clear();
        cheap.clear();
        TABLES.with(|t| *t.borrow_mut() = (proven, cheap));
    }
}

impl Solver {
    fn new(cards: &[Card], trump: u8, deck: Vec<u8>, opts: &SolveOptions) -> Solver {
        let (proven, cheap_memo) = TABLES.with(|t| std::mem::take(&mut *t.borrow_mut()));
        let beaten_by = cards
            .iter()
            .map(|&a| {
                cards.iter().enumerate().fold(0u32, |m, (i, &d)| if beats(d, a, trump) { m | (1 << i) } else { m })
            })
            .collect();
        Solver {
            rank: cards.iter().map(|&c| rank(c)).collect(),
            beaten_by,
            deck,
            left: opts.budget as i64,
            bout_max: opts.bout_max.min(u8::MAX as usize) as u8,
            hand_size: opts.hand_size.min(u8::MAX as usize) as u8,
            proven,
            cheap_memo,
        }
    }

    fn spend(&mut self) -> Result<(), OutOfBudget> {
        self.left -= 1;
        if self.left < 0 { Err(OutOfBudget) } else { Ok(()) }
    }

    /// Value for us (+1 win, 0 draw, -1 durak) with best play from here.
    fn value(&mut self, s: Next) -> Result<i8, OutOfBudget> {
        // Two yes/no searches prune far more than one minimax over three values.
        if self.at_least(s, 1)? {
            return Ok(1);
        }
        Ok(if self.at_least(s, 0)? { 0 } else { -1 })
    }

    /// Whether we get at least `t` (0 or 1) with best play from here.
    fn at_least(&mut self, s: Next, t: i8) -> Result<bool, OutOfBudget> {
        let s = match s {
            Next::Value(v) => return Ok(v >= t),
            Next::State(s) => s,
        };
        let bits = self.proven.get(&s).copied().unwrap_or(0);
        if bits & (if t == 0 { 1 } else { 4 }) != 0 {
            return Ok(bits & (if t == 0 { 2 } else { 8 }) != 0);
        }
        // A win is also "at least 0"; failing "at least 0" also fails "at least 1".
        if t == 0 && bits & 8 != 0 {
            return Ok(true);
        }
        if t == 1 && bits & 3 == 1 {
            return Ok(false);
        }
        self.spend()?;

        let ours = (if s.phase == DEFEND { 1 - s.att } else { s.att }) == 0;
        // Our move: one good move is enough. Theirs: every move must still leave us at t.
        let mut result = !ours;
        let moves = self.moves(&s);
        for &m in moves.as_slice() {
            let next = self.apply(&s, m);
            if self.at_least(next, t)? == ours {
                result = ours;
                break;
            }
        }
        let known = if t == 0 { 1 | if result { 2 } else { 0 } } else { 4 | if result { 8 } else { 0 } };
        *self.proven.entry(s).or_insert(0) |= known;
        Ok(result)
    }

    /// Result for us when they always play their first (cheapest) move and we play
    /// the best of the moves that keep our exact value.
    fn vs_cheapest(&mut self, s: Next) -> Result<i8, OutOfBudget> {
        let s = match s {
            Next::Value(v) => return Ok(v),
            Next::State(s) => s,
        };
        if let Some(&hit) = self.cheap_memo.get(&s) {
            return Ok(hit);
        }
        self.spend()?;
        let ours = (if s.phase == DEFEND { 1 - s.att } else { s.att }) == 0;
        let result;
        if !ours {
            let m = self.moves(&s).list[0];
            let next = self.apply(&s, m);
            result = self.vs_cheapest(next)?;
        } else {
            let v = self.value(Next::State(s))?;
            if v < 1 {
                let mut r = -2;
                let moves = self.moves(&s);
                for &m in moves.as_slice() {
                    let next = self.apply(&s, m);
                    if self.value(next)? != v {
                        continue;
                    }
                    r = r.max(self.vs_cheapest(next)?);
                    if r == 1 {
                        break;
                    }
                }
                result = r;
            } else {
                result = v;
            }
        }
        self.cheap_memo.insert(s, result);
        Ok(result)
    }

    /// Moves for the actor, cheapest first (good moves early make the search shorter).
    fn moves(&self, s: &State) -> Moves {
        let mut out = Moves { list: [0; 34], len: 0 };
        if s.phase == DEFEND {
            let hand = if s.att == 0 { s.h1 } else { s.h0 };
            let mut m = hand & self.beaten_by[s.target as usize];
            while m != 0 {
                out.push(m.trailing_zeros() as u8);
                m &= m - 1;
            }
            out.push(TAKE);
            return out;
        }
        let hand = if s.att == 0 { s.h0 } else { s.h1 };
        if self.can_attack(s) {
            let mut m = hand;
            while m != 0 {
                let i = m.trailing_zeros() as u8;
                m &= m - 1;
                if s.attacks == 0 || s.ranks & (1 << self.rank[i as usize]) != 0 {
                    out.push(i);
                }
            }
        }
        if s.phase == THROW {
            out.push(PASS);
        }
        out
    }

    fn apply(&self, s: &State, m: u8) -> Next {
        if m == PASS {
            return self.end_bout(s);
        }
        let mut next = *s;
        if m == TAKE {
            next.taking = true;
            next.phase = THROW;
            next.target = -1;
        } else {
            let b = 1u32 << m;
            next.table |= b;
            next.ranks |= 1 << self.rank[m as usize];
            let defending = s.phase == DEFEND;
            if defending {
                next.open -= 1;
                next.target = -1;
                next.phase = THROW;
            } else {
                next.attacks += 1;
                next.open += 1;
                next.phase = if s.taking { THROW } else { DEFEND };
                next.target = if s.taking { -1 } else { m as i8 };
            }
            // The defender plays from the hand of the side that does not attack.
            if (s.att == 0) == defending {
                next.h1 &= !b;
                next.n1 -= 1;
            } else {
                next.h0 &= !b;
                next.n0 -= 1;
            }
        }
        // The engine skips a thrower who has nothing to throw.
        if next.phase == THROW && !self.can_throw(&next) {
            return self.end_bout(&next);
        }
        Next::State(next)
    }

    fn end_bout(&self, s: &State) -> Next {
        let (mut h0, mut h1, mut n0, mut n1) = (s.h0, s.h1, s.n0, s.n1);
        if s.taking {
            let taken = s.table.count_ones() as u8;
            if s.att == 0 {
                h1 |= s.table;
                n1 += taken;
            } else {
                h0 |= s.table;
                n0 += taken;
            }
        }
        // Draw: attacker first, then the defender.
        let mut d = s.d as usize;
        for p in [s.att, 1 - s.att] {
            let (h, n) = if p == 0 { (&mut h0, &mut n0) } else { (&mut h1, &mut n1) };
            while *n < self.hand_size && d > 0 {
                d -= 1;
                *h |= 1 << self.deck[d];
                *n += 1;
            }
        }
        let att = if s.taking { s.att } else { 1 - s.att };
        if d == 0 {
            if n0 == 0 && n1 == 0 {
                return Next::Value(0);
            }
            if n0 == 0 {
                return Next::Value(1);
            }
            if n1 == 0 {
                return Next::Value(-1);
            }
        }
        Next::State(State {
            h0,
            h1,
            n0,
            n1,
            att,
            phase: ATTACK,
            table: 0,
            ranks: 0,
            attacks: 0,
            open: 0,
            target: -1,
            taking: false,
            limit: self.bout_max,
            d: d as u8,
        })
    }

    /// Room on the table for one more attack card.
    fn can_attack(&self, s: &State) -> bool {
        s.attacks < s.limit && s.open < if s.att == 0 { s.n1 } else { s.n0 }
    }

    /// The attacker has a card it may throw in.
    fn can_throw(&self, s: &State) -> bool {
        if !self.can_attack(s) {
            return false;
        }
        let mut m = if s.att == 0 { s.h0 } else { s.h1 };
        while m != 0 {
            let i = m.trailing_zeros();
            m &= m - 1;
            if s.ranks & (1 << self.rank[i as usize]) != 0 {
                return true;
            }
        }
        false
    }
}
