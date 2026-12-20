//! Rule-based bots, the same moves as the TypeScript bots they were ported from (levels 1, 3
//! and 4 of an earlier TypeScript version of this project, not published), and
//! level 5, which exists only here: level 4, but with one or two cards in the deck it
//! solves every deal it cannot rule out instead of 30 random guesses.
//!
//! The bots read the `Game` directly but use only what the seat to act can see:
//! its own hand, the table, the discard, public knowledge of other hands, the deck
//! size and the trump.
//!
//! One difference from TypeScript: guessing over the last cards of the deck has no
//! time limit (300 ms there), only the number of guesses and the position budget,
//! so a game is reproducible from its seed.

use crate::cards::{Card, CardSet, beats, bit, cards_of, rank, suit};
use crate::counting::{possible_for, unbeatable, unseen};
use crate::endgame::{SolveOptions, rank_moves, solve_endgame};
use crate::game::{Action, Game, Phase};
use crate::rng::Rng;

/// Deck size from which levels 3 and 4 start searching through the last draws.
pub const LATE_DECK: usize = 2;
/// Most guesses of the unseen cards per move.
pub const LATE_SAMPLES: usize = 30;
/// Fewest solved guesses to trust the average.
pub const LATE_MIN: usize = 4;
/// Positions one guess may visit; harder guesses are dropped.
pub const LATE_BUDGET: u32 = 200_000;

/// Bot levels there are.
pub const LEVELS: [u8; 4] = [1, 3, 4, 5];

/// The move of a bot of `level` (1, 3, 4 or 5) for the seat that must act.
/// `rng` is used only by levels 3 and 4, one-on-one with one or two cards in the deck.
pub fn bot_move(g: &Game, level: u8, rng: &mut Rng) -> Action {
    assert!(LEVELS.contains(&level), "bot level {level} is not available");
    let late = if level == 5 { late_deck_exhaustive(g) } else if level >= 3 { late_deck_move(g, rng) } else { None };
    if let Some(m) = late.or_else(|| if level >= 3 { endgame_move(g, level) } else { None }) {
        return m;
    }
    basic_move(g, level)
}

/// The other seat when exactly two players are left.
fn sole_opponent(g: &Game, seat: usize) -> Option<usize> {
    let mut active = (0..g.players).filter(|&s| !g.is_out(s));
    let (a, b) = (active.next()?, active.next()?);
    if active.next().is_some() {
        return None;
    }
    Some(if a == seat { b } else { a })
}

/// Once the deck is empty: exact play one-on-one; level 3 also plays for tempo with more players.
fn endgame_move(g: &Game, level: u8) -> Option<Action> {
    if g.deck_count() > 0 {
        return None;
    }
    let seat = g.actor()? as usize;
    if let Some(opp) = sole_opponent(g, seat) {
        // With the deck gone, every card we have not seen is in their hand.
        let theirs = possible_for(g, seat, opp);
        let opts = SolveOptions { tiebreak: level >= 4, ..SolveOptions::default() };
        if let Some(s) = solve_endgame(g, seat as u8, theirs, &opts) {
            return Some(s.action);
        }
    }
    if level >= 4 {
        return None;
    }
    (g.phase() == Phase::Attack).then(|| tempo_attack(g))
}

/// Lead so as to get rid of as many cards as possible this bout: a rank we hold
/// several of (we can throw in the rest), preferably one the defender cannot beat.
fn tempo_attack(g: &Game) -> Action {
    let seat = g.actor().expect("not my turn") as usize;
    let trump = g.trump_suit;
    let hand = g.hand(seat);
    let theirs = possible_for(g, seat, g.defender() as usize);
    // Ten times the TypeScript score, in integers; ties go to the first card in `sortHand` order.
    let score = |c: Card| {
        let copies = cards_of(hand).filter(|&x| rank(x) == rank(c)).count() as i64;
        -copies * 200 - if unbeatable(c, theirs, trump) { 100 } else { 0 } + cost(c, trump) as i64
    };
    let sort_key = |c: Card| (if suit(c) == trump { 9 } else { suit(c) }, rank(c));
    let card = cards_of(g.legal().attack).min_by_key(|&c| (score(c), sort_key(c))).expect("nothing to attack with");
    Action::Attack(card)
}

/// One-on-one with only a few cards left in the deck: what we have not seen is in their
/// hand or the deck, so guess where each card is many times, solve every guess exactly
/// to the end of the game, and play the move that does best on average. None when it
/// does not apply or too few guesses were solved.
fn late_deck_move(g: &Game, rng: &mut Rng) -> Option<Action> {
    if g.deck_count() == 0 || g.deck_count() > LATE_DECK {
        return None;
    }
    let seat = g.actor()? as usize;
    let opp = sole_opponent(g, seat)?;
    let legal = g.legal();
    if legal.attack == 0 && legal.beat.is_empty() {
        return None; // nothing to choose
    }
    let unseen: Vec<Card> = cards_of(unseen(g, seat)).collect();
    let known = g.known(opp);
    let hidden = g.hand(opp).count_ones() as i64 - known.count_ones() as i64;
    // The face-up trump is the last card of the deck; the rest of the unseen cards fill the gaps.
    if hidden < 0 || unseen.len() as i64 != hidden + g.deck_count() as i64 - 1 {
        return None;
    }
    let hidden = hidden as usize;

    let mut totals: Vec<(Action, i64)> = Vec::new();
    let mut solved = 0;
    for _ in 0..LATE_SAMPLES {
        let mut guess = unseen.clone();
        rng.shuffle(&mut guess);
        let theirs = guess[..hidden].iter().fold(known, |m, &c| m | bit(c));
        let mut deck = vec![g.trump];
        deck.extend_from_slice(&guess[hidden..]);
        let opts = SolveOptions { deck, budget: LATE_BUDGET, ..SolveOptions::default() };
        let Some(ranked) = rank_moves(g, seat as u8, theirs, &opts, false) else { continue };
        solved += 1;
        for r in ranked {
            match totals.iter_mut().find(|t| t.0 == r.action) {
                Some(t) => t.1 += r.value as i64,
                None => totals.push((r.action, r.value as i64)),
            }
        }
    }
    if solved < LATE_MIN {
        return None;
    }
    let mut best: Option<(Action, i64)> = None;
    for &t in &totals {
        if best.is_none_or(|b| t.1 > b.1) {
            best = Some(t);
        }
    }
    best.map(|b| b.0)
}

/// Level 5's take on `late_deck_move`: the move best on average in `late_deck_values`;
/// ties go to the order of the first solved deal's ranking.
fn late_deck_exhaustive(g: &Game) -> Option<Action> {
    late_deck_search(g, LATE_BUDGET)
}

/// Positions `late_deck_search` may visit in one deal when it plays for a network. Five
/// times bot5's limit: the search then gives a move in about half of the positions it used
/// to leave to the network and costs three times as long (measured, RESULTS.md).
pub const LATE_SEARCH_BUDGET: u32 = 1_000_000;

/// `late_deck_exhaustive` with `budget` positions a deal instead of `LATE_BUDGET`.
pub fn late_deck_search(g: &Game, budget: u32) -> Option<Action> {
    let mut best: Option<(Action, f64)> = None;
    for t in late_deck_values_within(g, budget)? {
        if best.is_none_or(|b| t.1 > b.1) {
            best = Some(t);
        }
    }
    best.map(|b| b.0)
}

/// One-on-one with one or two cards in the deck, every legal move of the seat to act with
/// its value averaged over every deal that seat cannot rule out. With one card in the deck
/// it is the face-up trump, so their hand is known: one deal. With two, the card above the
/// trump is one of the unseen cards and the rest are in their hand: one deal per unseen
/// card, all equally likely. Moves in the order of the first solved deal's ranking. None
/// when it does not apply, there is no choice, or fewer than half the deals were solved.
pub fn late_deck_values(g: &Game) -> Option<Vec<(Action, f64)>> {
    late_deck_values_within(g, LATE_BUDGET)
}

/// `late_deck_values` with `budget` positions a deal instead of `LATE_BUDGET`.
pub fn late_deck_values_within(g: &Game, budget: u32) -> Option<Vec<(Action, f64)>> {
    let d = g.deck_count();
    if d == 0 || d > LATE_DECK {
        return None;
    }
    let seat = g.actor()? as usize;
    let opp = sole_opponent(g, seat)?;
    let legal = g.legal();
    if legal.attack == 0 && legal.beat.is_empty() {
        return None; // nothing to choose
    }
    let unseen = unseen(g, seat);
    let known = g.known(opp);
    let hidden = g.hand(opp).count_ones() as i64 - known.count_ones() as i64;
    if hidden < 0 || unseen.count_ones() as i64 != hidden + d as i64 - 1 {
        return None;
    }
    let deals: Vec<(CardSet, Vec<Card>)> = if d == 1 {
        vec![(known | unseen, vec![g.trump])]
    } else {
        cards_of(unseen).map(|c| (known | (unseen & !bit(c)), vec![g.trump, c])).collect()
    };

    let mut totals: Vec<(Action, i64)> = Vec::new();
    let mut solved = 0;
    for (theirs, deck) in &deals {
        let opts = SolveOptions { deck: deck.clone(), budget, ..SolveOptions::default() };
        let Some(ranked) = rank_moves(g, seat as u8, *theirs, &opts, false) else { continue };
        solved += 1;
        for r in ranked {
            match totals.iter_mut().find(|t| t.0 == r.action) {
                Some(t) => t.1 += r.value as i64,
                None => totals.push((r.action, r.value as i64)),
            }
        }
    }
    if solved * 2 < deals.len() {
        return None;
    }
    Some(totals.into_iter().map(|(a, t)| (a, t as f64 / solved as f64)).collect())
}

/// Cheapest first: rank, trumps after everything else.
fn cost(c: Card, trump: u8) -> u32 {
    rank(c) as u32 + if suit(c) == trump { 100 } else { 0 }
}

/// The cheapest card; on equal cost the first in `sortHand` order (lower suit index),
/// which is what the stable sort in TypeScript gives.
fn cheapest(set: CardSet, trump: u8) -> Option<Card> {
    let mut best: Option<Card> = None;
    for c in cards_of(set) {
        if best.is_none_or(|b| cost(c, trump) < cost(b, trump)) {
            best = Some(c);
        }
    }
    best
}

/// Level 1 (and the part of levels 4 and 5 that plays without search): cheapest card
/// first, trumps saved for later. `level` 4 or 5 turns on the level-4 tweaks.
pub fn basic_move(g: &Game, level: u8) -> Action {
    let seat = g.actor().expect("not my turn") as usize;
    let trump = g.trump_suit;
    match g.phase() {
        Phase::Attack => Action::Attack(cheapest(g.legal().attack, trump).expect("nothing to attack with")),
        Phase::Defend => {
            let mut best: Option<(Card, Card)> = None;
            for c in cards_of(g.hand(seat)) {
                if best.is_some_and(|(b, _)| cost(c, trump) >= cost(b, trump)) {
                    continue;
                }
                // Targets in table order, as in `legal.beat`.
                let target = g.table().iter().find(|p| p.defense.is_none() && beats(c, p.attack, trump));
                if let Some(p) = target {
                    best = Some((c, p.attack));
                }
            }
            match best {
                None => Action::Take,
                Some((card, target)) => defend_with(g, card, target, level),
            }
        }
        Phase::Throw => basic_throw(g, level),
        Phase::Over => panic!("game over"),
    }
}

/// Beat with `card`, unless it is a high trump (jack and up) early in the game: then take.
fn defend_with(g: &Game, card: Card, target: Card, level: u8) -> Action {
    let early = if level >= 4 { 4 } else { 10 };
    if g.deck_count() > early && cost(card, g.trump_suit) >= 100 + 5 {
        return Action::Take;
    }
    Action::Beat { card, target: Some(target) }
}

/// Throw in non-trumps up to the queen; anything once the deck is gone. Level 4 throws
/// in any non-trump, and low trumps (up to the ten) when the deck is almost gone.
fn basic_throw(g: &Game, level: u8) -> Action {
    let l4 = level >= 4;
    let trump = g.trump_suit;
    let deck = g.deck_count();
    let trump_ok = |c: Card| deck == 0 || (l4 && deck <= 2 && rank(c) <= 4);
    let mut candidates = 0;
    for c in cards_of(g.legal().attack) {
        if suit(c) != trump || trump_ok(c) {
            candidates |= crate::cards::bit(c);
        }
    }
    let max_rank = if l4 { 8 } else { 6 };
    match cheapest(candidates, trump) {
        Some(c) if deck == 0 || suit(c) == trump || rank(c) <= max_rank => Action::Attack(c),
        _ => Action::Pass,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Rules, cards};

    /// Level 5 is level 4 except with one or two cards in the deck one-on-one, where it
    /// always finds a move and that move is one level 4 could play.
    #[test]
    fn level_five_is_level_four_but_for_the_last_cards() {
        let (mut late, mut differ) = (0, 0);
        for g in 0..200u64 {
            let mut rng = Rng::new(g);
            let mut deck = cards::new_deck();
            rng.shuffle(&mut deck);
            let mut game = Game::new(2, Rules::default(), deck, false).unwrap();
            while let Some(seat) = game.actor() {
                let a5 = bot_move(&game, 5, &mut Rng::new(0));
                let a4 = bot_move(&game, 4, &mut rng);
                let mut legal = Vec::new();
                game.legal_actions(&mut legal);
                assert!(legal.contains(&a5), "level 5 played an illegal move");
                if (1..=LATE_DECK).contains(&game.deck_count()) {
                    late += 1;
                    differ += (a4 != a5) as u32;
                } else {
                    assert_eq!(a4, a5, "outside the last cards levels 4 and 5 agree");
                }
                game.act(seat, if g % 2 == 0 { a5 } else { a4 }).unwrap();
            }
        }
        assert!(late > 200, "too few late positions: {late}");
        // Thirty guesses of five or six deals usually find the same best move.
        assert!(differ * 4 < late, "levels 4 and 5 differ in {differ} of {late} late positions");
    }
}
