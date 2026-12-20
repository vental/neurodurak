//! What the network sees: the position from one seat's point of view, the recent moves
//! of the game and each legal move. Two players only.
//!
//! Positions are flat f32 vectors (`STATE_DIM`). Moves and history are small integers
//! for embeddings, so samples stay compact:
//! - a move is `[kind, card]`: kind 1 attack (lead or throw in), 2 beat, 3 take, 4 pass;
//!   card 1…36 (card index + 1), 0 for take and pass;
//! - a history token is `[who, kind, card, new_bout]`: who 1 = me, 2 = the opponent;
//!   all zero for padding. Tokens run oldest to newest and the newest is last.

use crate::cards::{CardSet, bit, cards_of, suit};
use crate::counting::unseen;
use crate::game::{Action, Game, Phase};

/// Card sets of 36: hand, opponent's known cards, unseen, discard, attack cards on the
/// table, defence cards on the table, the unbeaten card, the face-up trump.
const SETS: usize = 8;
pub const STATE_DIM: usize = SETS * 36 + 4 + 10;
pub const HIST_LEN: usize = 32;
pub const TOKEN_DIM: usize = 4;
pub const ACTION_DIM: usize = 2;

/// One move of the game as history keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub seat: u8,
    pub action: Action,
    /// The first move of a bout.
    pub new_bout: bool,
}

/// `[kind, card]` of a move.
pub fn action_code(a: Action) -> [i64; ACTION_DIM] {
    match a {
        Action::Attack(c) => [1, c as i64 + 1],
        Action::Beat { card, .. } => [2, card as i64 + 1],
        Action::Take => [3, 0],
        Action::Pass => [4, 0],
    }
}

fn put_set(out: &mut [f32], set: CardSet) {
    for c in cards_of(set) {
        out[c as usize] = 1.0;
    }
}

/// The opponent of `seat` in a two-player game.
fn opponent(g: &Game, seat: usize) -> usize {
    debug_assert_eq!(g.players, 2, "the encoding is for two players");
    1 - seat
}

/// The position as `seat` sees it. `out` has `STATE_DIM` values and is overwritten.
pub fn encode_state(g: &Game, seat: usize, out: &mut [f32]) {
    assert_eq!(out.len(), STATE_DIM);
    out.fill(0.0);
    let opp = opponent(g, seat);
    let (mut attacks, mut defences, mut open) = (0, 0, 0);
    for p in g.table() {
        attacks |= bit(p.attack);
        match p.defense {
            Some(d) => defences |= bit(d),
            None => open |= bit(p.attack),
        }
    }
    let discard = g.discard().iter().fold(0, |m, &c| m | bit(c));
    let sets = [g.hand(seat), g.known(opp), unseen(g, seat), discard, attacks, defences, open, bit(g.trump)];
    for (i, set) in sets.into_iter().enumerate() {
        put_set(&mut out[i * 36..(i + 1) * 36], set);
    }
    let mut i = SETS * 36;
    out[i + suit(g.trump) as usize] = 1.0;
    i += 4;

    let defender = g.defender() as usize;
    let room = g
        .bout_limit()
        .saturating_sub(g.table().len())
        .min((g.hand(defender).count_ones() as usize).saturating_sub(open.count_ones() as usize));
    let scalars = [
        g.deck_count() as f32 / 24.0,
        g.hand(seat).count_ones() as f32 / 12.0,
        g.hand(opp).count_ones() as f32 / 12.0,
        (g.attacker() as usize == seat) as u8 as f32,
        (g.phase() == Phase::Attack) as u8 as f32,
        (g.phase() == Phase::Defend) as u8 as f32,
        (g.phase() == Phase::Throw) as u8 as f32,
        g.taking() as u8 as f32,
        room as f32 / 6.0,
        (g.bout_no() == 1) as u8 as f32,
    ];
    out[i..i + scalars.len()].copy_from_slice(&scalars);
}

/// The last `HIST_LEN` moves as `seat` sees them. `out` has `HIST_LEN * TOKEN_DIM` values.
pub fn encode_history(history: &[Token], seat: usize, out: &mut [i64]) {
    assert_eq!(out.len(), HIST_LEN * TOKEN_DIM);
    out.fill(0);
    let recent = &history[history.len().saturating_sub(HIST_LEN)..];
    let start = HIST_LEN - recent.len();
    for (k, t) in recent.iter().enumerate() {
        let [kind, card] = action_code(t.action);
        let who = if t.seat as usize == seat { 1 } else { 2 };
        out[(start + k) * TOKEN_DIM..(start + k + 1) * TOKEN_DIM].copy_from_slice(&[
            who,
            kind,
            card,
            t.new_bout as i64,
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Rules;
    use crate::rng::Rng;

    #[test]
    fn state_matches_the_game() {
        let mut rng = Rng::new(7);
        let mut deck = crate::cards::new_deck();
        rng.shuffle(&mut deck);
        let mut g = Game::new(2, Rules::default(), deck, false).unwrap();
        let mut legal = Vec::new();
        let mut out = vec![0.0; STATE_DIM];
        while let Some(seat) = g.actor() {
            for s in 0..2 {
                encode_state(&g, s, &mut out);
                // Every card is in exactly one of: my hand, unseen, the opponent's known
                // cards, the discard, the table, or face up under the deck.
                let count = |i: usize| out[i * 36..(i + 1) * 36].iter().sum::<f32>();
                let trump_visible = if g.deck_count() > 0 { 1.0 } else { 0.0 };
                let total = count(0) + count(1) + count(2) + count(3) + count(4) + count(5) + trump_visible;
                assert_eq!(total, 36.0);
                assert_eq!(count(0) as u32, g.hand(s).count_ones());
            }
            g.legal_actions(&mut legal);
            let a = legal[rng.below(legal.len())];
            g.act(seat, a).unwrap();
        }
    }

    #[test]
    fn history_is_newest_last() {
        let h: Vec<Token> = (0..40)
            .map(|i| Token { seat: (i % 2) as u8, action: Action::Attack(i as u8 % 36), new_bout: i % 5 == 0 })
            .collect();
        let mut out = vec![0; HIST_LEN * TOKEN_DIM];
        encode_history(&h, 0, &mut out);
        assert_eq!(&out[(HIST_LEN - 1) * 4..], &[2, 1, 4, 0]); // move 39: seat 1, card 39 % 36 + 1
        encode_history(&h[..3], 0, &mut out);
        assert!(out[..(HIST_LEN - 3) * 4].iter().all(|&x| x == 0));
        assert_eq!(&out[(HIST_LEN - 3) * 4..(HIST_LEN - 2) * 4], &[1, 1, 1, 1]);
    }
}
