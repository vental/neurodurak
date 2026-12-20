//! Card counting, the same as in the TypeScript bots it was ported from
//! (an earlier TypeScript version of this project, not published).

use crate::cards::{Card, CardSet, beats, bit};
use crate::game::Game;

/// Cards `seat` has not seen anywhere: not in its hand, the discard, on the table, face
/// up under the deck, or known to be held by an opponent. They are in opponents' hands
/// or in the deck.
pub fn unseen(g: &Game, seat: usize) -> CardSet {
    let mut seen = g.hand(seat);
    for &c in g.discard() {
        seen |= bit(c);
    }
    for p in g.table() {
        seen |= bit(p.attack);
        if let Some(d) = p.defense {
            seen |= bit(d);
        }
    }
    if g.deck_count() > 0 {
        seen |= bit(g.trump);
    }
    for s in (0..g.players).filter(|&s| s != seat) {
        seen |= g.known(s);
    }
    !seen & ((1u64 << 36) - 1)
}

/// Cards `seat` may be holding, as far as `viewer` can tell.
pub fn possible_for(g: &Game, viewer: usize, seat: usize) -> CardSet {
    g.known(seat) | unseen(g, viewer)
}

/// True when nothing in `cards` beats `card`.
pub fn unbeatable(card: Card, cards: CardSet, trump: u8) -> bool {
    !crate::cards::cards_of(cards).any(|c| beats(c, card, trump))
}
