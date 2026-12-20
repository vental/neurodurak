//! Cards: a card is a number 0…35, suit * 9 + rank.
//! Suits in order S, H, D, C; ranks 6 … A as 0 … 8 (the order of the TypeScript engine).

/// Card index: suit * 9 + rank.
pub type Card = u8;
/// A set of cards: bit `c` is card `c`.
pub type CardSet = u64;

pub const SUITS: [&str; 4] = ["S", "H", "D", "C"];
pub const RANKS: [&str; 9] = ["6", "7", "8", "9", "10", "J", "Q", "K", "A"];
pub const DECK_SIZE: usize = 36;

#[inline]
pub const fn card(suit: u8, rank: u8) -> Card {
    suit * 9 + rank
}

#[inline]
pub const fn suit(c: Card) -> u8 {
    c / 9
}

#[inline]
pub const fn rank(c: Card) -> u8 {
    c % 9
}

#[inline]
pub const fn bit(c: Card) -> CardSet {
    1u64 << c
}

/// Does `defense` beat `attack` with the given trump suit?
#[inline]
pub const fn beats(defense: Card, attack: Card, trump: u8) -> bool {
    let ds = suit(defense);
    let a = suit(attack);
    if ds == a { rank(defense) > rank(attack) } else { ds == trump }
}

/// The 36 cards in index order (the same order as `newDeck()` in TypeScript).
pub fn new_deck() -> Vec<Card> {
    (0..DECK_SIZE as u8).collect()
}

/// "6S", "10H", "QC", "AD".
pub fn name(c: Card) -> String {
    format!("{}{}", RANKS[rank(c) as usize], SUITS[suit(c) as usize])
}

/// Parses a card id as written by `name`.
pub fn parse(s: &str) -> Option<Card> {
    let (r, su) = s.split_at(s.len().checked_sub(1)?);
    let r = RANKS.iter().position(|x| *x == r)? as u8;
    let su = SUITS.iter().position(|x| *x == su)? as u8;
    Some(card(su, r))
}

/// Cards of a set in index order.
pub fn cards_of(mut set: CardSet) -> impl Iterator<Item = Card> {
    std::iter::from_fn(move || {
        if set == 0 {
            return None;
        }
        let c = set.trailing_zeros() as Card;
        set &= set - 1;
        Some(c)
    })
}

/// Bits of all cards of one rank.
#[inline]
pub const fn rank_mask(r: u8) -> CardSet {
    bit(r) | bit(9 + r) | bit(18 + r) | bit(27 + r)
}

/// Bits of all cards of one suit.
#[inline]
pub const fn suit_mask(s: u8) -> CardSet {
    0x1ff << (s * 9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for c in new_deck() {
            assert_eq!(parse(&name(c)), Some(c));
        }
        assert_eq!(name(card(1, 4)), "10H");
        assert_eq!(parse("AD"), Some(card(2, 8)));
        assert_eq!(parse("1H"), None);
        assert_eq!(parse(""), None);
    }

    #[test]
    fn beating() {
        let (six_s, ace_s, six_h) = (card(0, 0), card(0, 8), card(1, 0));
        assert!(beats(ace_s, six_s, 2));
        assert!(!beats(six_s, ace_s, 2));
        assert!(!beats(six_h, six_s, 2));
        assert!(beats(six_h, ace_s, 1));
        assert!(!beats(six_s, six_h, 1));
    }
}
