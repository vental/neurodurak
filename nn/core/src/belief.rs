//! What the opponent's moves say about the cards it holds.
//!
//! A seat cannot see its opponent's hand, but it saw every move the opponent made, and a
//! move is likelier with some hands than with others: one who takes a six rather than
//! beat it has, most likely, nothing cheap to beat it with. A deal of the hidden cards
//! that makes the opponent's play look strange is a poor guess of how they lie.
//!
//! `Watch` keeps what a seat saw of its opponent: its decisions, the cards it played and
//! when it drew cards unseen. For a guess of the cards the opponent holds unseen now,
//! `Watch::hands` rebuilds the hand it held at each of those decisions, and `Watch::ask`
//! lays out those decisions for the network: what would it do there with that hand?
//! `Asked::log_chances` turns its answer into the chance of the move really made.
//!
//! Only what the seat saw is used: the moves, how many cards were drawn, the cards shown.
//! When the opponent drew each of its unseen cards the seat does not know; `hands` draws
//! that evenly from every way that fits what was seen (a card played before a draw did
//! not come with it).
//!
//! ```text
//! let mut watch = Watch::new(seat, &game);
//! // around every move of the game:
//! watch.saw(&before, actor, action, &after, moves_before);
//! // at a decision of `seat`, for guesses of the opponent's unseen cards:
//! let hands: Vec<Vec<CardSet>> = guesses.iter().filter_map(|&g| watch.hands(g, from, &mut rng)).collect();
//! let asked = watch.ask(&history, from, &hands);
//! let values = net.values(&asked.state, &asked.hist, &asked.actions, &asked.offsets);
//! let chance = asked.log_chances(&values, 0.1, 0.05);
//! // guess i explains the opponent's play as well as the sum of chance[row] over asked.rows[i]
//! ```

use crate::cards::{Card, CardSet, bit, cards_of};
use crate::encode::{ACTION_DIM, HIST_LEN, STATE_DIM, TOKEN_DIM, Token, action_code, encode_history, encode_state};
use crate::game::{Action, Game};
use crate::rng::Rng;
use rustc_hash::FxHashMap;

const ALL: CardSet = (1 << 36) - 1;

/// A decision the opponent made.
struct Seen {
    /// The game before the move, with the cards as they really lay. Never read for what
    /// the watching seat could not see: `Watch::position` deals the hidden cards anew.
    game: Game,
    /// Moves played before it.
    moves: usize,
    action: Action,
}

/// The opponent got cards the seat did not see: the first deal, then draws from the deck.
struct Draw {
    /// Moves played before it.
    moves: usize,
    count: usize,
}

/// What a seat saw of its opponent in a two-player game, from the first move on.
pub struct Watch {
    seat: usize,
    seen: Vec<Seen>,
    draws: Vec<Draw>,
    /// Cards the opponent played that the seat had not known it held, and the moves played
    /// before each.
    played: Vec<(Card, usize)>,
}

/// Cards in the hand of `seat` that its opponent has not seen.
fn unseen_in_hand(g: &Game, seat: usize) -> usize {
    (g.hand(seat) & !g.known(seat)).count_ones() as usize
}

/// The same move, whether or not a beat names the card it covers.
pub fn same(a: Action, b: Action) -> bool {
    match (a, b) {
        (Action::Beat { card: x, target: s }, Action::Beat { card: y, target: t }) => {
            x == y && (s.is_none() || t.is_none() || s == t)
        }
        _ => a == b,
    }
}

impl Watch {
    /// For `seat`, in a game no move of which has been made.
    pub fn new(seat: usize, start: &Game) -> Watch {
        assert_eq!(start.players, 2, "one opponent to watch");
        let first = Draw { moves: 0, count: unseen_in_hand(start, 1 - seat) };
        Watch { seat, seen: Vec::new(), draws: vec![first], played: Vec::new() }
    }

    /// A move was made: the game `before` and `after` it, `moves` played before it.
    pub fn saw(&mut self, before: &Game, actor: u8, action: Action, after: &Game, moves: usize) {
        let opp = 1 - self.seat;
        let mut shown = 0;
        if actor as usize == opp {
            self.seen.push(Seen { game: before.clone(), moves, action });
            let card = match action {
                Action::Attack(c) | Action::Beat { card: c, .. } => Some(c),
                Action::Take | Action::Pass => None,
            };
            if let Some(c) = card.filter(|&c| before.known(opp) & bit(c) == 0) {
                self.played.push((c, moves));
                shown = 1;
            }
        }
        // Counts everyone sees: the hand grew by more than the cards taken from the table.
        let count = (unseen_in_hand(after, opp) + shown).saturating_sub(unseen_in_hand(before, opp));
        if count > 0 {
            self.draws.push(Draw { moves: moves + 1, count });
        }
    }

    /// How many decisions of the opponent were seen.
    pub fn decisions(&self) -> usize {
        self.seen.len()
    }

    /// The bout of decision `d`.
    pub fn bout(&self, d: usize) -> u32 {
        self.seen[d].game.bout_no()
    }

    /// The first decision in bout `bout` or later; `decisions()` when there is none.
    pub fn since(&self, bout: u32) -> usize {
        self.seen.partition_point(|s| s.game.bout_no() < bout)
    }

    /// For a guess of the cards the opponent holds unseen now (`hidden`): the hand it held
    /// at each of its decisions from `from` on. When it drew each unseen card is drawn
    /// evenly from every way that fits what was seen. None when the guess cannot be: the
    /// counts do not add up.
    pub fn hands(&self, hidden: CardSet, from: usize, rng: &mut Rng) -> Option<Vec<CardSet>> {
        let opp = 1 - self.seat;
        // Every card the opponent got unseen, and the moves played before it left the hand.
        let mut cards = self.played.clone();
        cards.extend(cards_of(hidden).map(|c| (c, usize::MAX)));
        // From the last draw back: it brought any of the cards not played before it. A card
        // that fits a draw fits every earlier one, so each step's choice is even whatever
        // the later draws took, and so is the whole.
        let mut drawn_at = vec![0; cards.len()];
        let mut free: Vec<usize> = (0..cards.len()).collect();
        for (j, draw) in self.draws.iter().enumerate().skip(1).rev() {
            let mut fit: Vec<usize> = (0..free.len()).filter(|&k| cards[free[k]].1 >= draw.moves).collect();
            if fit.len() < draw.count {
                return None;
            }
            for n in 0..draw.count {
                let pick = n + rng.below(fit.len() - n);
                fit.swap(n, pick);
            }
            fit.truncate(draw.count);
            fit.sort_unstable_by(|a, b| b.cmp(a));
            for k in fit {
                drawn_at[free[k]] = j;
                free.swap_remove(k);
            }
        }
        if free.len() != self.draws[0].count {
            return None;
        }
        let mut hands = Vec::with_capacity(self.seen.len().saturating_sub(from));
        for seen in &self.seen[from.min(self.seen.len())..] {
            let mut hand = seen.game.known(opp);
            for (&(c, left), &at) in cards.iter().zip(&drawn_at) {
                if self.draws[at].moves <= seen.moves && left >= seen.moves {
                    hand |= bit(c);
                }
            }
            if hand.count_ones() != seen.game.hand(opp).count_ones() {
                return None;
            }
            hands.push(hand);
        }
        Some(hands)
    }

    /// For diagnostics only: the hands the opponent really held at its decisions from
    /// `from` on.
    pub fn peek(&self, from: usize) -> Vec<CardSet> {
        self.seen[from.min(self.seen.len())..].iter().map(|s| s.game.hand(1 - self.seat)).collect()
    }

    /// The move the opponent made at decision `d`.
    pub fn action(&self, d: usize) -> Action {
        self.seen[d].action
    }

    /// The game before decision `d` as it would stand if the opponent held `hand` then.
    /// The deck is the cards that are nowhere else, in any order: the opponent did not see
    /// it either.
    pub fn position(&self, d: usize, hand: CardSet) -> Game {
        let g = &self.seen[d].game;
        let mut elsewhere = hand | g.hand(self.seat);
        for &c in g.discard() {
            elsewhere |= bit(c);
        }
        for p in g.table() {
            elsewhere |= bit(p.attack);
            if let Some(c) = p.defense {
                elsewhere |= bit(c);
            }
        }
        let mut deck = Vec::with_capacity(g.deck_count());
        if g.deck_count() > 0 {
            deck.push(g.trump);
            elsewhere |= bit(g.trump);
        }
        deck.extend(cards_of(!elsewhere & ALL));
        g.with_hidden(1 - self.seat, hand, deck)
    }

    /// The opponent's decisions from `from` on as it saw them with each of `hands` (what
    /// `hands` gave for every guess), for the network to value their moves. `history`: the
    /// moves of the game so far. Decisions that are the same for several guesses are asked
    /// once.
    pub fn ask(&self, history: &[Token], from: usize, hands: &[Vec<CardSet>]) -> Asked {
        let opp = 1 - self.seat;
        let width = HIST_LEN * TOKEN_DIM;
        let mut asked = Asked { offsets: vec![0], ..Asked::default() };
        let mut index: FxHashMap<(usize, CardSet), u32> = FxHashMap::default();
        let mut legal = Vec::new();
        for guess in hands {
            let mut rows = Vec::with_capacity(guess.len());
            for (k, &hand) in guess.iter().enumerate() {
                let d = from + k;
                if let Some(&row) = index.get(&(d, hand)) {
                    rows.push(row);
                    continue;
                }
                let n = asked.made.len();
                let g = self.position(d, hand);
                asked.state.resize((n + 1) * STATE_DIM, 0.0);
                encode_state(&g, opp, &mut asked.state[n * STATE_DIM..]);
                asked.hist.resize((n + 1) * width, 0);
                encode_history(&history[..self.seen[d].moves], opp, &mut asked.hist[n * width..]);
                g.legal_actions(&mut legal);
                for &a in &legal {
                    asked.actions.extend_from_slice(&action_code(a));
                }
                asked.offsets.push((asked.actions.len() / ACTION_DIM) as i64);
                asked.made.push(legal.iter().position(|&a| same(a, self.seen[d].action)));
                index.insert((d, hand), n as u32);
                rows.push(n as u32);
            }
            asked.rows.push(rows);
        }
        asked
    }
}

/// Decisions of the opponent for the network to value, in flat arrays like
/// `search::Batch`.
#[derive(Clone, Debug, Default)]
pub struct Asked {
    /// `rows * STATE_DIM`
    pub state: Vec<f32>,
    /// `rows * HIST_LEN * TOKEN_DIM`
    pub hist: Vec<i64>,
    /// `total moves * ACTION_DIM`: the legal moves of all rows, row after row.
    pub actions: Vec<i64>,
    /// `rows + 1`: the moves of row i are rows `offsets[i]..offsets[i + 1]` of `actions`.
    pub offsets: Vec<i64>,
    /// For every row, the place among its moves of the move the opponent made; None if
    /// with that hand it could not have made it.
    pub made: Vec<Option<usize>>,
    /// For every guess, the rows of the decisions asked, in their order.
    pub rows: Vec<Vec<u32>>,
}

impl Asked {
    /// For every row, the log of the chance of the move the opponent made there, if it
    /// picks among its moves by the network's `values` (one for every move of every row,
    /// as `Net::values` gives them): the chance of a move goes as exp(value / temperature),
    /// and in the share `floor` of cases the pick is even.
    pub fn log_chances(&self, values: &[f32], temperature: f32, floor: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.made.len());
        for (row, made) in self.made.iter().enumerate() {
            let values = &values[self.offsets[row] as usize..self.offsets[row + 1] as usize];
            let Some(made) = *made else {
                out.push(f32::NEG_INFINITY);
                continue;
            };
            let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = values.iter().map(|v| ((v - top) / temperature).exp()).sum();
            let soft = ((values[made] - top) / temperature).exp() / total;
            out.push(((1.0 - floor) * soft + floor / values.len() as f32).ln());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::bot_move;
    use crate::cards::new_deck;
    use crate::counting::unseen;
    use crate::game::{Phase, Rules};

    /// A game of two simple bots up to `stop` moves, watched from `seat`.
    fn watched(seed: u64, seat: usize, stop: usize) -> (Game, Vec<Token>, Watch) {
        let mut rng = Rng::new(seed);
        let mut deck = new_deck().to_vec();
        rng.shuffle(&mut deck);
        let mut game = Game::new(2, Rules::default(), deck, false).unwrap();
        let mut watch = Watch::new(seat, &game);
        let mut history = Vec::new();
        while let Some(actor) = game.actor() {
            if history.len() >= stop {
                break;
            }
            let action = bot_move(&game, 1, &mut rng);
            let before = game.clone();
            let new_bout = game.phase() == Phase::Attack && game.table().is_empty();
            game.act(actor, action).unwrap();
            watch.saw(&before, actor, action, &game, history.len());
            history.push(Token { seat: actor, action, new_bout });
        }
        (game, history, watch)
    }

    /// With the cards the opponent really holds, every way of drawing them gives hands of
    /// the right size with which the moves made were legal, and early in a game, while the
    /// ways are few, one of them gives the hands it really held.
    #[test]
    fn the_real_cards_give_the_real_hands() {
        let (mut early, mut found) = (0, 0);
        for seed in 0..60 {
            for stop in [8, 20, 35, 60] {
                let seat = (seed % 2) as usize;
                let (game, history, watch) = watched(seed, seat, stop);
                if watch.decisions() == 0 {
                    continue;
                }
                let opp = 1 - seat;
                let hidden = game.hand(opp) & !game.known(opp);
                let real = watch.peek(0);
                let mut rng = Rng::new(seed ^ 77);
                let mut hit = false;
                // Early the real way is looked for until it comes up.
                for i in 0..if stop == 8 { 200_000 } else { 50 } {
                    if hit && i >= 50 {
                        break;
                    }
                    let hands = watch.hands(hidden, 0, &mut rng).expect("the real cards fit what was seen");
                    assert_eq!(hands.len(), real.len());
                    for (hand, real) in hands.iter().zip(&real) {
                        assert_eq!(hand.count_ones(), real.count_ones());
                    }
                    let asked = watch.ask(&history, 0, std::slice::from_ref(&hands));
                    assert!(asked.made.iter().all(|m| m.is_some()), "a move made is a legal one");
                    hit |= hands == real;
                }
                if stop == 8 {
                    early += 1;
                    found += hit as usize;
                }
                // Since the last draw nothing is left to guess.
                let from = watch.since(game.bout_no());
                assert_eq!(watch.hands(hidden, from, &mut rng).unwrap(), watch.peek(from));
            }
        }
        assert!(early > 40 && found == early, "the real hands were found in {found} of {early} early positions");
    }

    /// A guess of the hidden cards gives the same hands whatever the opponent really
    /// holds: here the real hidden cards are swapped for others and the game replayed is
    /// not needed, the watch reads only the counts and the cards shown.
    #[test]
    fn hands_come_from_what_was_seen() {
        for seed in 0..40 {
            let seat = (seed % 2) as usize;
            let (game, history, watch) = watched(seed, seat, 30);
            if watch.decisions() == 0 || game.actor().is_none() {
                continue;
            }
            let opp = 1 - seat;
            let count = (game.hand(opp) & !game.known(opp)).count_ones() as usize;
            let mut cards: Vec<Card> = cards_of(unseen(&game, seat)).collect();
            let mut rng = Rng::new(seed);
            for _ in 0..20 {
                rng.shuffle(&mut cards);
                let guess = cards[..count].iter().fold(0, |m, &c| m | bit(c));
                let hands = watch.hands(guess, 0, &mut Rng::new(5)).expect("any unseen cards fit");
                let asked = watch.ask(&history, 0, std::slice::from_ref(&hands));
                assert!(asked.made.iter().all(|m| m.is_some()), "the moves made are legal with any guess");
                for (d, &hand) in hands.iter().enumerate() {
                    let g = watch.position(d, hand);
                    assert_eq!(g.hand(opp), hand);
                    assert_eq!(g.hand(seat), watch.seen[d].game.hand(seat), "the seat's own cards stay");
                    // No card of the guess is one the seat held or saw at that time.
                    assert_eq!(hand & !g.known(opp) & !(guess | watch.played.iter().fold(0, |m, p| m | bit(p.0))), 0);
                }
            }
        }
    }

    /// The chances of a row's moves add up to one, and a move the network values higher
    /// is the likelier.
    #[test]
    fn chances_follow_the_values() {
        let asked =
            Asked { offsets: vec![0, 3, 4], made: vec![Some(1), Some(0)], rows: vec![vec![0, 1]], ..Asked::default() };
        let values = [0.1, 0.4, -0.2, 0.0];
        let mut total = 0.0;
        let mut chances = Vec::new();
        for made in 0..3 {
            let one = Asked { made: vec![Some(made), Some(0)], ..asked.clone() };
            chances.push(one.log_chances(&values, 0.1, 0.05)[0].exp());
            total += chances[made];
        }
        assert!((total - 1.0).abs() < 1e-5);
        assert!(chances[1] > chances[0] && chances[0] > chances[2]);
        // One legal move: it is certain. A move that could not be made: impossible.
        assert!(asked.log_chances(&values, 0.1, 0.05)[1].abs() < 1e-6);
        let never = Asked { made: vec![None, Some(0)], ..asked };
        assert_eq!(never.log_chances(&values, 0.1, 0.05)[0], f32::NEG_INFINITY);
    }
}
