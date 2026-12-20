//! Games of the network's bot against a bot of a level, dealt and played as `Slot` of
//! `env.rs` plays them with `solve_at_empty`: the same deals, seats and moves as in the
//! measurements of `durak_train.evaluate`. A game goes one step at a time, so that the
//! caller can time each: `examples/netbot.rs` natively, the WebAssembly build in a browser.
//!
//! The opponent may also be another network's bot (`Duel::against_net`), with the deals
//! and the seats of the games against a bot of a level.

use crate::bots::bot_move;
use crate::cards::{self, Card};
use crate::encode::Token;
use crate::endgame::{SolveOptions, solve_endgame};
use crate::game::{Action, Game, Phase, Rules};
use crate::netbot::{Choice, NetBot};
use crate::rng::Rng;

/// Games that cycle past this many moves are abandoned.
pub const MAX_MOVES: u32 = 20_000;

/// The result of a game that cycled and was dropped.
pub const ABANDONED: i8 = -9;

/// Mixed into the seed of the deals of the opponent's rollouts when it is a network's bot:
/// the two bots of a game never deal the hidden cards from one seed.
const OPPONENT_DEALS: u64 = 0x6f70_706f_6e65_6e74;

/// The seed of slot `index` in a measurement with `seed`.
pub fn slot_seed(seed: u64, index: u64) -> u64 {
    seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(index)
}

/// The deals of a slot, round after round.
pub struct Deals {
    rng: Rng,
    mirror: bool,
    again: Option<(Vec<Card>, usize)>,
}

impl Deals {
    /// `mirror`: every deal twice, the second time with the seats swapped.
    pub fn new(slot_seed: u64, mirror: bool) -> Deals {
        Deals { rng: Rng::new(slot_seed), mirror, again: None }
    }

    /// The next round's deck and the seat of the network.
    pub fn deal(&mut self) -> (Vec<Card>, usize) {
        if let Some(deal) = self.again.take() {
            return deal;
        }
        let mut deck = cards::new_deck().to_vec();
        self.rng.shuffle(&mut deck);
        self.rng.below(1); // which of the opponents: there is one
        let net_seat = self.rng.below(2);
        if self.mirror {
            self.again = Some((deck.clone(), 1 - net_seat));
        }
        (deck, net_seat)
    }
}

/// What a game waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// The game is over: +1 the network won, 0 a draw, -1 it is the durak, or `ABANDONED`.
    Over(i8),
    /// The deck is empty and both sides play the endgame exactly: `Duel::solve`.
    Solve,
    /// `Duel::net_move`.
    Net,
    /// `Duel::opponent_move`, or `Duel::opponent_net_move` when the opponent is a network's bot.
    Opponent,
}

/// One game of a slot.
pub struct Duel {
    pub game: Game,
    /// The moves so far.
    pub history: Vec<Token>,
    pub net_seat: usize,
    /// The level of the bot in the other seat; None: another network's bot plays there.
    level: Option<u8>,
    rng: Rng,
    slot_seed: u64,
    round: u32,
    play_out: bool,
    solved: Option<i8>,
}

impl Duel {
    /// Round `round` of the slot with `slot_seed`, with the deal `Deals::deal` gave for it,
    /// against a bot of `level`. `play_out`: play the endgame move by move instead of
    /// solving it once; that is also how it goes against a bot that does not solve it.
    pub fn new(slot_seed: u64, round: u32, deal: (Vec<Card>, usize), level: u8, play_out: bool) -> Duel {
        Duel::start(slot_seed, round, deal, Some(level), play_out || !(3..=5).contains(&level))
    }

    /// The same round against another network's bot, whose moves are
    /// `Duel::opponent_net_move`. Both bots play the endgame exactly, so it is solved once
    /// unless `play_out`.
    pub fn against_net(slot_seed: u64, round: u32, deal: (Vec<Card>, usize), play_out: bool) -> Duel {
        Duel::start(slot_seed, round, deal, None, play_out)
    }

    fn start(slot_seed: u64, round: u32, deal: (Vec<Card>, usize), level: Option<u8>, play_out: bool) -> Duel {
        let (deck, net_seat) = deal;
        Duel {
            game: Game::new(2, Rules::default(), deck, false).expect("a valid deck"),
            history: Vec::with_capacity(256),
            net_seat,
            level,
            rng: Rng::stream(slot_seed, round as u64),
            slot_seed,
            round,
            play_out,
            solved: None,
        }
    }

    fn result(&self, durak: Option<u8>) -> i8 {
        match durak {
            None => 0,
            Some(d) if d as usize == self.net_seat => -1,
            Some(_) => 1,
        }
    }

    pub fn next(&self) -> Next {
        if let Some(result) = self.solved {
            return Next::Over(result);
        }
        if self.history.len() as u32 >= MAX_MOVES {
            return Next::Over(ABANDONED);
        }
        let Some(seat) = self.game.actor() else { return Next::Over(self.result(self.game.durak())) };
        if self.game.deck_count() == 0 && !self.play_out {
            Next::Solve
        } else if seat as usize == self.net_seat {
            Next::Net
        } else {
            Next::Opponent
        }
    }

    /// The endgame's exact value as the game's result. False when the solver ran out of
    /// budget: the endgame is then played out.
    pub fn solve(&mut self) -> bool {
        let seat = self.game.actor().expect("a game waiting for a move");
        let theirs = self.game.hand(1 - seat as usize);
        match solve_endgame(&self.game, seat, theirs, &SolveOptions::default()) {
            Some(s) if s.value == 0 => self.solved = Some(0),
            Some(s) => self.solved = Some(self.result(Some(if s.value > 0 { 1 - seat } else { seat }))),
            None => self.play_out = true,
        }
        self.solved.is_some()
    }

    /// The network's bot chooses a move and plays it.
    pub fn net_move(&mut self, bot: &NetBot) -> Choice {
        self.choose(bot, false)
    }

    /// The opponent's move when it is a bot of a level.
    pub fn opponent_move(&mut self) -> Action {
        let seat = self.game.actor().expect("a game waiting for a move");
        let level = self.level.expect("the opponent is a network's bot: opponent_net_move");
        let action = bot_move(&self.game, level, &mut self.rng);
        self.play(seat, action);
        action
    }

    /// The opponent's move when it is another network's bot (`Duel::against_net`).
    pub fn opponent_net_move(&mut self, bot: &NetBot) -> Choice {
        assert!(self.level.is_none(), "the opponent is a bot of a level: opponent_move");
        self.choose(bot, true)
    }

    /// The seed of the deals of the next decision's rollouts: the network's bot's, or the
    /// `opponent`'s when that is a network's bot too.
    fn deal_seed(&self, bot: &NetBot, opponent: bool) -> u64 {
        let slot_seed = if opponent { self.slot_seed ^ OPPONENT_DEALS } else { self.slot_seed };
        bot.options.search.unwrap_or_default().deal_seed(slot_seed, self.round, self.history.len())
    }

    fn choose(&mut self, bot: &NetBot, opponent: bool) -> Choice {
        let seat = self.game.actor().expect("a game waiting for a move");
        let choice = bot.choose(&self.game, &self.history, self.deal_seed(bot, opponent));
        self.play(seat, choice.action);
        choice
    }

    fn play(&mut self, seat: u8, action: Action) {
        let new_bout = self.game.phase() == Phase::Attack && self.game.table().is_empty();
        self.history.push(Token { seat, action, new_bout });
        self.game.act(seat, action).expect("a legal move");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::tests::random_net;
    use crate::netbot::{Options, Search};

    /// Every game of a slot ends, a mirrored pair is one deal with the seats swapped, and
    /// the same seeds give the same games.
    #[test]
    fn a_slot_plays_the_same_games_again() {
        let bot = NetBot::new(random_net(3, false), Options::default()).unwrap();
        let play = |slot: u64| -> Vec<(Vec<Card>, usize, i8, usize)> {
            let seed = slot_seed(7, slot);
            let mut deals = Deals::new(seed, true);
            (0..4)
                .map(|round| {
                    let deal = deals.deal();
                    let mut duel = Duel::new(seed, round, deal.clone(), 5, false);
                    let result = loop {
                        match duel.next() {
                            Next::Over(result) => break result,
                            Next::Solve => {
                                duel.solve();
                            }
                            Next::Net => {
                                duel.net_move(&bot);
                            }
                            Next::Opponent => {
                                duel.opponent_move();
                            }
                        }
                    };
                    (deal.0, deal.1, result, duel.history.len())
                })
                .collect()
        };
        for slot in 0..4 {
            let games = play(slot);
            assert_eq!(games, play(slot));
            for pair in games.chunks(2) {
                assert_eq!(pair[0].0, pair[1].0, "one deal");
                assert_eq!(pair[0].1, 1 - pair[1].1, "the seats swapped");
            }
            assert!(games.iter().all(|g| (-1..=1).contains(&g.2)));
        }
        assert_ne!(play(0), play(1));
    }

    /// What a game was: the deck, the seat of the first network, its result and the moves.
    type Played = (Vec<Card>, usize, i8, Vec<Token>);

    /// `rounds` games of a slot between two networks' bots, on mirrored deals.
    fn games_of_nets(bot: &NetBot, other: &NetBot, slot: u64, rounds: u32, play_out: bool) -> Vec<Played> {
        let seed = slot_seed(7, slot);
        let mut deals = Deals::new(seed, true);
        (0..rounds)
            .map(|round| {
                let deal = deals.deal();
                let mut duel = Duel::against_net(seed, round, deal.clone(), play_out);
                let result = loop {
                    match duel.next() {
                        Next::Over(result) => break result,
                        Next::Solve => {
                            duel.solve();
                        }
                        Next::Net => {
                            assert_eq!(duel.game.actor(), Some(duel.net_seat as u8));
                            duel.net_move(bot);
                        }
                        Next::Opponent => {
                            assert_eq!(duel.game.actor(), Some(1 - duel.net_seat as u8));
                            duel.opponent_net_move(other);
                        }
                    }
                };
                (deal.0, deal.1, result, duel.history)
            })
            .collect()
    }

    fn results(games: &[Played]) -> Vec<i8> {
        games.iter().map(|g| g.2).collect()
    }

    /// Two networks' bots, each with rollouts and the search over the last deck cards: the
    /// same seeds give the same games, and a mirrored pair is one deal with the seats swapped.
    #[test]
    fn two_networks_play_the_same_games_again() {
        let search = Search { deals: 3, top: 3, ..Search::default() };
        let options = Options { search: Some(search), late: true, late_budget: 20_000, solve_budget: 20_000 };
        let bot = NetBot::new(random_net(3, false), options).unwrap();
        let by_guess = Options { search: Some(Search { guess: true, ..search }), ..options };
        let other = NetBot::new(random_net(4, true), by_guess).unwrap();
        for slot in 0..3 {
            let games = games_of_nets(&bot, &other, slot, 4, false);
            assert_eq!(games, games_of_nets(&bot, &other, slot, 4, false));
            for pair in games.chunks(2) {
                assert_eq!(pair[0].0, pair[1].0, "one deal");
                assert_eq!(pair[0].1, 1 - pair[1].1, "the seats swapped");
            }
            assert!(games.iter().all(|g| (-1..=1).contains(&g.2)));
        }
        assert_ne!(games_of_nets(&bot, &other, 0, 4, false), games_of_nets(&bot, &other, 1, 4, false));
        // The deals are those the first network meets a bot of a level in.
        let mut deals = Deals::new(slot_seed(7, 2), true);
        for game in games_of_nets(&bot, &other, 2, 4, false) {
            assert_eq!((game.0, game.1), deals.deal());
        }
    }

    /// A bot against its twin, both without rollouts (nothing random in their moves): the
    /// two games of a mirrored pair go move for move the same, so what one twin gets in
    /// the first the other gets in the second. Solved once or played out, the endgame
    /// gives the same result.
    #[test]
    fn twins_split_a_mirrored_pair() {
        let late = Options { late: true, late_budget: 20_000, ..Options::default() };
        let (mut decided, mut all) = (0, 0);
        for options in [Options::default(), late] {
            let bot = NetBot::new(random_net(5, false), options).unwrap();
            let twin = NetBot::new(random_net(5, false), options).unwrap();
            for slot in 0..4 {
                let games = games_of_nets(&bot, &twin, slot, 4, false);
                for pair in games.chunks(2) {
                    assert_eq!(pair[0].3, pair[1].3, "the same moves");
                    assert_eq!(pair[0].2, -pair[1].2, "the same game seen from the two seats");
                }
                if slot < 2 {
                    assert_eq!(results(&games), results(&games_of_nets(&bot, &twin, slot, 4, true)));
                }
                decided += games.iter().filter(|g| g.2 != 0).count();
                all += games.len();
            }
        }
        assert!(decided * 2 > all, "{decided} of {all} games have a durak");
    }

    /// Two different networks without rollouts: swap them, and every game is the other
    /// game of its mirrored pair seen from the other side.
    #[test]
    fn swapped_networks_play_the_mirrored_games() {
        let bot = NetBot::new(random_net(3, false), Options::default()).unwrap();
        let other = NetBot::new(random_net(4, false), Options::default()).unwrap();
        let mut differ = 0;
        for slot in 0..4 {
            let ours = games_of_nets(&bot, &other, slot, 4, false);
            let theirs = games_of_nets(&other, &bot, slot, 4, false);
            for (a, b) in ours.chunks(2).zip(theirs.chunks(2)) {
                assert_eq!((&a[0].3, a[0].2), (&b[1].3, -b[1].2));
                assert_eq!((&a[1].3, a[1].2), (&b[0].3, -b[0].2));
                differ += (a[0].3 != a[1].3) as u32;
            }
        }
        assert!(differ > 4, "two networks play a deal differently from the two seats: {differ} of 8 pairs");
    }

    /// The two bots of a game deal the hidden cards of their rollouts from different
    /// seeds, each from its own at every move; the first network's are those it has
    /// against a bot of a level.
    #[test]
    fn the_two_bots_deal_from_different_seeds() {
        let search = Options { search: Some(Search::default()), ..Options::default() };
        let bot = NetBot::new(random_net(3, false), search).unwrap();
        let seed = slot_seed(7, 0);
        let deal = Deals::new(seed, true).deal();
        let mut duel = Duel::against_net(seed, 0, deal.clone(), false);
        let mut level = Duel::new(seed, 0, deal, 5, false);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..12 {
            assert_eq!(duel.deal_seed(&bot, false), level.deal_seed(&bot, false));
            assert!(seen.insert(duel.deal_seed(&bot, false)) && seen.insert(duel.deal_seed(&bot, true)));
            // Any legal move on: the bot's own.
            let action = bot.choose(&duel.game, &duel.history, 0).action;
            let seat = duel.game.actor().unwrap();
            duel.play(seat, action);
            level.play(seat, action);
        }
        // Without settings of rollouts the seeds are those of the default settings.
        let bare = NetBot::new(random_net(3, false), Options::default()).unwrap();
        assert_eq!(duel.deal_seed(&bare, true), duel.deal_seed(&bot, true));
    }
}
