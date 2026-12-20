//! The whole bot in one call: a position in, a move out. The network (`net`), rollouts
//! before the last cards of the deck (`search`), bot5's search over every deal with one
//! or two cards in the deck and the exact endgame once it is empty, in the order
//! `durak_train.play` and `env` put them in when a network is measured:
//!
//! 1. the deck is empty: bot4's exact endgame;
//! 2. one or two cards in the deck, with `Options::late`: bot5's move, where that search
//!    gives one;
//! 3. one legal move: that move;
//! 4. otherwise the network's best move or, with `Options::search`, the best of its best
//!    few by rollouts.
//!
//! One decision at a time and nothing but the position, the moves so far and a seed:
//! this is what runs in the browser.

use crate::bots::{LATE_DECK, LATE_SEARCH_BUDGET, bot_move, late_deck_search};
use crate::encode::{HIST_LEN, STATE_DIM, TOKEN_DIM, Token, action_code, encode_history, encode_state};
use crate::game::{Action, Game};
use crate::net::{Net, best};
use crate::rng::Rng;
use crate::search::{Rollouts, Root};

/// Rollouts of the network's best moves: the settings of `Search` in
/// `nn/train/durak_train/search.py`, with the same defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Search {
    /// Deals of the hidden cards tried for a decision.
    pub deals: usize,
    /// Moves tried: the network's best `top`.
    pub top: usize,
    /// A rollout ends when this many bouts are over, counting the current one.
    pub bouts: u32,
    /// Leave the network's move unless another is better by `z` standard errors of the
    /// difference, deal by deal. 0: the best average.
    pub z: f32,
    /// Search while the deck has at least this many cards.
    pub min_deck: usize,
    /// Deal the hidden cards by the network's guess of the opponent's hand instead of evenly.
    pub guess: bool,
    /// Mixed into the seeds of the deals by whoever plays whole games (`deal_seed`).
    pub seed: u64,
}

impl Default for Search {
    fn default() -> Search {
        Search { deals: 16, top: 4, bouts: 1, z: 1.0, min_deck: 1, guess: false, seed: 1 }
    }
}

impl Search {
    /// `deals=32,top=3` and so on; an empty string is the defaults.
    pub fn parse(text: &str) -> Result<Search, String> {
        let mut s = Search::default();
        for part in text.split(',').filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once('=').filter(|kv| !kv.1.is_empty()).ok_or_else(|| {
                format!("search setting {part:?}: one of deals, top, bouts, z, min_deck, guess, seed with a value")
            })?;
            let bad = |_| format!("search setting {part:?}: not a number");
            match key {
                "deals" => s.deals = value.parse().map_err(bad)?,
                "top" => s.top = value.parse().map_err(bad)?,
                "bouts" => s.bouts = value.parse().map_err(bad)?,
                "z" => s.z = value.parse().map_err(|_| format!("search setting {part:?}: not a number"))?,
                "min_deck" => s.min_deck = value.parse().map_err(bad)?,
                "guess" => s.guess = !matches!(value, "0" | "false" | "no"),
                "seed" => s.seed = value.parse().map_err(bad)?,
                _ => return Err(format!("search setting {part:?}: no such setting")),
            }
        }
        if s.deals == 0 || s.top == 0 || s.bouts == 0 {
            return Err(format!("search {text:?}: deals, top and bouts are at least 1"));
        }
        Ok(s)
    }

    /// The seed of one decision's deals, the same as `VecEnv::rollouts` makes it: from
    /// the seed of the game's slot, the game's number there and the moves played so far.
    pub fn deal_seed(&self, slot_seed: u64, round: u32, moves: usize) -> u64 {
        Rng::stream(self.seed ^ slot_seed, (round as u64) << 32 | moves as u64).next_u64()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Rollouts while the deck is not empty; None: the network's best move.
    pub search: Option<Search>,
    /// With one or two cards in the deck play bot5's move: every deal the seat cannot
    /// rule out solved exactly. The network decides where that gives nothing.
    pub late: bool,
    /// Positions that search may visit in one deal.
    pub late_budget: u32,
    /// Positions the solver may visit to value a rollout that reaches the empty deck.
    pub solve_budget: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options { search: None, late: false, late_budget: LATE_SEARCH_BUDGET, solve_budget: 300_000 }
    }
}

/// What chose a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum How {
    /// The exact endgame (bot4), the deck is empty.
    Endgame,
    /// Bot5's search over every deal, one or two cards in the deck.
    Late,
    /// The only legal move.
    Only,
    /// The network's best move.
    Net,
    /// Rollouts of the network's best moves.
    Search,
}

#[derive(Clone, Copy, Debug)]
pub struct Choice {
    pub action: Action,
    pub how: How,
    /// Positions the network valued for this move.
    pub positions: usize,
    /// The rollouts chose another move than the network's best.
    pub switched: bool,
    /// The search over the last cards of the deck was tried first and gave no move.
    pub late_failed: bool,
}

pub struct NetBot {
    pub net: Net,
    pub options: Options,
}

/// The place (in the network's order, best first) of the move to play: the best by the
/// deals' average among the network's best and the moves better than it by `z` standard
/// errors of the difference, deal by deal; of equals, the network's order decides.
/// `value[k][d]` is the k-th best move in deal d, the same deals for every move; NaN
/// where there is no value. This is `Tried.pick` of `search.py`.
pub fn pick(value: &[Vec<f32>], z: f32) -> usize {
    /// The mean of the values that are there and their number.
    fn mean(values: impl Iterator<Item = f32>) -> (f32, usize) {
        let (sum, n) = values.filter(|x| !x.is_nan()).fold((0.0f32, 0), |(s, n), x| (s + x, n + 1));
        (sum / n as f32, n)
    }
    let Some(first) = value.first() else { return 0 };
    let deals = first.iter().filter(|x| !x.is_nan()).count();
    let mut best = (0, mean(first.iter().copied()).0);
    for (k, row) in value.iter().enumerate().skip(1) {
        let gain = || row.iter().zip(first).map(|(a, b)| a - b);
        let (better, n) = mean(gain());
        let error = if deals > 1 {
            let squares: f32 = gain().filter(|g| !g.is_nan()).map(|g| (g - better) * (g - better)).sum();
            (squares / (n as f32 - 1.0)).sqrt() / (deals as f32).sqrt()
        } else {
            0.0
        };
        let average = mean(row.iter().copied()).0;
        if better > z * error && average > best.1 {
            best = (k, average);
        }
    }
    best.0
}

impl NetBot {
    pub fn new(net: Net, options: Options) -> Result<NetBot, String> {
        if options.search.is_some_and(|s| s.guess) && !net.config.guess {
            return Err("dealing by the guess needs a network with a guess head".into());
        }
        if options.search.is_some_and(|s| s.deals == 0 || s.top == 0 || s.bouts == 0) {
            return Err("a search without deals, moves or bouts".into());
        }
        Ok(NetBot { net, options })
    }

    /// The move for the seat to act in `game`, a two-player game that is not over.
    /// `history`: the moves so far, as `encode::Token`s. `seed`: of this decision's
    /// deals; the same position, history and seed give the same move.
    pub fn choose(&self, game: &Game, history: &[Token], seed: u64) -> Choice {
        assert_eq!(game.players, 2, "the network plays one on one");
        let seat = game.actor().expect("a game waiting for a move");
        let done = |action, how, late_failed| Choice { action, how, positions: 0, switched: false, late_failed };
        if game.deck_count() == 0 {
            return done(bot_move(game, 4, &mut Rng::new(seed)), How::Endgame, false);
        }
        let mut late_failed = false;
        if self.options.late && (1..=LATE_DECK).contains(&game.deck_count()) {
            if let Some(a) = late_deck_search(game, self.options.late_budget) {
                return done(a, How::Late, false);
            }
            late_failed = true;
        }
        let mut legal = Vec::new();
        game.legal_actions(&mut legal);
        if legal.len() == 1 {
            return done(legal[0], How::Only, late_failed);
        }

        let net = &self.net;
        let mut state = vec![0.0; STATE_DIM];
        let mut hist = vec![0; HIST_LEN * TOKEN_DIM];
        encode_state(game, seat as usize, &mut state);
        encode_history(history, seat as usize, &mut hist);
        let actions: Vec<i64> = legal.iter().flat_map(|&a| action_code(a)).collect();
        let context = net.contexts(&state, &hist);
        let values = net.values_from(&context, &state, &actions, &[0, legal.len() as i64]);
        // The moves by the network's values, best first; of equals, the first.
        let mut order: Vec<usize> = (0..legal.len()).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let search = match self.options.search {
            Some(s) if game.deck_count() >= s.min_deck => s,
            _ => return Choice { action: legal[order[0]], how: How::Net, positions: 1, switched: false, late_failed },
        };

        order.truncate(search.top);
        let guess = if search.guess { net.guess_from(&context, &state) } else { None };
        let root = Root {
            game: game.clone(),
            history: history.to_vec(),
            legal: legal.clone(),
            tries: order.clone(),
            seed,
            guess,
        };
        let mut rollouts = Rollouts::new(vec![root], search.deals, search.bouts, self.options.solve_budget);
        let mut positions = 1;
        loop {
            let batch = rollouts.observe();
            if batch.leaf.is_empty() {
                break;
            }
            positions += batch.leaf.len();
            let values = net.values(&batch.state, &batch.hist, &batch.actions, &batch.offsets);
            let (choices, values) = best(&values, &batch.offsets);
            rollouts.step(&choices, &values).expect("a choice and a value for every row");
        }
        let found = rollouts.values();
        let mut value = vec![vec![f32::NAN; search.deals]; order.len()];
        for i in 0..found.value.len() {
            let k = order.iter().position(|&a| a == found.action[i] as usize).expect("a move that was tried");
            value[k][found.deal[i] as usize] = found.value[i];
        }
        let k = pick(&value, search.z);
        Choice { action: legal[order[k]], how: How::Search, positions, switched: k > 0, late_failed }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Phase, Rules};
    use crate::net::tests::random_net;

    #[test]
    fn settings_are_read_as_python_reads_them() {
        assert_eq!(Search::parse("").unwrap(), Search::default());
        let s = Search::parse("deals=64,guess=1,z=0.5,top=3").unwrap();
        assert_eq!((s.deals, s.guess, s.z, s.top, s.bouts, s.min_deck), (64, true, 0.5, 3, 1, 1));
        assert!(!Search::parse("guess=0").unwrap().guess);
        for bad in ["deals", "deals=", "depth=3", "deals=many", "deals=0"] {
            assert!(Search::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_move_picked_is_the_best_of_those_that_beat_the_networks() {
        let nan = f32::NAN;
        // The second move is better in every deal: by any z.
        let clear = vec![vec![0.0, 0.2, -0.4, 0.1], vec![0.5, 0.8, 0.1, 0.5]];
        assert_eq!((pick(&clear, 0.0), pick(&clear, 1.0), pick(&clear, 3.0)), (1, 1, 1));
        // Better on average but not deal by deal: only without a margin.
        let noisy = vec![vec![0.0, 0.0, 0.0, 0.0], vec![1.0, -1.0, 1.0, -0.6]];
        assert_eq!((pick(&noisy, 0.0), pick(&noisy, 1.0)), (1, 0));
        // Of the moves that pass, the best average; equals go to the network's order.
        let three = vec![vec![0.0; 4], vec![0.3, 0.4, 0.3, 0.4], vec![0.6, 0.5, 0.6, 0.5]];
        assert_eq!(pick(&three, 1.0), 2);
        let same = vec![vec![0.1; 4], vec![0.5; 4], vec![0.5; 4]];
        assert_eq!(pick(&same, 1.0), 1);
        // One deal (nothing left to guess): no spread, the better value wins.
        assert_eq!(pick(&[vec![0.0, nan], vec![1.0, nan]], 1.0), 1);
        assert_eq!(pick(&[vec![1.0, nan], vec![1.0, nan]], 1.0), 0);
        // No values at all: the network's move.
        assert_eq!(pick(&[vec![nan; 3], vec![nan; 3]], 1.0), 0);
        assert_eq!(pick(&[], 1.0), 0);
    }

    /// Play games with `bot` choosing for both seats; what chose the moves, by deck size.
    fn play(bot: &NetBot, games: u64) -> Vec<(usize, How, Choice)> {
        let mut seen = Vec::new();
        for g in 0..games {
            let mut rng = Rng::new(g);
            let mut deck = crate::cards::new_deck();
            rng.shuffle(&mut deck);
            let mut game = Game::new(2, Rules::default(), deck, false).unwrap();
            let mut history = Vec::new();
            let mut legal = Vec::new();
            while let Some(seat) = game.actor() {
                let seed = 1000 * g + history.len() as u64;
                let c = bot.choose(&game, &history, seed);
                game.legal_actions(&mut legal);
                assert!(legal.contains(&c.action), "an illegal move by {:?}", c.how);
                let again = bot.choose(&game, &history, seed);
                assert_eq!((again.action, again.how, again.positions), (c.action, c.how, c.positions));
                seen.push((game.deck_count(), c.how, c));
                let new_bout = game.phase() == Phase::Attack && game.table().is_empty();
                history.push(Token { seat, action: c.action, new_bout });
                game.act(seat, c.action).unwrap();
                assert!(history.len() < 2000, "the game does not end");
            }
        }
        seen
    }

    #[test]
    fn every_part_of_the_bot_plays_where_it_should() {
        let search = Search { deals: 4, top: 3, guess: true, ..Search::default() };
        let options = Options { search: Some(search), late: true, late_budget: 20_000, solve_budget: 20_000 };
        let bot = NetBot::new(random_net(1, true), options).unwrap();
        let seen = play(&bot, 12);
        let count = |how: How| seen.iter().filter(|s| s.1 == how).count();
        assert!(count(How::Search) > 50 && count(How::Endgame) > 20 && count(How::Late) > 3 && count(How::Only) > 10);
        for (deck, how, c) in &seen {
            match how {
                How::Endgame => assert_eq!(*deck, 0),
                How::Late => assert!((1..=LATE_DECK).contains(deck)),
                // The position itself at least: rollouts that reach the empty deck or the
                // end of the game need no more of the network.
                How::Search => assert!(*deck >= 1 && c.positions >= 1),
                How::Only => assert!(*deck >= 1 && c.positions == 0),
                How::Net => panic!("the network alone with {deck} cards in the deck"),
            }
        }
        assert!(seen.iter().any(|s| s.2.switched) && seen.iter().any(|s| s.1 == How::Search && !s.2.switched));
        assert!(seen.iter().any(|s| s.1 == How::Search && s.2.positions > 8), "rollouts that ask the network");

        // Without rollouts and without the late search the network decides down to the empty deck.
        let bare = NetBot::new(random_net(1, false), Options::default()).unwrap();
        let seen = play(&bare, 6);
        assert!(seen.iter().all(|s| s.1 != How::Search && s.1 != How::Late && !s.2.switched));
        assert!(seen.iter().any(|s| s.1 == How::Net && s.0 <= LATE_DECK));
        // Rollouts only above a deck size.
        let high =
            Options { search: Some(Search { deals: 2, min_deck: 9, ..Search::default() }), ..Options::default() };
        let seen = play(&NetBot::new(random_net(1, false), high).unwrap(), 6);
        assert!(seen.iter().any(|s| s.1 == How::Search) && seen.iter().all(|s| s.1 != How::Search || s.0 >= 9));
        assert!(seen.iter().any(|s| s.1 == How::Net && s.0 < 9));
    }

    #[test]
    fn dealing_by_the_guess_needs_a_guess_head() {
        let options = Options { search: Some(Search { guess: true, ..Search::default() }), ..Options::default() };
        assert!(NetBot::new(random_net(2, true), options).is_ok());
        assert!(NetBot::new(random_net(2, false), options).is_err());
        let no_deals = Options { search: Some(Search { deals: 0, ..Search::default() }), ..Options::default() };
        assert!(NetBot::new(random_net(2, true), no_deals).is_err());
    }
}
