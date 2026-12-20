//! What it costs to solve one-on-one positions exactly while one or two cards are still
//! in the deck, over every deal the player to act cannot rule out.
//!   cargo run --release --example late_bench -- [--games 2000] [--threads 12] [--seed 1] [--budget 300000] bot1 bot1
//!
//! Bots play two-player games. In every game we time, from the view of the seat to act:
//! - deck 0: the first position with the deck gone, solved once (what training does now);
//! - deck 1: the first position with only the face-up trump left. Every unseen card is
//!   in the opponent's hand, so there is one deal: perfect information, one solve;
//! - deck 2: every position with a choice. The unseen cards are the opponent's hidden
//!   cards plus the one deck card above the trump: one deal per unseen card. We solve
//!   the value of each deal, and separately rank every move in each deal (what an
//!   exhaustive bot4 would do instead of its 30 random guesses).

use durak_core::bots::bot_move;
use durak_core::cards::{self, bit, cards_of};
use durak_core::counting::{possible_for, unseen};
use durak_core::endgame::{SolveOptions, rank_moves, solve_endgame};
use durak_core::rng::Rng;
use durak_core::{Game, Rules};
use std::time::Instant;

const MAX_MOVES: u32 = 20_000;

#[derive(Clone, Default)]
struct Kind {
    positions: u64,
    deals: u64,
    solves: u64,
    failed: u64,
    nanos: u128,
    max_nanos: u128,
    /// Positions where some deal could not be solved.
    incomplete: u64,
    /// Deck 2: positions where every deal was solved and they did not all agree.
    mixed: u64,
}

impl Kind {
    fn add(&mut self, o: &Kind) {
        self.positions += o.positions;
        self.deals += o.deals;
        self.solves += o.solves;
        self.failed += o.failed;
        self.nanos += o.nanos;
        self.max_nanos = self.max_nanos.max(o.max_nanos);
        self.incomplete += o.incomplete;
        self.mixed += o.mixed;
    }
}

#[derive(Clone, Default)]
struct Tally {
    games: u64,
    played_nanos: u128,
    bot_nanos: u128,
    d0: Kind,
    d1: Kind,
    d2_value: Kind,
    d2_rank: Kind,
    games_d2: u64,
    /// Deck 2, fully solved positions: the deal average against the game's final result
    /// for the seat to act (n, squared error, sum of results, sum of squared results,
    /// decided games, sign right in decided games).
    oracle: [f64; 6],
}

impl Tally {
    fn add(&mut self, o: &Tally) {
        self.games += o.games;
        self.played_nanos += o.played_nanos;
        self.bot_nanos += o.bot_nanos;
        self.d0.add(&o.d0);
        self.d1.add(&o.d1);
        self.d2_value.add(&o.d2_value);
        self.d2_rank.add(&o.d2_rank);
        self.games_d2 += o.games_d2;
        for i in 0..6 {
            self.oracle[i] += o.oracle[i];
        }
    }
}

/// Solve every deal in `deals` (opponent's hand, deck) with `f`, timing the lot as one position.
fn measure<T>(k: &mut Kind, deals: &[(u64, Vec<u8>)], mut f: impl FnMut(u64, &[u8]) -> Option<T>) -> Vec<Option<T>> {
    let t0 = Instant::now();
    let out: Vec<Option<T>> = deals.iter().map(|(theirs, deck)| f(*theirs, deck)).collect();
    let ns = t0.elapsed().as_nanos();
    k.positions += 1;
    k.deals += deals.len() as u64;
    k.solves += out.len() as u64;
    let failed = out.iter().filter(|o| o.is_none()).count() as u64;
    k.failed += failed;
    k.incomplete += (failed > 0) as u64;
    k.nanos += ns;
    k.max_nanos = k.max_nanos.max(ns);
    out
}

fn play(levels: [u8; 2], games: std::ops::Range<u64>, seed: u64, budget: u32) -> Tally {
    let mut t = Tally::default();
    let opts = |deck: &[u8]| SolveOptions { deck: deck.to_vec(), budget, ..SolveOptions::default() };
    for g in games {
        let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ g);
        let mut deck = cards::new_deck();
        rng.shuffle(&mut deck);
        let mut game = Game::new(2, Rules::default(), deck, false).unwrap();
        let (mut seen0, mut seen1, mut seen2) = (false, false, false);
        let mut count = 0;
        let t_game = Instant::now();
        let mut solve_ns = 0;
        let mut predictions: Vec<(usize, f64)> = Vec::new();
        while let Some(seat) = game.actor() {
            count += 1;
            if count > MAX_MOVES {
                break;
            }
            let s = seat as usize;
            let opp = 1 - s;
            let d = game.deck_count();
            let legal = game.legal();
            let choice = legal.attack != 0 || !legal.beat.is_empty();
            let t_solve = Instant::now();
            if d == 0 && !seen0 {
                seen0 = true;
                let deals = [(possible_for(&game, s, opp), Vec::new())];
                measure(&mut t.d0, &deals, |th, dk| solve_endgame(&game, seat, th, &opts(dk)));
            }
            if d == 1 && !seen1 {
                seen1 = true;
                let theirs = possible_for(&game, s, opp);
                assert_eq!(theirs, game.hand(opp), "with only the trump left, counting knows their hand");
                let deals = [(theirs, vec![game.trump])];
                measure(&mut t.d1, &deals, |th, dk| solve_endgame(&game, seat, th, &opts(dk)));
            }
            if d == 2 && choice {
                seen2 = true;
                let known = game.known(opp);
                let unseen: Vec<u8> = cards_of(unseen(&game, s)).collect();
                let deals: Vec<(u64, Vec<u8>)> = unseen
                    .iter()
                    .map(|&c| (unseen.iter().filter(|&&x| x != c).fold(known, |m, &x| m | bit(x)), vec![game.trump, c]))
                    .collect();
                assert!(deals.iter().all(|(th, _)| th.count_ones() == game.hand(opp).count_ones()));
                let values = measure(&mut t.d2_value, &deals, |th, dk| solve_endgame(&game, seat, th, &opts(dk)));
                if values.iter().all(|v| v.is_some()) {
                    let first = values[0].unwrap().value;
                    t.d2_value.mixed += values.iter().any(|v| v.unwrap().value != first) as u64;
                    let avg = values.iter().map(|v| v.unwrap().value as f64).sum::<f64>() / values.len() as f64;
                    predictions.push((s, avg));
                }
                measure(&mut t.d2_rank, &deals, |th, dk| rank_moves(&game, seat, th, &opts(dk), false));
            }
            solve_ns += t_solve.elapsed().as_nanos();
            let t_bot = Instant::now();
            let a = bot_move(&game, levels[(s + g as usize) % 2], &mut rng);
            t.bot_nanos += t_bot.elapsed().as_nanos();
            game.act(seat, a).expect("bot move is legal");
        }
        if game.is_over() {
            for (s, v) in predictions {
                let r = match game.durak() {
                    None => 0.0,
                    Some(d) if d as usize == s => -1.0,
                    Some(_) => 1.0,
                };
                let o = &mut t.oracle;
                o[0] += 1.0;
                o[1] += (v - r) * (v - r);
                o[2] += r;
                o[3] += r * r;
                if r != 0.0 {
                    o[4] += 1.0;
                    o[5] += (v.signum() == r) as u8 as f64;
                }
            }
        }
        t.games += 1;
        t.games_d2 += seen2 as u64;
        t.played_nanos += t_game.elapsed().as_nanos() - solve_ns;
    }
    t
}

fn line(name: &str, k: &Kind, games: u64) {
    if k.positions == 0 {
        println!("  {name}: none");
        return;
    }
    let ms = k.nanos as f64 / 1e6;
    println!(
        "  {name}: {} positions ({:.2} per game), {:.1} deals each, {:.2} ms per deal, {:.2} ms per position (max {:.0} ms), \
         {:.2} ms per game; failed {:.1}% of deals, {:.1}% of positions incomplete",
        k.positions,
        k.positions as f64 / games as f64,
        k.deals as f64 / k.positions as f64,
        ms / k.solves as f64,
        ms / k.positions as f64,
        k.max_nanos as f64 / 1e6,
        ms / games as f64,
        k.failed as f64 / k.solves as f64 * 100.0,
        k.incomplete as f64 / k.positions as f64 * 100.0,
    );
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut option = |name: &str, fallback: u64| -> u64 {
        match args.iter().position(|a| a == name) {
            Some(i) => {
                let v = args[i + 1].parse().expect("a number");
                args.drain(i..i + 2);
                v
            }
            None => fallback,
        }
    };
    let games = option("--games", 2000);
    let threads = option("--threads", std::thread::available_parallelism().map_or(1, |n| n.get() as u64));
    let seed = option("--seed", 1);
    let budget = option("--budget", 300_000) as u32;
    let levels: Vec<u8> = args
        .iter()
        .map(|a| a.strip_prefix("bot").and_then(|l| l.parse().ok()).unwrap_or_else(|| panic!("unknown player {a}")))
        .collect();
    assert_eq!(levels.len(), 2, "two players");
    let levels = [levels[0], levels[1]];

    let t0 = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            let range = games * i / threads..games * (i + 1) / threads;
            std::thread::spawn(move || play(levels, range, seed, budget))
        })
        .collect();
    let mut t = Tally::default();
    for h in handles {
        t.add(&h.join().unwrap());
    }
    println!(
        "{} games {} vs {}, seed {seed}, budget {budget}, {:.1} s wall on {threads} threads",
        t.games,
        args[0],
        args[1],
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  playing the game: {:.2} ms per game ({:.2} ms of it bot moves); deck 2 with a choice in {:.0}% of games",
        t.played_nanos as f64 / 1e6 / t.games as f64,
        t.bot_nanos as f64 / 1e6 / t.games as f64,
        t.games_d2 as f64 / t.games as f64 * 100.0
    );
    line("deck 0, first position, value", &t.d0, t.games);
    line("deck 1, first position, value", &t.d1, t.games);
    line("deck 2, positions with a choice, value of every deal", &t.d2_value, t.games);
    println!(
        "    deals disagree on the value in {:.1}% of fully solved deck-2 positions",
        t.d2_value.mixed as f64 / (t.d2_value.positions - t.d2_value.incomplete).max(1) as f64 * 100.0
    );
    line("deck 2, positions with a choice, every move ranked in every deal", &t.d2_rank, t.games);
    let o = t.oracle;
    let var = o[3] / o[0] - (o[2] / o[0]).powi(2);
    println!(
        "  deck 2, deal average as a prediction of the result: R² {:.3}, sign right {:.1}% of decided games ({} positions)",
        1.0 - o[1] / o[0] / var,
        o[5] / o[4] * 100.0,
        o[0]
    );
}
