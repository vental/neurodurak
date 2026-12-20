//! Bots against each other: who ends up durak.
//!   cargo run --release --example tournament -- [--games 2000] [--threads 12] [--seed 1] bot4 bot1
//! A player is bot1, bot3 or bot4. Player i sits at seat (i + g) mod n in game g.
//! Games are reproducible from the seed; a game cycling past MAX_MOVES is abandoned.

use durak_core::bots::bot_move;
use durak_core::rng::Rng;
use durak_core::{Game, Rules, cards};
use std::time::Instant;

const MAX_MOVES: u32 = 20_000;

#[derive(Clone, Default)]
struct Tally {
    durak: Vec<u64>,
    moves: Vec<u64>,
    nanos: Vec<u128>,
    draws: u64,
    abandoned: u64,
}

fn play(levels: &[u8], games: std::ops::Range<u64>, seed: u64) -> Tally {
    let n = levels.len();
    let mut t = Tally { durak: vec![0; n], moves: vec![0; n], nanos: vec![0; n], ..Tally::default() };
    for g in games {
        let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ g);
        let mut deck = cards::new_deck();
        rng.shuffle(&mut deck);
        // seat -> player index
        let order: Vec<usize> = (0..n).map(|s| (s + n - (g as usize % n)) % n).collect();
        let mut game = Game::new(n, Rules::default(), deck, false).unwrap();
        let mut count = 0;
        while let Some(seat) = game.actor() {
            count += 1;
            if count > MAX_MOVES {
                break;
            }
            let p = order[seat as usize];
            let t0 = Instant::now();
            let a = bot_move(&game, levels[p], &mut rng);
            t.nanos[p] += t0.elapsed().as_nanos();
            t.moves[p] += 1;
            game.act(seat, a).expect("bot move is legal");
        }
        if !game.is_over() {
            t.abandoned += 1;
            continue;
        }
        match game.durak() {
            Some(s) => t.durak[order[s as usize]] += 1,
            None => t.draws += 1,
        }
    }
    t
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
    let levels: Vec<u8> = args
        .iter()
        .map(|a| a.strip_prefix("bot").and_then(|l| l.parse().ok()).unwrap_or_else(|| panic!("unknown player {a}")))
        .collect();
    assert!((2..=6).contains(&levels.len()), "2…6 players");

    let t0 = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            let levels = levels.clone();
            let range = games * i / threads..games * (i + 1) / threads;
            std::thread::spawn(move || play(&levels, range, seed))
        })
        .collect();
    let mut total = Tally {
        durak: vec![0; levels.len()],
        moves: vec![0; levels.len()],
        nanos: vec![0; levels.len()],
        ..Tally::default()
    };
    for h in handles {
        let t = h.join().unwrap();
        for i in 0..levels.len() {
            total.durak[i] += t.durak[i];
            total.moves[i] += t.moves[i];
            total.nanos[i] += t.nanos[i];
        }
        total.draws += t.draws;
        total.abandoned += t.abandoned;
    }
    let played = games - total.abandoned;
    println!("{games} games ({} abandoned), seed {seed}, {:.1} s", total.abandoned, t0.elapsed().as_secs_f64());
    for (i, a) in args.iter().enumerate() {
        let p = total.durak[i] as f64 / played as f64;
        let ci = 1.96 * (p * (1.0 - p) / played as f64).sqrt();
        let ms = total.nanos[i] as f64 / 1e6 / total.moves[i].max(1) as f64;
        println!("  {a:>5}  durak {:5.1}% ± {:.1}  ({} games)  {ms:.2} ms/move", p * 100.0, ci * 100.0, total.durak[i]);
    }
    println!("  draws {} ({:.1}%)", total.draws, total.draws as f64 / played as f64 * 100.0);
}
