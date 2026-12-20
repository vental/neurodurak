//! Speed of the bare engine: two-player games with uniformly random moves, events off.
//!   cargo run --release --example bench [games per thread] [threads]

use durak_core::{Game, Rules, cards};
use std::time::Instant;

/// xorshift64*: enough for a benchmark.
fn next(s: &mut u64) -> u64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    s.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn play(games: u64, seed: u64) -> (u64, u64) {
    let mut rng = seed | 1;
    let (mut moves, mut durak0) = (0, 0);
    let mut legal = Vec::new();
    for _ in 0..games {
        let mut deck = cards::new_deck();
        for i in (1..deck.len()).rev() {
            deck.swap(i, (next(&mut rng) % (i as u64 + 1)) as usize);
        }
        let mut g = Game::new(2, Rules::default(), deck, false).unwrap();
        while let Some(seat) = g.actor() {
            g.legal_actions(&mut legal);
            let a = legal[(next(&mut rng) % legal.len() as u64) as usize];
            g.act(seat, a).unwrap();
            moves += 1;
        }
        durak0 += (g.durak() == Some(0)) as u64;
    }
    (moves, durak0)
}

fn main() {
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let games = args.first().copied().unwrap_or(200_000);
    let threads = args.get(1).copied().unwrap_or(1);
    let t = Instant::now();
    let handles: Vec<_> =
        (0..threads).map(|i| std::thread::spawn(move || play(games, 0x9e37_79b9 * (i + 1)))).collect();
    let moves: u64 = handles.into_iter().map(|h| h.join().unwrap().0).sum();
    let secs = t.elapsed().as_secs_f64();
    let total = games * threads;
    println!(
        "{total} games, {moves} moves in {secs:.2} s on {threads} thread(s): {:.0} games/min, {:.1} moves/game",
        total as f64 / secs * 60.0,
        moves as f64 / total as f64
    );
}
