//! Speed of the batched environment with random choices for the network.
//!   [MIN=batch] cargo run --release --example env_bench -- [games] [decisions per game] [opponent: net|bot1|bot3|bot4]...

use durak_core::env::{Player, VecEnv};
use durak_core::rng::Rng;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let games: usize = args.first().map_or(256, |a| a.parse().unwrap());
    let steps: usize = args.get(1).map_or(200, |a| a.parse().unwrap());
    let opponents: Vec<Player> = args[2.min(args.len())..]
        .iter()
        .map(|a| if a == "net" { Player::Net } else { Player::Bot(a.trim_start_matches("bot").parse().unwrap()) })
        .collect();
    let opponents = if opponents.is_empty() { vec![Player::Net] } else { opponents };
    let min: usize = std::env::var("MIN").map_or(games / 2, |m| m.parse().unwrap());
    let env = VecEnv::new(games, 1, opponents.clone());
    let mut rng = Rng::new(2);
    let t = Instant::now();
    let (mut observe, mut step) = (0.0, 0.0);
    let mut decisions = 0;
    let mut batches = 0;
    while decisions < games * steps {
        let t0 = Instant::now();
        let obs = env.observe(min);
        batches += 1;
        decisions += obs.ids.len();
        observe += t0.elapsed().as_secs_f64();
        let choices: Vec<usize> = obs.offsets.windows(2).map(|w| rng.below((w[1] - w[0]) as usize)).collect();
        let t0 = Instant::now();
        env.step(&obs.ids, &choices).unwrap();
        step += t0.elapsed().as_secs_f64();
    }
    let secs = t.elapsed().as_secs_f64();
    let samples = env.take_samples().len();
    let outcomes = env.take_outcomes();
    println!(
        "{opponents:?}: {decisions} decisions in {batches} batches, {secs:.2} s ({:.0}/s; observe {observe:.2} s, step {step:.2} s), {} games, {samples} samples",
        decisions as f64 / secs,
        outcomes.len()
    );
}
