//! How much the opponent's moves tell about its hand: a measurement, not a bot.
//!
//! The network plays games against a bot (or against itself). At its decisions while the
//! deck is not empty, the cards it has not seen are dealt at random many times, and every
//! deal is weighed by how likely the opponent's moves were with it (`durak_core::belief`):
//! the network values the moves the opponent had at each of its decisions with the hand
//! the deal gives it, and the chance of the move made goes as exp(value / temperature),
//! with an even pick in the share `floor` of cases. Then the real hand is looked at, and
//! each way of guessing it is scored:
//!
//! - per unseen card, the cross-entropy in nats of "the opponent holds it" (what the
//!   guess head is trained on): for the count alone, for the network's guess, for the
//!   deals weighed by the moves, and for the two together;
//! - per decision, how many nats likelier the real hand becomes once the deals are weighed.
//!
//! Against a bot there is one more weighing, a ceiling and not a fair player: the deals
//! are weighed by the opponent's own rules (the move made is the one the bot makes with
//! that hand, or it is not), as if the network had been told how its opponent plays.
//!
//!   cargo run --release --example belief -- runs/a/last.net --vs bot5 --games 96
//!
//!   WEIGHTS         a file of `python -m durak_train.export`
//!   --vs bot5       the opponent: bot1, bot3, bot4, bot5 or net (the same network, no search)
//!   --games 96      slots; they decide the deals as in `examples/netbot.rs`
//!   --rounds 2      games of a slot (a deal is played twice, the seats swapped)
//!   --seed 7000001
//!   --guesses 512   deals of the unseen cards at a decision
//!   --truths 16     ways of drawing the real hand that are tried
//!   --every 1       measure every n-th decision
//!   --threads N     (default: all cores)
//!   --out FILE      append a JSON line

use durak_core::belief::{Watch, same};
use durak_core::bots::bot_move;
use durak_core::cards::{Card, CardSet, bit, cards_of};
use durak_core::counting::unseen;
use durak_core::duel::{Deals, slot_seed};
use durak_core::encode::{HIST_LEN, STATE_DIM, TOKEN_DIM, Token, encode_history, encode_state};
use durak_core::game::{Game, Phase, Rules};
use durak_core::net::Net;
use durak_core::netbot::{NetBot, Options, Search};
use durak_core::rng::Rng;
use rustc_hash::FxHashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const TEMPS: [f32; 5] = [0.02, 0.05, 0.1, 0.2, 0.5];
const FLOORS: [f32; 3] = [0.01, 0.05, 0.2];
/// Bouts back from the current one whose decisions are read; 99: the whole game.
const WINDOWS: [u32; 5] = [0, 1, 2, 4, 99];
/// Cards in the deck: all decisions, then by stage of the game.
const BINS: [(usize, usize); 6] = [(1, 24), (19, 24), (13, 18), (7, 12), (3, 6), (1, 2)];
const CELLS: usize = WINDOWS.len() * TEMPS.len() * FLOORS.len();
/// Weighing by the opponent's own rules: a window and a floor.
const RULE_CELLS: usize = WINDOWS.len() * FLOORS.len();
/// The opponent's search over the last cards of the deck is slow and partly random: its
/// decisions there are not read by its rules.
const RULES_MIN_DECK: usize = 3;

fn cell(window: usize, temp: usize, floor: usize) -> usize {
    (window * TEMPS.len() + temp) * FLOORS.len() + floor
}

struct Args {
    weights: String,
    /// None: the network itself.
    level: Option<u8>,
    games: usize,
    rounds: u32,
    seed: u64,
    guesses: usize,
    truths: usize,
    every: usize,
    threads: usize,
    out: Option<String>,
}

fn usage(problem: &str) -> ! {
    eprintln!("{problem}\nsee the top of nn/core/examples/belief.rs");
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        weights: String::new(),
        level: Some(5),
        games: 96,
        rounds: 2,
        seed: 7_000_001,
        guesses: 512,
        truths: 16,
        every: 1,
        threads: 0,
        out: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage(&format!("{arg} needs a value")));
        let number = |v: String| v.parse::<u64>().unwrap_or_else(|_| usage(&format!("{v}: not a number")));
        match arg.as_str() {
            "--vs" => {
                let v = value();
                a.level = match v.as_str() {
                    "net" => None,
                    "bot1" | "bot3" | "bot4" | "bot5" => Some(v[3..].parse().unwrap()),
                    _ => usage(&format!("--vs {v}: bot1, bot3, bot4, bot5 or net")),
                }
            }
            "--games" => a.games = number(value()) as usize,
            "--rounds" => a.rounds = number(value()) as u32,
            "--seed" => a.seed = number(value()),
            "--guesses" => a.guesses = number(value()) as usize,
            "--truths" => a.truths = number(value()) as usize,
            "--every" => a.every = number(value()).max(1) as usize,
            "--threads" => a.threads = number(value()) as usize,
            "--out" => a.out = Some(value()),
            _ if arg.starts_with("--") => usage(&format!("{arg}: no such option")),
            _ if a.weights.is_empty() => a.weights = arg,
            _ => usage(&format!("{arg}: one weights file")),
        }
    }
    if a.weights.is_empty() || a.guesses < 2 || a.truths == 0 {
        usage("a weights file, at least two guesses and one truth");
    }
    a
}

/// Sums over decisions; see `Tally::add`.
#[derive(Clone)]
struct Tally {
    decisions: f64,
    /// Unseen cards.
    cards: f64,
    /// Of them in the opponent's hand.
    held: f64,
    /// Nats over the unseen cards: by the count alone, by the guess as is, by the guess
    /// with the count fitted.
    even: f64,
    raw: f64,
    guess: f64,
    /// Nats by which the guess makes the real hand likelier than an even deal.
    guess_gain: f64,
    /// Decisions of the opponent inside every window.
    read: [f64; WINDOWS.len()],
    /// For every cell: nats over the unseen cards by even deals weighed by the moves and
    /// by the guess's deals weighed by them; nats by which each makes the real hand
    /// likelier than an even deal; how many deals the weights are worth, and decisions
    /// where that is under 8.
    moves: Vec<f64>,
    both: Vec<f64>,
    gain: Vec<f64>,
    gain_both: Vec<f64>,
    worth: Vec<f64>,
    thin: Vec<f64>,
    /// The same for the deals weighed by the opponent's own rules, for every rule cell.
    rules: Vec<f64>,
    rules_both: Vec<f64>,
    rules_gain: Vec<f64>,
    rules_gain_both: Vec<f64>,
    rules_worth: Vec<f64>,
}

impl Tally {
    fn new() -> Tally {
        let zeros = || vec![0.0; CELLS];
        Tally {
            decisions: 0.0,
            cards: 0.0,
            held: 0.0,
            even: 0.0,
            raw: 0.0,
            guess: 0.0,
            guess_gain: 0.0,
            read: [0.0; WINDOWS.len()],
            moves: zeros(),
            both: zeros(),
            gain: zeros(),
            gain_both: zeros(),
            worth: zeros(),
            thin: zeros(),
            rules: vec![0.0; RULE_CELLS],
            rules_both: vec![0.0; RULE_CELLS],
            rules_gain: vec![0.0; RULE_CELLS],
            rules_gain_both: vec![0.0; RULE_CELLS],
            rules_worth: vec![0.0; RULE_CELLS],
        }
    }

    fn add(&mut self, o: &Tally) {
        self.decisions += o.decisions;
        self.cards += o.cards;
        self.held += o.held;
        self.even += o.even;
        self.raw += o.raw;
        self.guess += o.guess;
        self.guess_gain += o.guess_gain;
        for (a, b) in self.read.iter_mut().zip(&o.read) {
            *a += b;
        }
        let pairs = [
            (&mut self.moves, &o.moves),
            (&mut self.both, &o.both),
            (&mut self.gain, &o.gain),
            (&mut self.gain_both, &o.gain_both),
            (&mut self.worth, &o.worth),
            (&mut self.thin, &o.thin),
            (&mut self.rules, &o.rules),
            (&mut self.rules_both, &o.rules_both),
            (&mut self.rules_gain, &o.rules_gain),
            (&mut self.rules_gain_both, &o.rules_gain_both),
            (&mut self.rules_worth, &o.rules_worth),
        ];
        for (mine, theirs) in pairs {
            for (a, b) in mine.iter_mut().zip(theirs) {
                *a += b;
            }
        }
    }
}

fn log_mean_exp(x: &[f64]) -> f64 {
    let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return top;
    }
    top + (x.iter().map(|v| (v - top).exp()).sum::<f64>() / x.len() as f64).ln()
}

/// Nats of saying `p` for something that is so (`yes`) or not.
fn nats(p: f64, yes: bool) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    -if yes { p.ln() } else { (1.0 - p).ln() }
}

/// The shift that makes the chances sigmoid(logit + shift) of `cards` add up to `count`.
fn fit_count(logits: &[f32], cards: &[Card], count: usize) -> f64 {
    let (mut low, mut high) = (-60.0, 60.0);
    for _ in 0..60 {
        let mid = (low + high) / 2.0;
        let expected: f64 = cards.iter().map(|&c| 1.0 / (1.0 + (-(logits[c as usize] as f64 + mid)).exp())).sum();
        if expected < count as f64 { low = mid } else { high = mid }
    }
    (low + high) / 2.0
}

/// ln of the chance that exactly `count` of independent events with chances `p` happen.
fn ln_count_chance(p: &[f64], count: usize) -> f64 {
    let mut ways = vec![0.0f64; count + 2];
    ways[0] = 1.0;
    for &p in p {
        for k in (0..=count).rev() {
            ways[k + 1] += ways[k] * p;
            ways[k] *= 1.0 - p;
        }
    }
    ways[count].ln()
}

fn ln_choose(n: usize, k: usize) -> f64 {
    (0..k).map(|i| ((n - i) as f64 / (i + 1) as f64).ln()).sum()
}

/// One decision of the network measured: the sums of a `Tally` for it. None when there
/// is nothing to guess.
fn measure(net: &Net, game: &Game, history: &[Token], watch: &Watch, a: &Args, rng: &mut Rng) -> Option<Tally> {
    let seat = game.actor()? as usize;
    let opp = 1 - seat;
    let truth = game.hand(opp) & !game.known(opp);
    let held = truth.count_ones() as usize;
    let cards: Vec<Card> = cards_of(unseen(game, seat)).collect();
    let n = cards.len();
    if held == 0 || held >= n {
        return None;
    }
    assert_eq!(truth & !cards.iter().fold(0, |m, &c| m | bit(c)), 0, "the hidden cards are unseen ones");
    let has = |set: CardSet, c: Card| set & bit(c) != 0;
    let mut t = Tally::new();
    t.decisions = 1.0;
    t.cards = n as f64;
    t.held = held as f64;
    let base = held as f64 / n as f64;
    t.even = cards.iter().map(|&c| nats(base, has(truth, c))).sum();

    // The network's guess: a chance for every unseen card, and with the count fitted a
    // law over hands (the one `search` deals by).
    let mut state = vec![0.0; STATE_DIM];
    let mut hist = vec![0; HIST_LEN * TOKEN_DIM];
    encode_state(game, seat, &mut state);
    encode_history(history, seat, &mut hist);
    let mut fitted: Vec<f64> = vec![base; 36];
    let guessed = net.guess(&state, &hist);
    if let Some(logits) = &guessed {
        let shift = fit_count(logits, &cards, held);
        for &c in &cards {
            let logit = logits[c as usize] as f64;
            t.raw += nats(1.0 / (1.0 + (-logit).exp()), has(truth, c));
            fitted[c as usize] = (1.0 / (1.0 + (-(logit + shift)).exp())).clamp(1e-6, 1.0 - 1e-6);
            t.guess += nats(fitted[c as usize], has(truth, c));
        }
    }
    // ln of the guess's chance of a hand, up to the same term for every hand.
    let by_guess = |hand: CardSet| -> f64 { cards.iter().map(|&c| -nats(fitted[c as usize], has(hand, c))).sum() };
    if guessed.is_some() {
        let chances: Vec<f64> = cards.iter().map(|&c| fitted[c as usize]).collect();
        t.guess_gain = by_guess(truth) - ln_count_chance(&chances, held) + ln_choose(n, held);
    }

    // Even deals, then the real hand with several ways of drawing it.
    let mut guesses: Vec<CardSet> = Vec::with_capacity(a.guesses + a.truths);
    let mut pool = cards.clone();
    for _ in 0..a.guesses {
        rng.shuffle(&mut pool);
        guesses.push(pool[..held].iter().fold(0, |m, &c| m | bit(c)));
    }
    guesses.extend(std::iter::repeat_n(truth, a.truths));
    let hands: Vec<Vec<CardSet>> =
        guesses.iter().map(|&g| watch.hands(g, 0, rng).expect("any unseen cards fit what was seen")).collect();
    let asked = watch.ask(history, 0, &hands);
    assert!(asked.made.iter().all(|m| m.is_some()), "the opponent's moves are legal with any hand");
    let values = if asked.made.is_empty() {
        Vec::new()
    } else {
        net.values(&asked.state, &asked.hist, &asked.actions, &asked.offsets)
    };
    let guess_weight: Vec<f64> = guesses.iter().map(|&g| by_guess(g)).collect();
    let bout = game.bout_no();
    let firsts: Vec<usize> = WINDOWS.iter().map(|&w| watch.since(bout.saturating_sub(w))).collect();
    for (w, &first) in firsts.iter().enumerate() {
        t.read[w] = (watch.decisions() - first) as f64;
    }

    // The chance of every card by weighed deals, with one deal's worth of the unweighed
    // chance mixed in: a few heavy deals say 0 or 1 too readily. The nats over the unseen
    // cards and how many deals the weights are worth.
    let score = |weights: &[f64], prior: &dyn Fn(Card) -> f64| -> (f64, f64) {
        let top = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = weights.iter().map(|x| (x - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        let worth = total * total / weights.iter().map(|x| x * x).sum::<f64>();
        let extra = total / worth;
        let mut sum = 0.0;
        for &c in &cards {
            let with: f64 = weights.iter().zip(&guesses).filter(|(_, g)| has(**g, c)).map(|(x, _)| x).sum();
            sum += nats((with + extra * prior(c)) / (total + extra), has(truth, c));
        }
        (sum, worth)
    };

    let mut fit = vec![0.0f64; guesses.len()];
    // By the opponent's own rules: for every guess and decision, is the move made the
    // bot's move with that hand, and of how many.
    if let Some(level) = a.level {
        let mut index: FxHashMap<(usize, CardSet), (bool, usize)> = FxHashMap::default();
        let mut legal = Vec::new();
        let by_rules: Vec<Vec<(bool, usize)>> = hands
            .iter()
            .map(|guess| {
                guess
                    .iter()
                    .enumerate()
                    .map(|(d, &hand)| {
                        *index.entry((d, hand)).or_insert_with(|| {
                            let g = watch.position(d, hand);
                            if g.deck_count() < RULES_MIN_DECK {
                                return (true, 1);
                            }
                            g.legal_actions(&mut legal);
                            (same(bot_move(&g, level, &mut Rng::new(1)), watch.action(d)), legal.len())
                        })
                    })
                    .collect()
            })
            .collect();
        for (fi, &floor) in FLOORS.iter().enumerate() {
            for (w, &first) in firsts.iter().enumerate() {
                let i = w * FLOORS.len() + fi;
                for (fit, row) in fit.iter_mut().zip(&by_rules) {
                    *fit = row[first..]
                        .iter()
                        .map(|&(so, of)| ((1.0 - floor as f64) * so as u8 as f64 + floor as f64 / of as f64).ln())
                        .sum();
                }
                let (deals, real) = fit.split_at(a.guesses);
                let real = log_mean_exp(real);
                t.rules_gain[i] = real - log_mean_exp(deals);
                let (sum, worth) = score(deals, &|_| base);
                t.rules[i] = sum;
                t.rules_worth[i] = worth;
                if guessed.is_some() {
                    let both: Vec<f64> = deals.iter().zip(&guess_weight).map(|(x, g)| x + g).collect();
                    t.rules_gain_both[i] = by_guess(truth) + real - log_mean_exp(&both);
                    t.rules_both[i] = score(&both, &|c| fitted[c as usize]).0;
                }
            }
        }
    }
    for (ti, &temp) in TEMPS.iter().enumerate() {
        for (fi, &floor) in FLOORS.iter().enumerate() {
            let chance = asked.log_chances(&values, temp, floor);
            for (w, &first) in firsts.iter().enumerate() {
                let i = cell(w, ti, fi);
                for (fit, rows) in fit.iter_mut().zip(&asked.rows) {
                    *fit = rows[first..].iter().map(|&r| chance[r as usize] as f64).sum();
                }
                let (deals, real) = fit.split_at(a.guesses);
                let real = log_mean_exp(real);
                t.gain[i] = real - log_mean_exp(deals);
                let (sum, worth) = score(deals, &|_| base);
                t.moves[i] = sum;
                t.worth[i] = worth;
                t.thin[i] = (worth < 8.0) as u8 as f64;
                if guessed.is_some() {
                    let both: Vec<f64> = deals.iter().zip(&guess_weight).map(|(x, g)| x + g).collect();
                    t.gain_both[i] = by_guess(truth) + real - log_mean_exp(&both);
                    t.both[i] = score(&both, &|c| fitted[c as usize]).0;
                }
            }
        }
    }
    Some(t)
}

/// The games of one slot: a tally for every bin of `BINS`.
fn play_slot(bot: &NetBot, opponent: Option<&NetBot>, index: usize, a: &Args) -> Vec<Tally> {
    let seed = slot_seed(a.seed, index as u64);
    let mut deals = Deals::new(seed, true);
    let mut tallies = vec![Tally::new(); BINS.len()];
    let mut eligible = 0usize;
    for round in 0..a.rounds {
        let (deck, net_seat) = deals.deal();
        let mut game = Game::new(2, Rules::default(), deck, false).expect("a valid deck");
        let mut history: Vec<Token> = Vec::with_capacity(256);
        let mut watch = Watch::new(net_seat, &game);
        let mut rng = Rng::stream(seed, round as u64);
        let mut sampler = Rng::stream(seed ^ 0x5eed, round as u64);
        let mut legal = Vec::new();
        // Once the deck is gone the hands are known: nothing more to measure.
        while let Some(actor) = game.actor().filter(|_| game.deck_count() > 0) {
            let deal_seed = Search::default().deal_seed(seed, round, history.len());
            let action = if actor as usize == net_seat {
                game.legal_actions(&mut legal);
                if legal.len() > 1 {
                    eligible += 1;
                    if eligible.is_multiple_of(a.every)
                        && let Some(t) = measure(&bot.net, &game, &history, &watch, a, &mut sampler)
                    {
                        let deck = game.deck_count();
                        for (tally, _) in tallies.iter_mut().zip(BINS).filter(|(_, b)| (b.0..=b.1).contains(&deck)) {
                            tally.add(&t);
                        }
                    }
                }
                bot.choose(&game, &history, deal_seed).action
            } else {
                match (a.level, opponent) {
                    (Some(level), _) => bot_move(&game, level, &mut rng),
                    (None, Some(o)) => o.choose(&game, &history, deal_seed).action,
                    (None, None) => unreachable!("an opponent"),
                }
            };
            let before = game.clone();
            let new_bout = game.phase() == Phase::Attack && game.table().is_empty();
            game.act(actor, action).expect("a legal move");
            watch.saw(&before, actor, action, &game, history.len());
            history.push(Token { seat: actor, action, new_bout });
        }
    }
    tallies
}

/// sum(x) / sum(weight) over the slots and 1.96 standard errors of it, the slots being
/// what is independent.
fn ratio(slots: &[Tally], x: impl Fn(&Tally) -> f64, weight: impl Fn(&Tally) -> f64) -> (f64, f64) {
    let (top, bottom): (f64, f64) = slots.iter().fold((0.0, 0.0), |(t, b), s| (t + x(s), b + weight(s)));
    let r = top / bottom;
    let n = slots.len() as f64;
    let squares: f64 = slots.iter().map(|s| (x(s) - r * weight(s)).powi(2)).sum();
    (r, 1.96 * (n / (n - 1.0) * squares).sqrt() / bottom)
}

fn main() {
    let a = parse_args();
    let load = || {
        let bytes = std::fs::read(&a.weights).unwrap_or_else(|e| usage(&format!("{}: {e}", a.weights)));
        Net::from_bytes(&bytes).unwrap_or_else(|e| usage(&format!("{}: {e}", a.weights)))
    };
    let bot = NetBot::new(load(), Options { late: true, ..Options::default() }).unwrap_or_else(|e| usage(&e));
    let opponent = a.level.is_none().then(|| NetBot::new(load(), Options::default()).unwrap());
    let threads = match a.threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    let versus = a.level.map_or("the network itself".to_string(), |l| format!("bot{l}"));
    println!("{}: {}", a.weights, bot.net.note);
    println!(
        "vs {versus}: {} slots of {} games, seed {}; {} even deals and {} ways of the real hand a decision; {threads} threads",
        a.games, a.rounds, a.seed, a.guesses, a.truths
    );

    let started = Instant::now();
    let next = AtomicUsize::new(0);
    let played: Vec<Mutex<Option<Vec<Tally>>>> = (0..a.games).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.min(a.games) {
            scope.spawn(|| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a thread pool");
                pool.install(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= a.games {
                            break;
                        }
                        *played[i].lock().unwrap() = Some(play_slot(&bot, opponent.as_ref(), i, &a));
                    }
                });
            });
        }
    });
    let slots: Vec<Vec<Tally>> =
        played.into_iter().map(|s| s.into_inner().unwrap().expect("every slot is played")).collect();
    let mut bins = vec![Tally::new(); BINS.len()];
    for slot in &slots {
        for (bin, t) in bins.iter_mut().zip(slot) {
            bin.add(t);
        }
    }
    let whole: Vec<Tally> = slots.iter().map(|s| s[0].clone()).collect();
    let all = &bins[0];
    let has_guess = bot.net.config.guess;
    println!(
        "{:.0} decisions of the network measured in {:.0} s (the deck not empty, a choice, cards to guess); {:.1} unseen cards a decision, {:.1} of them in the opponent's hand",
        all.decisions,
        started.elapsed().as_secs_f64(),
        all.cards / all.decisions,
        all.held / all.decisions
    );

    // The best cell by the nats per card of even deals weighed by the moves, and of the two together.
    let best =
        |by: &dyn Fn(&Tally, usize) -> f64| (0..CELLS).min_by(|&i, &j| by(all, i).total_cmp(&by(all, j))).unwrap();
    let best_moves = best(&|t, i| t.moves[i]);
    let best_both = best(&|t, i| t.both[i]);
    let name = |i: usize| {
        let (w, rest) = (i / (TEMPS.len() * FLOORS.len()), i % (TEMPS.len() * FLOORS.len()));
        let window = if WINDOWS[w] == 99 { "the whole game".to_string() } else { format!("{} bouts back", WINDOWS[w]) };
        format!("{window}, temperature {}, floor {}", TEMPS[rest / FLOORS.len()], FLOORS[rest % FLOORS.len()])
    };

    println!("\nnats per unseen card for \"the opponent holds it\" (lower is better), by cards in the deck:");
    let mut header = format!("{:<58}", "");
    for (lo, hi) in BINS {
        write!(header, "{:>8}", format!("{lo}-{hi}")).unwrap();
    }
    println!("{header}");
    let row = |label: &str, by: &dyn Fn(&Tally) -> f64| {
        let mut line = format!("{label:<58}");
        for bin in &bins {
            write!(line, "{:>8.4}", by(bin) / bin.cards).unwrap();
        }
        println!("{line}");
    };
    row("the count alone", &|t| t.even);
    if has_guess {
        row("the network's guess as is", &|t| t.raw);
        row("the network's guess, the count fitted", &|t| t.guess);
    }
    row("even deals weighed by the moves (best setting)", &|t| t.moves[best_moves]);
    if has_guess {
        row("the guess's deals weighed by the moves (best setting)", &|t| t.both[best_both]);
    }
    let mut line = format!("{:<58}", "decisions");
    for bin in &bins {
        write!(line, "{:>8.0}", bin.decisions).unwrap();
    }
    println!("{line}");
    println!("best settings: even deals: {}; with the guess: {}", name(best_moves), name(best_both));

    let (d, e) = ratio(&whole, |t| t.moves[best_moves] - t.even, |t| t.cards);
    println!("\nweighing even deals by the moves, against the count alone: {d:+.4} +- {e:.4} nats a card");
    if has_guess {
        let (d, e) = ratio(&whole, |t| t.guess - t.even, |t| t.cards);
        println!("the guess (count fitted), against the count alone:          {d:+.4} +- {e:.4}");
        let (d, e) = ratio(&whole, |t| t.both[best_both] - t.guess, |t| t.cards);
        println!("the guess's deals weighed by the moves, against the guess:   {d:+.4} +- {e:.4}");
        let (d, e) = ratio(&whole, |t| t.moves[best_moves] - t.guess, |t| t.cards);
        println!("even deals weighed by the moves, against the guess:          {d:+.4} +- {e:.4}");
    }

    println!(
        "\nevery setting, all decisions. nats/card: even deals weighed (against the count alone), the guess's deals weighed (against the guess);"
    );
    println!(
        "gain: nats a decision by which the real hand gets likelier than in an even deal (the guess alone: {:+.3});",
        all.guess_gain / all.decisions
    );
    println!(
        "worth: how many deals the weights of {} even deals are worth, and the share of decisions where under 8",
        a.guesses
    );
    println!(
        "{:>7} {:>5} {:>5} {:>6} | {:>7} {:>16} | {:>7} {:>16} | {:>7} {:>7} | {:>6} {:>5}",
        "window", "temp", "floor", "read", "moves", "vs count", "both", "vs guess", "gain", "gain+g", "worth", "thin"
    );
    for (w, &window) in WINDOWS.iter().enumerate() {
        for (ti, &temp) in TEMPS.iter().enumerate() {
            for (fi, &floor) in FLOORS.iter().enumerate() {
                let i = cell(w, ti, fi);
                let (dm, em) = ratio(&whole, |t| t.moves[i] - t.even, |t| t.cards);
                let (db, eb) = ratio(&whole, |t| t.both[i] - t.guess, |t| t.cards);
                println!(
                    "{:>7} {:>5} {:>5} {:>6.1} | {:>7.4} {:>16} | {:>7.4} {:>16} | {:>+7.3} {:>+7.3} | {:>6.0} {:>4.0}%{}",
                    if window == 99 { "all".to_string() } else { window.to_string() },
                    temp,
                    floor,
                    all.read[w] / all.decisions,
                    all.moves[i] / all.cards,
                    format!("{dm:+.4} +- {em:.4}"),
                    all.both[i] / all.cards,
                    format!("{db:+.4} +- {eb:.4}"),
                    all.gain[i] / all.decisions,
                    all.gain_both[i] / all.decisions,
                    all.worth[i] / all.decisions,
                    100.0 * all.thin[i] / all.decisions,
                    if i == best_moves && i == best_both {
                        "  <- best of both"
                    } else if i == best_moves {
                        "  <- best, even deals"
                    } else if i == best_both {
                        "  <- best, with the guess"
                    } else {
                        ""
                    },
                );
            }
        }
    }

    if a.level.is_some() {
        println!(
            "\na ceiling, not a fair player: the deals weighed by the opponent's own rules (its decisions with under {RULES_MIN_DECK} cards in the deck are not read)"
        );
        println!(
            "{:>7} {:>5} | {:>7} {:>16} | {:>7} {:>16} | {:>7} {:>7} | {:>6}",
            "window", "floor", "rules", "vs count", "both", "vs guess", "gain", "gain+g", "worth"
        );
        for (w, &window) in WINDOWS.iter().enumerate() {
            for (fi, &floor) in FLOORS.iter().enumerate() {
                let i = w * FLOORS.len() + fi;
                let (dm, em) = ratio(&whole, |t| t.rules[i] - t.even, |t| t.cards);
                let (db, eb) = ratio(&whole, |t| t.rules_both[i] - t.guess, |t| t.cards);
                println!(
                    "{:>7} {:>5} | {:>7.4} {:>16} | {:>7.4} {:>16} | {:>+7.3} {:>+7.3} | {:>6.0}",
                    if window == 99 { "all".to_string() } else { window.to_string() },
                    floor,
                    all.rules[i] / all.cards,
                    format!("{dm:+.4} +- {em:.4}"),
                    all.rules_both[i] / all.cards,
                    format!("{db:+.4} +- {eb:.4}"),
                    all.rules_gain[i] / all.decisions,
                    all.rules_gain_both[i] / all.decisions,
                    all.rules_worth[i] / all.decisions,
                );
            }
        }
    }

    if let Some(path) = &a.out {
        let per = |x: f64| x / all.cards;
        let line = format!(
            "{{\"weights\":\"{}\",\"vs\":\"{versus}\",\"slots\":{},\"rounds\":{},\"seed\":{},\"guesses\":{},\"decisions\":{},\"cards\":{},\"count_alone\":{:.5},\"guess_raw\":{:.5},\"guess\":{:.5},\"moves\":{:.5},\"moves_setting\":\"{}\",\"both\":{:.5},\"both_setting\":\"{}\",\"gain\":{:.4},\"gain_both\":{:.4},\"guess_gain\":{:.4}}}\n",
            a.weights,
            a.games,
            a.rounds,
            a.seed,
            a.guesses,
            all.decisions,
            all.cards,
            per(all.even),
            per(all.raw),
            per(all.guess),
            per(all.moves[best_moves]),
            name(best_moves),
            per(all.both[best_both]),
            name(best_both),
            all.gain[best_moves] / all.decisions,
            all.gain_both[best_both] / all.decisions,
            all.guess_gain / all.decisions,
        );
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap_or_else(|e| usage(&format!("{path}: {e}")));
        file.write_all(line.as_bytes()).unwrap();
    }
}
