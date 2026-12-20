//! The whole bot of `netbot` against the rule-based bots, without Python, and how long
//! its moves take. The deals, the seats and the play are those of
//! `python -m durak_train.evaluate`: the same seed, games and rounds give the same games,
//! so the two can be compared game by game.
//!
//!   cargo run --release --example netbot -- runs/a/last.net --vs bot5:32,bot1:32 \
//!       --search deals=16 --late --threads 10
//!
//! Or against another network's bot, on the same deals and seats, each bot with settings
//! of its own:
//!
//!   cargo run --release --example netbot -- runs/a/last.net --late --search deals=16 \
//!       --vs net:8 --opponent runs/b/last.net --opponent-late --opponent-search deals=16
//!
//!   WEIGHTS            a file of `python -m durak_train.export`
//!   --vs bot5:32       opponents and rounds of `--games` games each (default bot5:8,bot1:8);
//!                      net:32 is the bot of --opponent
//!   --opponent WEIGHTS another network to play against as `net` (alone it means --vs net:8)
//!   --opponent-search SETTINGS   that bot's rollouts, as --search (without it: none)
//!   --opponent-late    that bot's --late
//!   --games 256        games played side by side (slots: they decide the deals)
//!   --seed 7000001
//!   --search SETTINGS  rollouts: deals=16,top=4,bouts=1,z=1,guess=0 (an empty string: the defaults)
//!   --late             with one or two cards in the deck play bot5's search over every deal
//!   --late-budget N    positions that search may visit in one deal (1000000); of both bots
//!   --solve-budget N   positions the solver may visit to value a rollout that reaches
//!                      the empty deck (300000); of both bots
//!   --no-mirror        every deal once instead of twice with the seats swapped
//!   --play-out         play the endgame move by move instead of solving it once (the
//!                      result is the same; this times the endgame's moves)
//!   --threads N        games in parallel (default: all cores). A move is always timed on
//!                      one thread; fewer threads than fast cores keep the times clean
//!   --out FILE         append a JSON line for every opponent
//!   --results FILE     write every game's result: a line a slot, a column a round
//!   --check CASES      compare the network with PyTorch's answers in a cases file and stop

use durak_core::duel::{ABANDONED, Deals, Duel, Next, slot_seed};
use durak_core::net::{Cases, Net};
use durak_core::netbot::{How, NetBot, Options, Search};
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Who the bot plays: a bot of a level or the bot of `--opponent`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Versus {
    Bot(u8),
    Net,
}

impl Versus {
    fn name(self) -> String {
        match self {
            Versus::Bot(level) => format!("bot{level}"),
            Versus::Net => "net".to_string(),
        }
    }
}

struct Args {
    weights: String,
    vs: Vec<(Versus, u32)>,
    opponent: Option<String>,
    opponent_search: Option<Search>,
    opponent_late: bool,
    games: usize,
    seed: u64,
    search: Option<Search>,
    late: bool,
    late_budget: u32,
    solve_budget: u32,
    mirror: bool,
    play_out: bool,
    threads: usize,
    out: Option<String>,
    results: Option<String>,
    check: Option<String>,
}

fn usage(problem: &str) -> ! {
    eprintln!("{problem}\nsee the top of nn/core/examples/netbot.rs");
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        weights: String::new(),
        vs: Vec::new(),
        opponent: None,
        opponent_search: None,
        opponent_late: false,
        games: 256,
        seed: 7_000_001,
        search: None,
        late: false,
        late_budget: Options::default().late_budget,
        solve_budget: Options::default().solve_budget,
        mirror: true,
        play_out: false,
        threads: 0,
        out: None,
        results: None,
        check: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage(&format!("{arg} needs a value")));
        let number = |v: String| v.parse::<u64>().unwrap_or_else(|_| usage(&format!("{arg}: {v:?} is not a number")));
        match arg.as_str() {
            "--vs" => {
                a.vs = value()
                    .split(',')
                    .map(|part| {
                        let (name, rounds) = part.split_once(':').unwrap_or((part, "8"));
                        let level = name.strip_prefix("bot").and_then(|l| l.parse::<u8>().ok());
                        let level = level.filter(|l| durak_core::bots::LEVELS.contains(l));
                        let who = if name == "net" { Some(Versus::Net) } else { level.map(Versus::Bot) };
                        match (who, rounds.parse::<u32>()) {
                            (Some(who), Ok(rounds)) if rounds > 0 => (who, rounds),
                            _ => usage(&format!(
                                "--vs {part:?}: bot1, bot3, bot4, bot5 or net (the bot of --opponent) and rounds, as bot5:32"
                            )),
                        }
                    })
                    .collect()
            }
            "--opponent" => a.opponent = Some(value()),
            "--opponent-search" => a.opponent_search = Some(Search::parse(&value()).unwrap_or_else(|e| usage(&e))),
            "--opponent-late" => a.opponent_late = true,
            "--games" => a.games = number(value()) as usize,
            "--seed" => a.seed = number(value()),
            "--search" => a.search = Some(Search::parse(&value()).unwrap_or_else(|e| usage(&e))),
            "--late" => a.late = true,
            "--late-budget" => a.late_budget = number(value()) as u32,
            "--solve-budget" => a.solve_budget = number(value()) as u32,
            "--no-mirror" => a.mirror = false,
            "--play-out" => a.play_out = true,
            "--threads" => a.threads = number(value()) as usize,
            "--out" => a.out = Some(value()),
            "--results" => a.results = Some(value()),
            "--check" => a.check = Some(value()),
            _ if arg.starts_with("--") => usage(&format!("unknown option {arg}")),
            _ if a.weights.is_empty() => a.weights = arg,
            _ => usage(&format!("one weights file, not also {arg}")),
        }
    }
    if a.weights.is_empty() {
        usage("no weights file");
    }
    if a.vs.is_empty() {
        let bots = vec![(Versus::Bot(5), 8), (Versus::Bot(1), 8)];
        a.vs = if a.opponent.is_some() { vec![(Versus::Net, 8)] } else { bots };
    }
    let net = a.vs.iter().any(|v| v.0 == Versus::Net);
    if net != a.opponent.is_some() {
        usage("--vs net:N and --opponent WEIGHTS go together");
    }
    if a.opponent.is_none() && (a.opponent_search.is_some() || a.opponent_late) {
        usage("--opponent-search and --opponent-late are settings of the bot of --opponent");
    }
    if a.games == 0 || a.mirror && a.vs.iter().any(|v| v.1 % 2 == 1) {
        usage("mirrored deals come in pairs: an even number of rounds (or --no-mirror), and at least one game");
    }
    a
}

/// How long the bot's moves took, in milliseconds, by what chose them.
#[derive(Default)]
struct Timing {
    endgame: Vec<f32>,
    late: Vec<f32>,
    /// The late search gave nothing and the network (or its rollouts) decided: both times.
    late_failed: Vec<f32>,
    net: Vec<f32>,
    /// Rollouts, and the cards in the deck at each.
    search: Vec<f32>,
    search_deck: Vec<u8>,
    /// Positions the network valued in rollouts, and rollouts that changed the move.
    positions: u64,
    switched: u64,
    /// The one-off solves of the endgame (not a move of the bot: the game ends there).
    solve: Vec<f32>,
}

impl Timing {
    fn append(&mut self, mut o: Timing) {
        self.endgame.append(&mut o.endgame);
        self.late.append(&mut o.late);
        self.late_failed.append(&mut o.late_failed);
        self.net.append(&mut o.net);
        self.search.append(&mut o.search);
        self.search_deck.append(&mut o.search_deck);
        self.solve.append(&mut o.solve);
        self.positions += o.positions;
        self.switched += o.switched;
    }
}

fn ms(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

/// Who plays the other seat of a slot's games.
#[derive(Clone, Copy)]
enum Opponent<'a> {
    Bot(u8),
    Net(&'a NetBot),
}

/// The games of one slot against `opponent`: the result of each for the network (+1 win,
/// 0 draw, -1 durak, or ABANDONED) and the time its moves took.
fn play_slot(bot: &NetBot, opponent: Opponent, index: usize, rounds: u32, a: &Args) -> (Vec<i8>, Timing) {
    let seed = slot_seed(a.seed, index as u64);
    let mut deals = Deals::new(seed, a.mirror);
    let mut results = Vec::with_capacity(rounds as usize);
    let mut timing = Timing::default();
    for round in 0..rounds {
        let mut duel = match opponent {
            Opponent::Bot(level) => Duel::new(seed, round, deals.deal(), level, a.play_out),
            Opponent::Net(_) => Duel::against_net(seed, round, deals.deal(), a.play_out),
        };
        results.push(loop {
            match duel.next() {
                Next::Over(result) => break result,
                Next::Solve => {
                    // Both sides play the endgame exactly: its value is the game's result.
                    let t = Instant::now();
                    duel.solve();
                    timing.solve.push(ms(t));
                }
                Next::Opponent => match opponent {
                    Opponent::Bot(_) => {
                        duel.opponent_move();
                    }
                    Opponent::Net(other) => {
                        duel.opponent_net_move(other);
                    }
                },
                Next::Net => {
                    let deck = duel.game.deck_count() as u8;
                    let t = Instant::now();
                    let c = duel.net_move(bot);
                    let took = ms(t);
                    match c.how {
                        _ if c.late_failed => timing.late_failed.push(took),
                        How::Endgame => timing.endgame.push(took),
                        How::Late => timing.late.push(took),
                        How::Net => timing.net.push(took),
                        How::Search => {
                            timing.search.push(took);
                            timing.search_deck.push(deck);
                        }
                        How::Only => {}
                    }
                    if c.how == How::Search {
                        timing.positions += c.positions as u64 - 1;
                        timing.switched += c.switched as u64;
                    }
                }
            }
        });
    }
    (results, timing)
}

/// count, median, 95th and 99th percentile and the largest of `times`.
fn spread(times: &mut [f32]) -> Option<(usize, f32, f32, f32, f32)> {
    if times.is_empty() {
        return None;
    }
    times.sort_by(f32::total_cmp);
    let at = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
    Some((times.len(), at(0.5), at(0.95), at(0.99), times[times.len() - 1]))
}

/// A weights file as a network.
fn load(path: &str) -> Net {
    let bytes = std::fs::read(path).unwrap_or_else(|e| usage(&format!("{path}: {e}")));
    Net::from_bytes(&bytes).unwrap_or_else(|e| usage(&format!("{path}: {e}")))
}

/// What chooses a bot's moves besides its network, in words.
fn describe(play_out: bool, late: bool, search: Option<Search>) -> String {
    format!(
        "endgame: {}{}{}",
        if play_out { "played out" } else { "solver" },
        if late { ", last deck cards: search" } else { "" },
        search.map_or(String::new(), |s| format!(
            ", rollouts: deals {}, top {}, bouts {}, z {}, min_deck {}, guess {}",
            s.deals, s.top, s.bouts, s.z, s.min_deck, s.guess as u8
        )),
    )
}

fn main() {
    let a = parse_args();
    let net = load(&a.weights);
    println!("{}: {}", a.weights, net.note);
    if let Some(path) = &a.check {
        let cases = std::fs::read(path).map_err(|e| e.to_string()).and_then(|b| Cases::from_bytes(&b));
        let cases = cases.unwrap_or_else(|e| usage(&format!("{path}: {e}")));
        let t = Instant::now();
        let g = net.agreement(&cases);
        println!(
            "{path}: {} decisions, {} moves: values within {:.2e} of PyTorch's, the same best move in {}{} ({:.0} µs a decision)",
            g.decisions,
            g.moves,
            g.value_gap,
            g.same_best,
            g.guess_gap.map_or(String::new(), |x| format!(", guesses within {x:.2e}")),
            t.elapsed().as_secs_f64() * 1e6 / g.decisions as f64,
        );
        return;
    }
    let options = Options { search: a.search, late: a.late, late_budget: a.late_budget, solve_budget: a.solve_budget };
    let bot = NetBot::new(net, options).unwrap_or_else(|e| usage(&e));
    let threads = match a.threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    let how = describe(a.play_out, a.late, a.search);
    println!("{how}; {threads} threads");
    // The other network's bot: its own rollouts and late search, the same budgets.
    let other_how = describe(a.play_out, a.opponent_late, a.opponent_search);
    let other = a.opponent.as_ref().map(|path| {
        let net = load(path);
        println!("net is {path}: {}\n    {other_how}", net.note);
        let options = Options { search: a.opponent_search, late: a.opponent_late, ..options };
        NetBot::new(net, options).unwrap_or_else(|e| usage(&format!("--opponent: {e}")))
    });

    for &(versus, rounds) in &a.vs {
        let name = versus.name();
        let opponent = match versus {
            Versus::Bot(level) => Opponent::Bot(level),
            Versus::Net => Opponent::Net(other.as_ref().expect("--vs net comes with --opponent")),
        };
        let started = Instant::now();
        // Every thread plays whole slots inside a pool of its own with one thread: what a
        // move's rollouts split off (they use rayon) then runs on the thread that waits for
        // it. In one shared pool a waiting thread would pick up another slot's games, and
        // their time would be counted as the move's.
        let next = AtomicUsize::new(0);
        let played: Vec<Mutex<Option<(Vec<i8>, Timing)>>> = (0..a.games).map(|_| Mutex::new(None)).collect();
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
                            *played[i].lock().unwrap() = Some(play_slot(&bot, opponent, i, rounds, &a));
                        }
                    });
                });
            }
        });
        let seconds = started.elapsed().as_secs_f64();
        let mut timing = Timing::default();
        let mut results: Vec<Vec<i8>> = Vec::new();
        for slot in played {
            let (r, t) = slot.into_inner().unwrap().expect("every slot is played");
            results.push(r);
            timing.append(t);
        }

        // As `summarize` in play.py: a unit is a game or the two games of a mirrored deal.
        let per = if a.mirror { 2 } else { 1 };
        let (mut units, mut durak, mut won, mut games, mut abandoned) = (Vec::new(), 0usize, 0usize, 0usize, 0usize);
        for unit in results.iter().flat_map(|r| r.chunks(per)) {
            if unit.contains(&ABANDONED) {
                abandoned += unit.len();
                continue;
            }
            games += unit.len();
            durak += unit.iter().filter(|&&r| r == -1).count();
            won += unit.iter().filter(|&&r| r == 1).count();
            units.push(unit.iter().filter(|&&r| r == -1).count() as f64 / per as f64);
        }
        let share = durak as f64 / games as f64;
        let mean = units.iter().sum::<f64>() / units.len() as f64;
        let ci = if a.mirror {
            let var = units.iter().map(|u| (u - mean) * (u - mean)).sum::<f64>() / (units.len() as f64 - 1.0);
            1.96 * var.sqrt() / (units.len() as f64).sqrt()
        } else {
            1.96 * (share * (1.0 - share) / games as f64).sqrt()
        };
        let count = if a.mirror { format!("{} mirrored pairs", units.len()) } else { format!("{games} games") };
        println!(
            "vs {name}: durak {:.1}% ± {:.1}, won {:.1}%, draws {:.1}% ({count}, {seconds:.0} s{})",
            100.0 * share,
            100.0 * ci,
            100.0 * won as f64 / games as f64,
            100.0 * (games - durak - won) as f64 / games as f64,
            if abandoned > 0 { format!(", {abandoned} abandoned") } else { String::new() },
        );

        let searched = timing.search.len().max(1) as f64;
        if !timing.search.is_empty() {
            println!(
                "    rollouts: {:.1} decisions a game, another move than the network's in {:.1}% of them, {:.0} positions a decision",
                timing.search.len() as f64 / games as f64,
                100.0 * timing.switched as f64 / searched,
                timing.positions as f64 / searched,
            );
        }
        // Against a network: which one and how its bot plays.
        let whose = match (versus, &a.opponent) {
            (Versus::Net, Some(path)) => format!(", \"opponent_weights\": {path:?}, \"opponent_how\": {other_how:?}"),
            _ => String::new(),
        };
        let mut record = format!(
            "{{\"weights\": {:?}, \"opponent\": \"{name}\"{whose}, \"how\": {how:?}, \"games\": {games}, \"abandoned\": {abandoned}, \
             \"durak\": {share:.6}, \"durak_ci\": {ci:.6}, \"won\": {:.6}, \"mirror\": {}, \"seed\": {}, \"slots\": {}, \"rounds\": {rounds}, \
             \"seconds\": {seconds:.1}, \"threads\": {}, \"search_positions\": {:.1}, \"search_switched\": {:.4}, \"ms\": {{",
            a.weights,
            won as f64 / games as f64,
            a.mirror,
            a.seed,
            a.games,
            threads,
            timing.positions as f64 / searched,
            timing.switched as f64 / searched,
        );
        println!("    a move of the bot, ms:          moves   median      95%      99%      max");
        // Rollouts by the cards in the deck: with few, they reach the empty deck and the solver.
        let by_deck = |from: u8, to: u8| -> Vec<f32> {
            let at = timing.search.iter().zip(&timing.search_deck).filter(|x| (from..=to).contains(x.1));
            at.map(|x| *x.0).collect()
        };
        let (mut many, mut few, mut last) = (by_deck(7, 36), by_deck(3, 6), by_deck(1, 2));
        let rows: [(&str, &str, &mut Vec<f32>); 9] = [
            ("net", "the network", &mut timing.net),
            ("search", "rollouts", &mut timing.search),
            ("search_deck_7", "  7 or more cards in the deck", &mut many),
            ("search_deck_3", "  3 to 6", &mut few),
            ("search_deck_1", "  1 or 2", &mut last),
            ("late", "last deck cards: search", &mut timing.late),
            ("late_failed", "  that gave nothing, then the rest", &mut timing.late_failed),
            ("endgame", "endgame move (solver)", &mut timing.endgame),
            ("solve", "the endgame solved once", &mut timing.solve),
        ];
        let mut first = true;
        for (key, name, times) in rows {
            let Some((n, median, p95, p99, max)) = spread(times) else { continue };
            println!("    {name:<34}{n:>8} {median:>8.2} {p95:>8.2} {p99:>8.2} {max:>8.1}");
            let _ = write!(
                record,
                "{}\"{key}\": {{\"n\": {n}, \"median\": {median:.3}, \"p95\": {p95:.3}, \"p99\": {p99:.3}, \"max\": {max:.2}}}",
                if first { "" } else { ", " }
            );
            first = false;
        }
        record.push_str("}}");
        if let Some(path) = &a.out {
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("the --out file");
            writeln!(f, "{record}").expect("the --out file");
        }
        if let Some(path) = &a.results {
            let path = if a.vs.len() > 1 { format!("{path}.{name}") } else { path.clone() };
            let lines: Vec<String> =
                results.iter().map(|r| r.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")).collect();
            std::fs::write(&path, lines.join("\n") + "\n").expect("the --results file");
        }
    }
}
