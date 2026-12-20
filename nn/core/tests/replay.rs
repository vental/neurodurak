//! Replays games recorded by the TypeScript engine and checks, after every attempted move,
//! the error code or the whole state, legal moves and events; in every recorded state
//! also the bot moves and endgame solver results.
//!
//! The recorded games are nn/core/testdata/games.jsonl (rules) and bots.jsonl (bots and the
//! solver): 120 MB, not in git; they come as an archive with the repository's releases.
//! Without them these two tests print a note and pass. Other files: DURAK_GAMES=... or
//! DURAK_BOTS=... cargo test --release --test replay (then a missing file is an error).
//!
//! The TypeScript engine, bots, solver and the recorder that wrote these games are not in
//! this repository: the rules, bots and solver now live only here, in Rust.

use durak_core::bots::{basic_move, bot_move};
use durak_core::counting::{possible_for, unseen};
use durak_core::endgame::{Solution, SolveOptions, rank_moves};
use durak_core::rng::Rng;
use durak_core::text::{event_text, snapshot};
use durak_core::{Action, CardSet, Game, Rules, ThrowIn, cards};
use serde_json::Value;
use std::io::{BufRead, BufReader};

fn card(v: &Value) -> u8 {
    cards::parse(v.as_str().expect("card is a string")).expect("known card")
}

fn card_list(v: &Value) -> Vec<u8> {
    v.as_array().unwrap().iter().map(card).collect()
}

fn action(v: &Value) -> Action {
    match v["type"].as_str().unwrap() {
        "attack" => Action::Attack(card(&v["card"])),
        "beat" => Action::Beat { card: card(&v["card"]), target: v.get("target").map(card) },
        "take" => Action::Take,
        "pass" => Action::Pass,
        t => panic!("unknown action {t}"),
    }
}

fn action_text(a: Action) -> String {
    match a {
        Action::Attack(c) => format!("attack {}", cards::name(c)),
        Action::Beat { card, target: None } => format!("beat {}", cards::name(card)),
        Action::Beat { card, target: Some(t) } => format!("beat {} {}", cards::name(card), cards::name(t)),
        Action::Take => "take".into(),
        Action::Pass => "pass".into(),
    }
}

fn solutions_text(r: Option<Vec<Solution>>) -> String {
    let Some(r) = r else { return "null".into() };
    r.iter()
        .map(|s| {
            let vs = s.vs_cheapest.map_or(String::new(), |v| format!("/{v}"));
            format!("{}={}{vs}", action_text(s.action), s.value)
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn rules(v: &Value) -> Rules {
    let n = |k: &str| v[k].as_u64().unwrap() as usize;
    Rules {
        throw_in: if v["throwIn"] == "neighbors" { ThrowIn::Neighbors } else { ThrowIn::All },
        bout_max: n("boutMax"),
        first_bout_max: n("firstBoutMax"),
        hand_size: n("handSize"),
    }
}

fn events_since(g: &Game, from: usize) -> Vec<String> {
    g.events()[from..].iter().map(event_text).collect()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|e| e.as_str().unwrap().to_string()).collect()
}

#[derive(Default)]
struct Counts {
    games: u32,
    over: u32,
    moves: u32,
    errors: u32,
    bot1: u32,
    bot3: u32,
    bot4: u32,
    solves: u32,
    solved_null: u32,
}

/// Bot moves and solver results recorded for this state must match.
fn check_bots(g: &Game, rec: &Value, where_: &str, n: &mut Counts) {
    let mut rng = Rng::new(1);
    if let Some(want) = rec.get("bot1").and_then(Value::as_str) {
        assert_eq!(action_text(basic_move(g, 1)), want, "{where_}: bot1 move");
        n.bot1 += 1;
    }
    for (key, level, count) in [("bot3", 3, &mut n.bot3), ("bot4", 4, &mut n.bot4)] {
        if let Some(want) = rec.get(key).and_then(Value::as_str) {
            assert_eq!(action_text(bot_move(g, level, &mut rng)), want, "{where_}: {key} move");
            *count += 1;
        }
    }
    let Some(want) = rec.get("solve") else { return };
    let want = strings(want);
    let seat = g.actor().unwrap();
    let (theirs, deck): (CardSet, Vec<u8>) = match rec.get("guess") {
        Some(guess) => {
            (card_list(&guess["theirs"]).iter().fold(0, |m, &c| m | cards::bit(c)), card_list(&guess["deck"]))
        }
        None => {
            let opp = (0..g.players).find(|&s| s != seat as usize && !g.is_out(s)).unwrap();
            (possible_for(g, seat as usize, opp), Vec::new())
        }
    };
    if !deck.is_empty() {
        // The guess must be one the bot could make: unseen cards split between their hand and the deck.
        let mut all = theirs & !g.known((0..g.players).find(|&s| s != seat as usize && !g.is_out(s)).unwrap());
        for &c in &deck[1..] {
            all |= cards::bit(c);
        }
        assert_eq!(all, unseen(g, seat as usize), "{where_}: guess");
    }
    let base = SolveOptions { deck, ..SolveOptions::default() };
    let with = |budget: u32, tiebreak: bool| SolveOptions { budget, tiebreak, ..base.clone() };
    let got: Vec<String> = if base.deck.is_empty() {
        vec![
            rank_moves(g, seat, theirs, &with(300_000, true), false),
            rank_moves(g, seat, theirs, &with(300_000, false), true),
            rank_moves(g, seat, theirs, &with(2000, true), false),
            rank_moves(g, seat, theirs, &with(300, false), false),
        ]
    } else {
        vec![
            rank_moves(g, seat, theirs, &with(200_000, false), false),
            rank_moves(g, seat, theirs, &with(2000, false), false),
            rank_moves(g, seat, theirs, &with(300_000, true), false),
        ]
    }
    .into_iter()
    .map(solutions_text)
    .collect();
    for (mode, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{where_}: solver, mode {mode}");
        n.solves += 1;
        n.solved_null += (w == "null") as u32;
    }
    assert_eq!(got.len(), want.len(), "{where_}: solver modes");
}

fn replay(path: &str) -> Counts {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut n = Counts::default();
    for (no, line) in BufReader::new(file).lines().enumerate() {
        let line = line.unwrap();
        if line.is_empty() {
            continue;
        }
        let rec: Value = serde_json::from_str(&line).unwrap();
        let game_no = n.games + 1;
        let ctx = |step: &str| format!("{path}: game {game_no} (line {}), {step}", no + 1);

        let players = rec["players"].as_u64().unwrap() as usize;
        let mut g = Game::new(players, rules(&rec["rules"]), card_list(&rec["deck"]), true).expect("valid setup");
        let init = &rec["init"];
        assert_eq!(snapshot(&g), init["state"].as_str().unwrap(), "{}", ctx("start"));
        assert_eq!(events_since(&g, 0), strings(&init["events"]), "{}", ctx("start events"));
        check_bots(&g, init, &ctx("start"), &mut n);

        for (i, step) in rec["steps"].as_array().unwrap().iter().enumerate() {
            let seat = step["seat"].as_u64().unwrap() as u8;
            let a = action(&step["action"]);
            let where_ = ctx(&format!("step {}: seat {seat} {a:?}", i + 1));
            let before = snapshot(&g);
            let seq = g.events().len();
            let result = g.act(seat, a);
            match step.get("err").and_then(Value::as_str) {
                Some(code) => {
                    assert_eq!(result.map_err(|e| e.code()), Err(code), "{where_}");
                    assert_eq!(snapshot(&g), before, "{where_}: state changed by a rejected move");
                    n.errors += 1;
                }
                None => {
                    assert_eq!(result, Ok(()), "{where_}");
                    assert_eq!(snapshot(&g), step["state"].as_str().unwrap(), "{where_}");
                    assert_eq!(events_since(&g, seq), strings(&step["events"]), "{where_}: events");
                    check_bots(&g, step, &where_, &mut n);
                    n.moves += 1;
                }
            }
        }
        if rec["end"] == "over" {
            assert!(g.is_over(), "{}", ctx("end"));
            n.over += 1;
        }
        n.games += 1;
    }
    assert!(n.games > 0, "{path}: no games");
    eprintln!(
        "{path}: {} games ({} finished), {} moves, {} rejected moves agree; bot moves: {} level 1, {} level 3, \
         {} level 4; solver results: {} ({} null)",
        n.games, n.over, n.moves, n.errors, n.bot1, n.bot3, n.bot4, n.solves, n.solved_null
    );
    n
}

/// The file to replay: `var` if set, else the one in testdata; `None` (the test is skipped)
/// when that one is missing.
fn path(var: &str, file: &str) -> Option<String> {
    if let Ok(p) = std::env::var(var) {
        return Some(p);
    }
    let p = format!("{}/testdata/{file}", env!("CARGO_MANIFEST_DIR"));
    if std::path::Path::new(&p).exists() {
        return Some(p);
    }
    eprintln!("{p} is missing: replay skipped (the recorded games come with the repository's releases)");
    None
}

#[test]
fn replay_rules() {
    let Some(p) = path("DURAK_GAMES", "games.jsonl") else { return };
    let n = replay(&p);
    assert!(n.bot1 > 0, "no bot1 moves recorded");
}

#[test]
fn replay_bots() {
    let Some(p) = path("DURAK_BOTS", "bots.jsonl") else { return };
    let n = replay(&p);
    assert!(n.bot4 > 0 && n.solves > 0, "no bot or solver results recorded");
}
