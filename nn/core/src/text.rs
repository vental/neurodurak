//! Canonical text of a state and of events, the same as in the games recorded from the
//! TypeScript engine (`tests/replay.rs`).
//! Used to check this engine against the TypeScript one; also handy for debugging.

use crate::cards::{Card, CardSet, cards_of, name};
use crate::game::{Event, Game};

fn list(cards: impl Iterator<Item = Card>) -> String {
    let v: Vec<String> = cards.map(name).collect();
    if v.is_empty() { "-".into() } else { v.join(",") }
}

fn set(s: CardSet) -> String {
    list(cards_of(s))
}

fn opt<T: ToString>(x: Option<T>) -> String {
    x.map_or("-".into(), |v| v.to_string())
}

/// The whole state, legal moves of the actor included, as one line.
pub fn snapshot(g: &Game) -> String {
    let table: Vec<String> = g
        .table()
        .iter()
        .map(|p| format!("{}/{}@{}", name(p.attack), p.defense.map_or("-".into(), name), p.by))
        .collect();
    let mut parts = vec![
        format!("phase={}", g.phase().name()),
        format!("actor={}", opt(g.actor())),
        format!("attacker={}", g.attacker()),
        format!("defender={}", g.defender()),
        format!("deck={}", g.deck_count()),
        format!("bout={}", g.bout_no()),
        format!("limit={}", g.bout_limit()),
        format!("taking={}", g.taking() as u8),
        format!("table={}", if table.is_empty() { "-".into() } else { table.join(",") }),
        format!("discard={}", list(g.discard().iter().copied())),
        format!("durak={}", opt(g.durak())),
    ];
    for s in 0..g.players {
        parts.push(format!("p{s}={}|{}|{}|{}", set(g.hand(s)), set(g.known(s)), g.is_out(s) as u8, opt(g.place(s))));
    }
    if g.actor().is_some() {
        let l = g.legal();
        let beat: Vec<String> = l
            .beat
            .iter()
            .map(|&(c, t)| format!("{}>{}", name(c), cards_of(t).map(name).collect::<Vec<_>>().join(".")))
            .collect();
        parts.push(format!(
            "legal={}|{}|{}|{}",
            set(l.attack),
            if beat.is_empty() { "-".into() } else { beat.join(",") },
            l.take as u8,
            l.pass as u8
        ));
    }
    parts.join(" ")
}

pub fn event_text(e: &Event) -> String {
    match e {
        Event::Start { trump, attacker, lowest_trump } => {
            format!("start {} {attacker} {}", name(*trump), lowest_trump.map_or("-".into(), name))
        }
        Event::Attack { seat, card } => format!("attack {seat} {}", name(*card)),
        Event::Beat { seat, card, target } => format!("beat {seat} {} {}", name(*card), name(*target)),
        Event::Take { seat } => format!("take {seat}"),
        Event::Pass { seat } => format!("pass {seat}"),
        Event::BoutEnd { taken, defender, cards } => {
            format!("boutEnd {} {defender} {}", if *taken { "taken" } else { "beaten" }, list(cards.iter().copied()))
        }
        Event::Draw { seat, count, trump } => format!("draw {seat} {count} {}", *trump as u8),
        Event::Out { seat, place } => format!("out {seat} {place}"),
        Event::Bout { attacker, defender, bout_no } => format!("bout {attacker} {defender} {bout_no}"),
        Event::Over { durak } => format!("over {}", opt(*durak)),
    }
}
