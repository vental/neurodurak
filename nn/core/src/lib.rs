//! Durak rules engine for self-play and training, ported from an engine in TypeScript.

pub mod belief;
pub mod bots;
pub mod cards;
pub mod counting;
pub mod duel;
pub mod encode;
pub mod endgame;
#[cfg(feature = "parallel")]
pub mod env;
pub mod game;
pub mod net;
pub mod netbot;
pub mod rng;
pub mod search;
pub mod text;

pub use cards::{Card, CardSet};
pub use game::{Action, Event, Game, Legal, Pair, Phase, RuleError, Rules, SetupError, ThrowIn};
