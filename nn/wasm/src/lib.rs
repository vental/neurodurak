//! `durak-core` for the browser: the game, the bots and the network's bot (`netbot`) as a
//! WebAssembly module. One thread and no clock inside: the page times the calls itself.
//!
//! Built by `nn/wasm/build.sh`. For JavaScript:
//! - `check(weights, cases)`: the forward pass against PyTorch's answers;
//! - `Bot`: a network with its search settings;
//! - `Match`: the games of a slot of `durak_train.evaluate` against a bot of a level, one
//!   step a call (what the timing page and the checks against the native build play);
//! - `Table`: a game by itself, for a page that plays with a person (`web/local-worker.js`):
//!   views and events in the shapes of the TypeScript engine, so the page draws a game in
//!   the browser with the code that draws a game on the server.
//!
//! Seeds are 64-bit (BigInt in JavaScript). Cards are numbers 0..36, suit * 9 + rank, except
//! where a method says it speaks the TypeScript engine's names ("6S", "10H").

use durak_core::bots::bot_move;
use durak_core::duel::{Deals, Duel, Next, slot_seed};
use durak_core::encode::Token;
use durak_core::net::{Cases, Net};
use durak_core::netbot::{Choice, How, NetBot, Options, Search};
use durak_core::rng::Rng;
use durak_core::{Action, Card, CardSet, Event, Game, Phase, Rules, cards, text};
use wasm_bindgen::prelude::*;

fn error(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
}

/// Whether the module was built with 128-bit SIMD.
#[wasm_bindgen]
pub fn simd() -> bool {
    cfg!(target_feature = "simd128")
}

/// The network of a weights file against PyTorch's answers in a cases file
/// (`durak_train.export`). JSON: decisions, moves, value_gap, same_best, guess_gap.
#[wasm_bindgen]
pub fn check(weights: &[u8], cases: &[u8]) -> Result<String, JsError> {
    let net = Net::from_bytes(weights).map_err(error)?;
    let cases = Cases::from_bytes(cases).map_err(error)?;
    let a = net.agreement(&cases);
    let guess = a.guess_gap.map_or("null".to_string(), |g| format!("{g:e}"));
    Ok(format!(
        "{{\"decisions\":{},\"moves\":{},\"value_gap\":{:e},\"same_best\":{},\"guess_gap\":{guess}}}",
        a.decisions, a.moves, a.value_gap, a.same_best
    ))
}

/// How a move was chosen, as a number: 0 the exact endgame, 1 the search over the last
/// cards of the deck, 2 the only legal move, 3 the network, 4 rollouts.
fn how_code(how: How) -> u8 {
    match how {
        How::Endgame => 0,
        How::Late => 1,
        How::Only => 2,
        How::Net => 3,
        How::Search => 4,
    }
}

/// The network's bot.
#[wasm_bindgen]
pub struct Bot {
    bot: NetBot,
}

#[wasm_bindgen]
impl Bot {
    /// `weights`: a file of `durak_train.export`. `search`: the settings of rollouts as
    /// `--search` takes them ("deals=16", "guess=1,deals=64"; "" for the defaults), or
    /// nothing: the network's best move. `late`: bot5's search with one or two cards in
    /// the deck. The budgets: positions that search may visit in one deal, and the solver
    /// in one rollout that reaches the empty deck.
    #[wasm_bindgen(constructor)]
    pub fn new(
        weights: &[u8],
        search: Option<String>,
        late: bool,
        late_budget: u32,
        solve_budget: u32,
    ) -> Result<Bot, JsError> {
        let net = Net::from_bytes(weights).map_err(error)?;
        let search = search.map(|s| Search::parse(&s)).transpose().map_err(error)?;
        let options = Options { search, late, late_budget, solve_budget };
        Ok(Bot { bot: NetBot::new(net, options).map_err(error)? })
    }

    /// Where the weights come from.
    pub fn note(&self) -> String {
        self.bot.net.note.clone()
    }
}

/// What the last move of the network's bot was.
#[derive(Clone, Copy)]
struct Last {
    choice: Choice,
    /// Cards in the deck when it chose.
    deck: u8,
}

/// The games of one slot of a measurement against a bot of a level: the deals, seats and
/// moves of `durak_train.evaluate` and of `examples/netbot.rs`.
#[wasm_bindgen]
pub struct Match {
    seed: u64,
    deals: Deals,
    level: u8,
    play_out: bool,
    round: u32,
    duel: Option<Duel>,
    last: Option<Last>,
}

#[wasm_bindgen]
impl Match {
    /// Slot `index` of the measurement with `seed`. `mirror`: every deal twice, the seats
    /// swapped. `play_out`: play the endgame move by move instead of solving it once.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u64, index: u32, level: u8, mirror: bool, play_out: bool) -> Match {
        let seed = slot_seed(seed, index as u64);
        Match { seed, deals: Deals::new(seed, mirror), level, play_out, round: 0, duel: None, last: None }
    }

    /// Deal the next game of the slot.
    pub fn deal(&mut self) {
        self.duel = Some(Duel::new(self.seed, self.round, self.deals.deal(), self.level, self.play_out));
        self.round += 1;
        self.last = None;
    }

    fn duel(&self) -> Result<&Duel, JsError> {
        self.duel.as_ref().ok_or_else(|| error("no game: call deal() first"))
    }

    fn duel_mut(&mut self) -> Result<&mut Duel, JsError> {
        self.duel.as_mut().ok_or_else(|| error("no game: call deal() first"))
    }

    /// What the game waits for: 0 the network's move, 1 the opponent's, 2 the solve of
    /// the endgame, 3 nothing, it is over.
    pub fn next(&self) -> Result<u8, JsError> {
        Ok(match self.duel()?.next() {
            Next::Net => 0,
            Next::Opponent => 1,
            Next::Solve => 2,
            Next::Over(_) => 3,
        })
    }

    /// The result of a game that is over, for the network: 1 won, 0 a draw, -1 the
    /// durak, -9 the game cycled and was dropped.
    pub fn result(&self) -> Result<i8, JsError> {
        match self.duel()?.next() {
            Next::Over(result) => Ok(result),
            _ => Err(error("the game is not over")),
        }
    }

    /// The endgame's exact value as the result; false when the solver ran out of budget
    /// (the endgame is then played out).
    pub fn solve(&mut self) -> Result<bool, JsError> {
        let duel = self.duel_mut()?;
        if duel.next() != Next::Solve {
            return Err(error("nothing to solve"));
        }
        Ok(duel.solve())
    }

    /// The opponent moves.
    pub fn opponent_move(&mut self) -> Result<(), JsError> {
        let duel = self.duel_mut()?;
        if duel.next() != Next::Opponent {
            return Err(error("not the opponent's move"));
        }
        duel.opponent_move();
        Ok(())
    }

    /// The network's bot moves. How it chose, see `how_code`: 0 the exact endgame, 1 the
    /// search over the last cards of the deck, 2 the only move, 3 the network, 4 rollouts.
    pub fn net_move(&mut self, bot: &Bot) -> Result<u8, JsError> {
        let duel = self.duel_mut()?;
        if duel.next() != Next::Net {
            return Err(error("not the network's move"));
        }
        let deck = duel.game.deck_count() as u8;
        let choice = duel.net_move(&bot.bot);
        self.last = Some(Last { choice, deck });
        Ok(how_code(choice.how))
    }

    /// About the last `net_move`: positions the network valued.
    pub fn positions(&self) -> u32 {
        self.last.map_or(0, |l| l.choice.positions as u32)
    }

    /// About the last `net_move`: the rollouts chose another move than the network's best.
    pub fn switched(&self) -> bool {
        self.last.is_some_and(|l| l.choice.switched)
    }

    /// About the last `net_move`: the search over the last cards of the deck was tried
    /// first and gave no move.
    pub fn late_failed(&self) -> bool {
        self.last.is_some_and(|l| l.choice.late_failed)
    }

    /// About the last `net_move`: cards in the deck when it chose.
    pub fn deck_then(&self) -> u8 {
        self.last.map_or(0, |l| l.deck)
    }

    /// Moves played in the game so far.
    pub fn moves(&self) -> Result<u32, JsError> {
        Ok(self.duel()?.history.len() as u32)
    }

    /// The seat of the network in the game.
    pub fn net_seat(&self) -> Result<u8, JsError> {
        Ok(self.duel()?.net_seat as u8)
    }

    /// The whole state of the game as one line of text (`text::snapshot`).
    pub fn snapshot(&self) -> Result<String, JsError> {
        Ok(text::snapshot(&self.duel()?.game))
    }
}

/// `[kind, card, target]` of a move: kind 1 attack, 2 beat, 3 take, 4 pass; 255 where
/// there is no card or no target.
fn triple(action: Action) -> [u8; 3] {
    match action {
        Action::Attack(card) => [1, card, 255],
        Action::Beat { card, target } => [2, card, target.unwrap_or(255)],
        Action::Take => [3, 255, 255],
        Action::Pass => [4, 255, 255],
    }
}

/// A card as the TypeScript engine names it, quoted for JSON.
fn quoted(c: Card) -> String {
    format!("\"{}\"", cards::name(c))
}

/// `sortHand` of the TypeScript engine: by suit, then rank, trumps last.
fn sorted(set: CardSet, trump_suit: u8) -> Vec<Card> {
    let (trumps, rest): (Vec<Card>, Vec<Card>) = cards::cards_of(set).partition(|&c| cards::suit(c) == trump_suit);
    rest.into_iter().chain(trumps).collect()
}

fn list(cards: impl IntoIterator<Item = Card>) -> String {
    format!("[{}]", cards.into_iter().map(quoted).collect::<Vec<_>>().join(","))
}

fn or_null<T: ToString>(x: Option<T>) -> String {
    x.map_or("null".to_string(), |v| v.to_string())
}

/// A game one on one, by itself.
#[wasm_bindgen]
pub struct Table {
    game: Game,
    history: Vec<Token>,
}

#[wasm_bindgen]
impl Table {
    /// A new game with the deck shuffled by `seed`; who leads is decided by the rules.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u64) -> Table {
        let mut deck = cards::new_deck().to_vec();
        Rng::new(seed).shuffle(&mut deck);
        Table { game: Game::new(2, Rules::default(), deck, true).expect("a valid deck"), history: Vec::new() }
    }

    /// A new game with this deck of 36 cards: index 0 is the face-up trump, cards are
    /// drawn from the end, as in both engines.
    pub fn with_deck(deck: &[u8]) -> Result<Table, JsError> {
        let game = Game::new(2, Rules::default(), deck.to_vec(), true).map_err(|e| error(format!("{e:?}")))?;
        Ok(Table { game, history: Vec::new() })
    }

    /// The seat to move, -1 when the game is over.
    pub fn actor(&self) -> i8 {
        self.game.actor().map_or(-1, |s| s as i8)
    }

    /// The durak's seat; -1 while the game goes on and after a draw.
    pub fn durak(&self) -> i8 {
        self.game.durak().map_or(-1, |s| s as i8)
    }

    pub fn is_over(&self) -> bool {
        self.game.is_over()
    }

    /// Cards in the deck.
    pub fn deck(&self) -> u8 {
        self.game.deck_count() as u8
    }

    /// The legal moves of the seat to move, three numbers each: see `triple`.
    pub fn legal(&self) -> Vec<u8> {
        let mut legal = Vec::new();
        self.game.legal_actions(&mut legal);
        legal.into_iter().flat_map(triple).collect()
    }

    fn apply(&mut self, action: Action) -> Result<(), JsError> {
        let seat = self.game.actor().ok_or_else(|| error("the game is over"))?;
        let new_bout = self.game.phase() == Phase::Attack && self.game.table().is_empty();
        self.game.act(seat, action).map_err(|e| error(e.code()))?;
        self.history.push(Token { seat, action, new_bout });
        Ok(())
    }

    /// The seat to move plays: the numbers of `legal`.
    pub fn play(&mut self, kind: u8, card: u8, target: u8) -> Result<(), JsError> {
        let action = match kind {
            1 => Action::Attack(card),
            2 => Action::Beat { card, target: (target != 255).then_some(target) },
            3 => Action::Take,
            4 => Action::Pass,
            _ => return Err(error("kind: 1 attack, 2 beat, 3 take, 4 pass")),
        };
        self.apply(action)
    }

    /// The seat to move plays, the move as the TypeScript engine names it: `kind` is
    /// "attack", "beat", "take" or "pass", cards are like "10H"; a beat without a target
    /// covers the only unbeaten card.
    pub fn act(&mut self, kind: &str, card: Option<String>, target: Option<String>) -> Result<(), JsError> {
        let parse = |c: Option<String>| -> Result<Card, JsError> {
            c.as_deref().and_then(cards::parse).ok_or_else(|| error("a card like 10H is needed"))
        };
        let action = match kind {
            "attack" => Action::Attack(parse(card)?),
            "beat" => Action::Beat { card: parse(card)?, target: target.map(|t| parse(Some(t))).transpose()? },
            "take" => Action::Take,
            "pass" => Action::Pass,
            _ => return Err(error("kind: attack, beat, take or pass")),
        };
        self.apply(action)
    }

    /// A bot of `level` (1 to 5) plays for the seat to move; the move as in `legal`.
    pub fn bot_move(&mut self, level: u8, seed: u64) -> Result<Vec<u8>, JsError> {
        if !(1..=5).contains(&level) {
            return Err(error("level: 1 to 5"));
        }
        if self.game.actor().is_none() {
            return Err(error("the game is over"));
        }
        let action = bot_move(&self.game, level, &mut Rng::stream(seed, self.history.len() as u64));
        self.apply(action)?;
        Ok(triple(action).to_vec())
    }

    /// The network's bot plays for the seat to move. The move as in `legal`, then how it
    /// was chosen (see `Match::net_move`) and the positions the network valued.
    pub fn net_move(&mut self, bot: &Bot, seed: u64) -> Result<Vec<u32>, JsError> {
        if self.game.actor().is_none() {
            return Err(error("the game is over"));
        }
        let seed = Rng::stream(seed, self.history.len() as u64).next_u64();
        let choice = bot.bot.choose(&self.game, &self.history, seed);
        self.apply(choice.action)?;
        let mut out: Vec<u32> = triple(choice.action).iter().map(|&x| x as u32).collect();
        out.extend([how_code(choice.how) as u32, choice.positions as u32]);
        Ok(out)
    }

    /// The legal moves of the seat to move as `LegalActions` of the TypeScript engine.
    fn legal_json(&self) -> String {
        let g = &self.game;
        let Some(seat) = g.actor() else { return "null".to_string() };
        let legal = g.legal();
        let beat: Vec<String> = sorted(g.hand(seat as usize), g.trump_suit)
            .into_iter()
            .filter_map(|c| legal.beat.iter().find(|b| b.0 == c))
            .map(|&(c, targets)| {
                let open = g.table().iter().filter(|p| p.defense.is_none() && targets & cards::bit(p.attack) != 0);
                format!("{{\"card\":{},\"targets\":{}}}", quoted(c), list(open.map(|p| p.attack)))
            })
            .collect();
        format!(
            "{{\"attack\":{},\"beat\":[{}],\"take\":{},\"pass\":{}}}",
            list(sorted(legal.attack, g.trump_suit)),
            beat.join(","),
            legal.take,
            legal.pass
        )
    }

    /// What `seat` sees: `View` of the TypeScript engine as JSON,
    /// field for field what `Game.viewFor(seat)` gives there.
    pub fn view(&self, seat: u8) -> Result<String, JsError> {
        let g = &self.game;
        if seat as usize >= g.players {
            return Err(error("seat: 0 or 1"));
        }
        let trumps = g.trump_suit;
        let table: Vec<String> = g
            .table()
            .iter()
            .map(|p| {
                let defense = p.defense.map_or("null".to_string(), quoted);
                format!("{{\"attack\":{},\"defense\":{defense},\"by\":{}}}", quoted(p.attack), p.by)
            })
            .collect();
        let players: Vec<String> = (0..g.players)
            .map(|s| {
                format!(
                    "{{\"seat\":{s},\"cardCount\":{},\"out\":{},\"place\":{},\"known\":{}}}",
                    g.hand(s).count_ones(),
                    g.is_out(s),
                    or_null(g.place(s)),
                    list(sorted(g.known(s), trumps))
                )
            })
            .collect();
        let legal = if g.actor() == Some(seat) { self.legal_json() } else { "null".to_string() };
        Ok(format!(
            "{{\"seat\":{seat},\"phase\":\"{}\",\"actor\":{},\"attacker\":{},\"defender\":{},\"trump\":{},\
             \"trumpSuit\":\"{}\",\"deckCount\":{},\"hand\":{},\"table\":[{}],\"taking\":{},\"boutNo\":{},\
             \"boutLimit\":{},\"discard\":{},\"players\":[{}],\"legal\":{legal},\"durak\":{},\"lastSeq\":{}}}",
            g.phase().name(),
            or_null(g.actor()),
            g.attacker(),
            g.defender(),
            quoted(g.trump),
            cards::SUITS[trumps as usize],
            g.deck_count(),
            list(sorted(g.hand(seat as usize), trumps)),
            table.join(","),
            g.taking(),
            g.bout_no(),
            g.bout_limit(),
            list(g.discard().iter().copied()),
            players.join(","),
            or_null(g.durak()),
            g.events().len(),
        ))
    }

    /// The events after number `since` (0: all of them): `GameEvent`s of the TypeScript
    /// engine as JSON. Everything in an event is visible to every seat.
    pub fn events(&self, since: u32) -> String {
        let events = self.game.events().iter().enumerate().skip(since as usize).map(|(i, e)| {
            let body = match e {
                Event::Start { trump, attacker, lowest_trump } => format!(
                    "\"type\":\"start\",\"trump\":{},\"attacker\":{attacker},\"lowestTrump\":{}",
                    quoted(*trump),
                    lowest_trump.map_or("null".to_string(), quoted)
                ),
                Event::Attack { seat, card } => {
                    format!("\"type\":\"attack\",\"seat\":{seat},\"card\":{}", quoted(*card))
                }
                Event::Beat { seat, card, target } => {
                    format!(
                        "\"type\":\"beat\",\"seat\":{seat},\"card\":{},\"target\":{}",
                        quoted(*card),
                        quoted(*target)
                    )
                }
                Event::Take { seat } => format!("\"type\":\"take\",\"seat\":{seat}"),
                Event::Pass { seat } => format!("\"type\":\"pass\",\"seat\":{seat}"),
                Event::BoutEnd { taken, defender, cards } => format!(
                    "\"type\":\"boutEnd\",\"outcome\":\"{}\",\"defender\":{defender},\"cards\":{}",
                    if *taken { "taken" } else { "beaten" },
                    list(cards.iter().copied())
                ),
                Event::Draw { seat, count, trump } => {
                    format!("\"type\":\"draw\",\"seat\":{seat},\"count\":{count},\"trump\":{trump}")
                }
                Event::Out { seat, place } => format!("\"type\":\"out\",\"seat\":{seat},\"place\":{place}"),
                Event::Bout { attacker, defender, bout_no } => {
                    format!("\"type\":\"bout\",\"attacker\":{attacker},\"defender\":{defender},\"boutNo\":{bout_no}")
                }
                Event::Over { durak } => format!("\"type\":\"over\",\"durak\":{}", or_null(*durak)),
            };
            format!("{{\"seq\":{},{body}}}", i + 1)
        });
        format!("[{}]", events.collect::<Vec<_>>().join(","))
    }
}
