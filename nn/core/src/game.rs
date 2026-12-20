//! The rules, move for move the same as the TypeScript engine they were ported from.
//!
//! Any change here must keep `tests/replay.rs` passing against the games recorded from the
//! TypeScript engine: same legal moves, same state and same events after every move.

use crate::cards::{Card, CardSet, beats, bit, cards_of, rank, rank_mask, suit};

pub const MAX_PLAYERS: usize = 6;

/// Who may throw in: every non-defender, or only the lead attacker and the defender's other neighbour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThrowIn {
    All,
    Neighbors,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    pub throw_in: ThrowIn,
    /// Attack cards allowed in one bout.
    pub bout_max: usize,
    /// Attack cards allowed in the first bout of the game.
    pub first_bout_max: usize,
    pub hand_size: usize,
}

impl Default for Rules {
    fn default() -> Self {
        Rules { throw_in: ThrowIn::All, bout_max: 6, first_bout_max: 6, hand_size: 6 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Attack,
    Defend,
    Throw,
    Over,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::Attack => "attack",
            Phase::Defend => "defend",
            Phase::Throw => "throw",
            Phase::Over => "over",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Lead a bout or throw in a card of a rank already on the table.
    Attack(Card),
    /// Cover an unbeaten attack card. `target` may be omitted when only one card is unbeaten.
    Beat { card: Card, target: Option<Card> },
    /// Defender gives up and will pick up the table.
    Take,
    /// Attacker declines to throw in more cards.
    Pass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub attack: Card,
    pub defense: Option<Card>,
    /// Who played the attack card.
    pub by: u8,
}

/// Everything in an event is visible to every seat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Start {
        trump: Card,
        attacker: u8,
        lowest_trump: Option<Card>,
    },
    Attack {
        seat: u8,
        card: Card,
    },
    Beat {
        seat: u8,
        card: Card,
        target: Card,
    },
    Take {
        seat: u8,
    },
    Pass {
        seat: u8,
    },
    BoutEnd {
        taken: bool,
        defender: u8,
        cards: Vec<Card>,
    },
    /// `trump` when the face-up trump card was among the cards drawn.
    Draw {
        seat: u8,
        count: u8,
        trump: bool,
    },
    Out {
        seat: u8,
        place: u8,
    },
    Bout {
        attacker: u8,
        defender: u8,
        bout_no: u32,
    },
    Over {
        durak: Option<u8>,
    },
}

/// A move that is not allowed; the state is then unchanged. Codes as in TypeScript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleError {
    BadSeat,
    GameOver,
    NotYourTurn,
    WrongPhase,
    NotInHand,
    IllegalAttack,
    TargetRequired,
    BadTarget,
    CannotBeat,
}

impl RuleError {
    pub fn code(self) -> &'static str {
        match self {
            RuleError::BadSeat => "bad_seat",
            RuleError::GameOver => "game_over",
            RuleError::NotYourTurn => "not_your_turn",
            RuleError::WrongPhase => "wrong_phase",
            RuleError::NotInHand => "not_in_hand",
            RuleError::IllegalAttack => "illegal_attack",
            RuleError::TargetRequired => "target_required",
            RuleError::BadTarget => "bad_target",
            RuleError::CannotBeat => "cannot_beat",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupError {
    Players,
    EmptyDeck,
    NotACard(Card),
    Duplicate(Card),
}

/// Legal moves of the seat that must act.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Legal {
    pub attack: CardSet,
    /// For each card that can beat something: which unbeaten attack cards it can cover.
    pub beat: Vec<(Card, CardSet)>,
    pub take: bool,
    pub pass: bool,
}

#[derive(Clone, Debug)]
pub struct Game {
    pub rules: Rules,
    pub players: usize,
    pub trump: Card,
    pub trump_suit: u8,

    initial_deck: Vec<Card>,
    /// Index 0 is the face-up trump; cards are drawn from the end.
    deck: Vec<Card>,
    hands: [CardSet; MAX_PLAYERS],
    /// Cards publicly known to be in each hand.
    known: [CardSet; MAX_PLAYERS],
    out: [bool; MAX_PLAYERS],
    /// 0 = still playing; 1 = first to go out.
    place: [u8; MAX_PLAYERS],
    discard: Vec<Card>,
    record: bool,
    events: Vec<Event>,

    phase: Phase,
    attacker: u8,
    defender: u8,
    actor: Option<u8>,
    table: Vec<Pair>,
    taking: bool,
    bout_no: u32,
    /// Seats allowed to throw in this bout, lead attacker first.
    throwers: [u8; MAX_PLAYERS],
    n_throwers: usize,
    /// Bit s: seat s has passed.
    passed: u8,
    places_taken: u8,
    durak: Option<u8>,
}

impl Game {
    /// A new game. `deck`: index 0 is the face-up trump, cards are drawn from the end.
    /// With `record`, events are kept (see `events`); turn it off for speed.
    pub fn new(players: usize, rules: Rules, deck: Vec<Card>, record: bool) -> Result<Game, SetupError> {
        if !(2..=MAX_PLAYERS).contains(&players) {
            return Err(SetupError::Players);
        }
        if deck.is_empty() {
            return Err(SetupError::EmptyDeck);
        }
        let mut seen: CardSet = 0;
        for &c in &deck {
            if c >= 36 {
                return Err(SetupError::NotACard(c));
            }
            if seen & bit(c) != 0 {
                return Err(SetupError::Duplicate(c));
            }
            seen |= bit(c);
        }
        let trump = deck[0];
        let mut g = Game {
            rules,
            players,
            trump,
            trump_suit: suit(trump),
            initial_deck: deck.clone(),
            deck,
            hands: [0; MAX_PLAYERS],
            known: [0; MAX_PLAYERS],
            out: [false; MAX_PLAYERS],
            place: [0; MAX_PLAYERS],
            discard: Vec::with_capacity(36),
            record,
            events: Vec::new(),
            phase: Phase::Attack,
            attacker: 0,
            defender: 1,
            actor: Some(0),
            table: Vec::with_capacity(12),
            taking: false,
            bout_no: 1,
            throwers: [0; MAX_PLAYERS],
            n_throwers: 0,
            passed: 0,
            places_taken: 0,
            durak: None,
        };

        for _ in 0..rules.hand_size {
            for s in 0..players {
                let Some(c) = g.deck.pop() else { break };
                g.hands[s] |= bit(c);
                if c == trump {
                    g.known[s] |= bit(c);
                }
            }
        }

        let trumps = crate::cards::suit_mask(g.trump_suit);
        let mut lowest: Option<Card> = None;
        let mut first = 0u8;
        for (s, hand) in g.hands[..players].iter().enumerate() {
            let t = hand & trumps;
            if t != 0 {
                let c = t.trailing_zeros() as Card;
                if lowest.is_none_or(|l| rank(c) < rank(l)) {
                    lowest = Some(c);
                    first = s as u8;
                }
            }
        }
        if let Some(l) = lowest {
            g.known[first as usize] |= bit(l);
        }
        g.emit(Event::Start { trump, attacker: first, lowest_trump: lowest });
        g.start_bout(first);
        Ok(g)
    }

    // ------------------------------------------------------------ reading

    pub fn is_over(&self) -> bool {
        self.phase == Phase::Over
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    /// Who must act now; None when the game is over.
    pub fn actor(&self) -> Option<u8> {
        self.actor
    }
    pub fn attacker(&self) -> u8 {
        self.attacker
    }
    pub fn defender(&self) -> u8 {
        self.defender
    }
    pub fn deck_count(&self) -> usize {
        self.deck.len()
    }
    /// The deck as it is now: index 0 is the face-up trump, cards are drawn from the end.
    pub fn deck(&self) -> &[Card] {
        &self.deck
    }
    pub fn initial_deck(&self) -> &[Card] {
        &self.initial_deck
    }
    /// The same position with the hidden cards dealt anew: `hand` is the hand of `seat` and
    /// `deck` the deck (as many cards as now, index 0 the face-up trump). For playing out
    /// what the other seat cannot see; what is publicly known stays as it is.
    pub fn with_hidden(&self, seat: usize, hand: CardSet, deck: Vec<Card>) -> Game {
        assert_eq!(hand.count_ones(), self.hands[seat].count_ones(), "another number of cards in hand");
        assert_eq!(hand & self.known[seat], self.known[seat], "a known card is missing from the hand");
        assert_eq!(deck.len(), self.deck.len(), "another number of cards in the deck");
        assert_eq!(deck.first(), self.deck.first(), "another card under the deck");
        let mut g = self.clone();
        g.hands[seat] = hand;
        g.deck = deck;
        g
    }
    pub fn hand(&self, seat: usize) -> CardSet {
        self.hands[seat]
    }
    pub fn known(&self, seat: usize) -> CardSet {
        self.known[seat]
    }
    pub fn is_out(&self, seat: usize) -> bool {
        self.out[seat]
    }
    /// 1 = first to go out; players who go out in the same bout share a place.
    pub fn place(&self, seat: usize) -> Option<u8> {
        (self.place[seat] != 0).then_some(self.place[seat])
    }
    pub fn table(&self) -> &[Pair] {
        &self.table
    }
    /// The defender has declared "take"; attackers may still throw in.
    pub fn taking(&self) -> bool {
        self.taking
    }
    pub fn bout_no(&self) -> u32 {
        self.bout_no
    }
    /// Attack cards allowed in this bout.
    pub fn bout_limit(&self) -> usize {
        if self.bout_no == 1 { self.rules.first_bout_max } else { self.rules.bout_max }
    }
    /// Discarded cards in the order they went.
    pub fn discard(&self) -> &[Card] {
        &self.discard
    }
    pub fn durak(&self) -> Option<u8> {
        self.durak
    }
    /// Events so far, when the game records them.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Legal moves of the actor; empty when the game is over.
    pub fn legal(&self) -> Legal {
        let Some(seat) = self.actor else { return Legal::default() };
        match self.phase {
            Phase::Attack => Legal { attack: self.attack_candidates(seat), ..Legal::default() },
            Phase::Throw => Legal { attack: self.attack_candidates(seat), pass: true, ..Legal::default() },
            Phase::Defend => {
                let beat = cards_of(self.hands[seat as usize])
                    .map(|c| (c, self.beat_targets(c)))
                    .filter(|&(_, t)| t != 0)
                    .collect();
                Legal { beat, take: true, ..Legal::default() }
            }
            Phase::Over => Legal::default(),
        }
    }

    /// Legal moves of the actor as a list, every beat with its target.
    pub fn legal_actions(&self, out: &mut Vec<Action>) {
        out.clear();
        let Some(seat) = self.actor else { return };
        match self.phase {
            Phase::Attack | Phase::Throw => {
                out.extend(cards_of(self.attack_candidates(seat)).map(Action::Attack));
                if self.phase == Phase::Throw {
                    out.push(Action::Pass);
                }
            }
            Phase::Defend => {
                for c in cards_of(self.hands[seat as usize]) {
                    for t in cards_of(self.beat_targets(c)) {
                        out.push(Action::Beat { card: c, target: Some(t) });
                    }
                }
                out.push(Action::Take);
            }
            Phase::Over => {}
        }
    }

    // ------------------------------------------------------------ moves

    /// Apply a move. On error the state is unchanged.
    pub fn act(&mut self, seat: u8, action: Action) -> Result<(), RuleError> {
        if seat as usize >= self.players {
            return Err(RuleError::BadSeat);
        }
        if self.phase == Phase::Over {
            return Err(RuleError::GameOver);
        }
        if Some(seat) != self.actor {
            return Err(RuleError::NotYourTurn);
        }
        match action {
            Action::Attack(c) => self.do_attack(seat, c)?,
            Action::Beat { card, target } => self.do_beat(seat, card, target)?,
            Action::Take => self.do_take(seat)?,
            Action::Pass => self.do_pass(seat)?,
        }
        self.advance();
        Ok(())
    }

    fn do_attack(&mut self, seat: u8, card: Card) -> Result<(), RuleError> {
        if self.phase != Phase::Attack && self.phase != Phase::Throw {
            return Err(RuleError::WrongPhase);
        }
        self.require_in_hand(seat, card)?;
        if self.attack_allowed() & bit(card) == 0 {
            return Err(RuleError::IllegalAttack);
        }
        self.remove_from_hand(seat, card);
        self.table.push(Pair { attack: card, defense: None, by: seat });
        self.emit(Event::Attack { seat, card });
        if self.taking {
            // The same thrower keeps priority until they pass.
            self.phase = Phase::Throw;
        } else {
            self.phase = Phase::Defend;
            self.actor = Some(self.defender);
        }
        Ok(())
    }

    fn do_beat(&mut self, seat: u8, card: Card, target: Option<Card>) -> Result<(), RuleError> {
        if self.phase != Phase::Defend {
            return Err(RuleError::WrongPhase);
        }
        self.require_in_hand(seat, card)?;
        let i = match target {
            None => {
                let mut open = self.table.iter().enumerate().filter(|(_, p)| p.defense.is_none());
                match (open.next(), open.next()) {
                    (Some((i, _)), None) => i,
                    _ => return Err(RuleError::TargetRequired),
                }
            }
            Some(t) => {
                self.table.iter().position(|p| p.defense.is_none() && p.attack == t).ok_or(RuleError::BadTarget)?
            }
        };
        let attack = self.table[i].attack;
        if !beats(card, attack, self.trump_suit) {
            return Err(RuleError::CannotBeat);
        }
        self.remove_from_hand(seat, card);
        self.table[i].defense = Some(card);
        self.emit(Event::Beat { seat, card, target: attack });
        if self.table.iter().all(|p| p.defense.is_some()) {
            self.open_throw_in();
        }
        Ok(())
    }

    fn do_take(&mut self, seat: u8) -> Result<(), RuleError> {
        if self.phase != Phase::Defend {
            return Err(RuleError::WrongPhase);
        }
        self.taking = true;
        self.emit(Event::Take { seat });
        self.open_throw_in();
        Ok(())
    }

    fn do_pass(&mut self, seat: u8) -> Result<(), RuleError> {
        if self.phase != Phase::Throw {
            return Err(RuleError::WrongPhase);
        }
        self.passed |= 1 << seat;
        self.emit(Event::Pass { seat });
        self.actor = self.next_thrower();
        Ok(())
    }

    // ------------------------------------------------------------ flow

    fn open_throw_in(&mut self) {
        self.phase = Phase::Throw;
        self.passed = 0;
        self.actor = self.next_thrower();
    }

    /// First thrower in order who has not passed, or None when everyone has.
    fn next_thrower(&self) -> Option<u8> {
        self.throwers[..self.n_throwers].iter().copied().find(|&s| self.passed & (1 << s) == 0)
    }

    /// Skip throwers who cannot throw anything, and end the bout when nobody is left.
    fn advance(&mut self) {
        while self.phase == Phase::Throw {
            let Some(s) = self.actor else {
                self.end_bout();
                return;
            };
            if self.attack_candidates(s) != 0 {
                return;
            }
            self.passed |= 1 << s;
            self.actor = self.next_thrower();
        }
    }

    fn end_bout(&mut self) {
        let defender = self.defender;
        let taken = self.taking;
        let mut cards: CardSet = 0;
        for p in &self.table {
            cards |= bit(p.attack);
            if let Some(d) = p.defense {
                cards |= bit(d);
            }
        }
        if taken {
            self.hands[defender as usize] |= cards;
            self.known[defender as usize] |= cards;
        } else {
            for p in &self.table {
                self.discard.push(p.attack);
                if let Some(d) = p.defense {
                    self.discard.push(d);
                }
            }
        }
        if self.record {
            let list = self.table.iter().flat_map(|p| std::iter::once(p.attack).chain(p.defense)).collect();
            self.events.push(Event::BoutEnd { taken, defender, cards: list });
        }
        self.table.clear();
        self.taking = false;

        // Draw: lead attacker, the other throwers in order, defender last.
        for i in 0..self.n_throwers {
            self.draw_up_to(self.throwers[i]);
        }
        self.draw_up_to(defender);

        // Players without cards once the deck is empty are out.
        if self.deck.is_empty() {
            let place = self.places_taken + 1;
            let mut leaving = 0;
            for s in 0..self.players {
                if !self.out[s] && self.hands[s] == 0 {
                    self.out[s] = true;
                    self.place[s] = place;
                    leaving += 1;
                    self.emit(Event::Out { seat: s as u8, place });
                }
            }
            self.places_taken += leaving;
        }

        let mut active = (0..self.players).filter(|&s| !self.out[s]);
        let first = active.next();
        if active.next().is_none() {
            self.phase = Phase::Over;
            self.actor = None;
            self.durak = first.map(|s| s as u8);
            self.emit(Event::Over { durak: self.durak });
            return;
        }

        let next = if taken || self.out[defender as usize] { self.next_active(defender) } else { defender };
        self.bout_no += 1;
        self.start_bout(next);
    }

    fn start_bout(&mut self, attacker: u8) {
        self.attacker = attacker;
        self.defender = self.next_active(attacker);
        self.phase = Phase::Attack;
        self.actor = Some(attacker);
        self.table.clear();
        self.taking = false;
        self.passed = 0;
        self.compute_throwers();
        self.emit(Event::Bout { attacker, defender: self.defender, bout_no: self.bout_no });
    }

    fn compute_throwers(&mut self) {
        self.throwers[0] = self.attacker;
        self.n_throwers = 1;
        match self.rules.throw_in {
            ThrowIn::Neighbors => {
                let other = self.next_active(self.defender);
                if other != self.attacker {
                    self.throwers[1] = other;
                    self.n_throwers = 2;
                }
            }
            ThrowIn::All => {
                let mut s = self.next_active(self.defender);
                while s != self.attacker {
                    self.throwers[self.n_throwers] = s;
                    self.n_throwers += 1;
                    s = self.next_active(s);
                }
            }
        }
    }

    fn draw_up_to(&mut self, seat: u8) {
        let s = seat as usize;
        let mut count = 0u8;
        let mut got_trump = false;
        while (self.hands[s].count_ones() as usize) < self.rules.hand_size {
            let Some(c) = self.deck.pop() else { break };
            self.hands[s] |= bit(c);
            count += 1;
            if c == self.trump {
                got_trump = true;
                self.known[s] |= bit(c);
            }
        }
        if count > 0 {
            self.emit(Event::Draw { seat, count, trump: got_trump });
        }
    }

    // ------------------------------------------------------------ rules

    /// Cards that may go on the table as an attack now, whoever holds them.
    fn attack_allowed(&self) -> CardSet {
        if self.table.len() >= self.bout_limit() {
            return 0;
        }
        let unbeaten = self.table.iter().filter(|p| p.defense.is_none()).count();
        if unbeaten >= self.hands[self.defender as usize].count_ones() as usize {
            return 0;
        }
        if self.table.is_empty() {
            return !0;
        }
        let mut ranks: CardSet = 0;
        for p in &self.table {
            ranks |= rank_mask(rank(p.attack));
            if let Some(d) = p.defense {
                ranks |= rank_mask(rank(d));
            }
        }
        ranks
    }

    fn attack_candidates(&self, seat: u8) -> CardSet {
        self.hands[seat as usize] & self.attack_allowed()
    }

    /// Unbeaten attack cards that `card` covers.
    fn beat_targets(&self, card: Card) -> CardSet {
        let mut t = 0;
        for p in &self.table {
            if p.defense.is_none() && beats(card, p.attack, self.trump_suit) {
                t |= bit(p.attack);
            }
        }
        t
    }

    // ------------------------------------------------------------ helpers

    fn next_active(&self, seat: u8) -> u8 {
        for i in 1..=self.players {
            let s = (seat as usize + i) % self.players;
            if !self.out[s] {
                return s as u8;
            }
        }
        seat
    }

    fn require_in_hand(&self, seat: u8, card: Card) -> Result<(), RuleError> {
        if card >= 36 || self.hands[seat as usize] & bit(card) == 0 {
            return Err(RuleError::NotInHand);
        }
        Ok(())
    }

    fn remove_from_hand(&mut self, seat: u8, card: Card) {
        self.hands[seat as usize] &= !bit(card);
        self.known[seat as usize] &= !bit(card);
    }

    #[inline]
    fn emit(&mut self, e: Event) {
        if self.record {
            self.events.push(e);
        }
    }
}
