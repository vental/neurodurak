//! Python bindings: the batched self-play environment of `durak-core` with NumPy arrays.
//!
//! ```python
//! import durak_rs
//! env = durak_rs.VecEnv(games=1024, seed=1, opponents=["net", "bot1", "bot4"])
//! obs = env.observe(min=512)          # ids, state, hist, actions, offsets
//! env.step(obs["ids"], choices)       # one index into each game's legal moves
//! samples = env.take_samples()        # state, hist, action, reward of finished games
//! ```
//!
//! `env.rollouts(...)` tries moves of pending decisions in random deals of the hidden
//! cards, see `Rollouts`. `Net` is the network's forward pass in Rust, here to be checked
//! against PyTorch.

use durak_core::encode::{ACTION_DIM, HIST_LEN, STATE_DIM, TOKEN_DIM};
use durak_core::env::{LATE_SEARCH_BUDGET, Options, Outcome, Player, VecEnv as Env};
use durak_core::net::{Cases, Net as Forward, check};
use durak_core::search::Rollouts as Search;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn parse_player(name: &str) -> PyResult<Player> {
    match name {
        "net" => Ok(Player::Net),
        "bot1" => Ok(Player::Bot(1)),
        "bot3" => Ok(Player::Bot(3)),
        "bot4" => Ok(Player::Bot(4)),
        "bot5" => Ok(Player::Bot(5)),
        _ => Err(PyValueError::new_err(format!("unknown opponent {name:?}: net, bot1, bot3, bot4 or bot5"))),
    }
}

/// Many two-player games at once. Each game waits for one network decision at a time;
/// between decisions it plays on in a Rust thread pool (bot opponents, moves without a
/// choice, the exact endgame once the deck is empty).
#[pyclass(module = "durak_rs", frozen)]
struct VecEnv {
    env: Env,
    names: Vec<String>,
}

#[pymethods]
impl VecEnv {
    /// `opponents`: a new game picks one at random: "net" (self-play: both seats are the
    /// network), "bot1", "bot3", "bot4" or "bot5". Repeat a name to make it more likely.
    /// `solve_at_empty`: once the deck is empty, solve the position once and end the game
    /// with its exact result (the same result as playing it out, faster); bot1 games are
    /// still played out unless `solve_vs_bot1`.
    #[new]
    /// `solve_budget`: most positions that one solve may visit.
    /// `net_endgame`: the network plays the endgame too (no exact endgame for its seat,
    /// nothing solved); by default its seat plays bot4's exact endgame.
    /// `solve_vs_bot1`: with `solve_at_empty`, end bot1 games at the empty deck too, with
    /// the exact result against best play.
    /// `retry_solve`: when the one-off solve runs out of budget, the network's seat plays
    /// bot4's moves without search to the end of the bout and the solve is tried again.
    /// `mirror`: every deal is played twice, the second time with the seats swapped
    /// (rounds 2k and 2k + 1 of a slot), for measuring against bots.
    /// `late_search`: with one or two cards in the deck the network's seat plays bot5's
    /// move (every possible deal solved); the network is asked only where that gives nothing.
    /// `late_budget`: most positions that search may visit in one deal.
    #[pyo3(signature = (games, seed, opponents, solve_at_empty = false, solve_budget = 300_000, net_endgame = false, solve_vs_bot1 = false, retry_solve = false, mirror = false, late_search = false, late_budget = LATE_SEARCH_BUDGET))]
    fn new(
        games: usize,
        seed: u64,
        opponents: Vec<String>,
        solve_at_empty: bool,
        solve_budget: u32,
        net_endgame: bool,
        solve_vs_bot1: bool,
        retry_solve: bool,
        mirror: bool,
        late_search: bool,
        late_budget: u32,
    ) -> PyResult<Self> {
        if games == 0 || opponents.is_empty() {
            return Err(PyValueError::new_err("need at least one game and one opponent"));
        }
        let players = opponents.iter().map(|o| parse_player(o)).collect::<PyResult<Vec<_>>>()?;
        let options = Options {
            solve_at_empty,
            solve_budget,
            net_endgame,
            solve_vs_bot1,
            retry_solve,
            mirror,
            late_search,
            late_budget,
        };
        let env = Env::with_options(games, seed, players, options);
        Ok(VecEnv { env, names: opponents })
    }

    /// For pending decisions (ids from `observe`): with one or two cards in the deck, the
    /// value of each legal move averaged over every deal the network's seat cannot rule
    /// out, in the observation's order; None elsewhere. Slow: for diagnostics.
    fn late_values(&self, py: Python<'_>, ids: PyReadonlyArray1<'_, i64>) -> Vec<Option<Vec<f32>>> {
        let ids = ids.as_slice().expect("contiguous ids").to_vec();
        py.detach(|| self.env.late_values(&ids))
    }

    /// Rollouts from pending decisions (ids from `observe`): the moves `tries` of every
    /// decision (indices into its legal moves; the moves of decision k are
    /// tries[offsets[k]:offsets[k + 1]]) are each played in `deals` random deals of the
    /// cards its seat cannot see, and on to the end of `bouts` bouts with the moves given
    /// to `Rollouts.step`. The games themselves are not touched. The deals of a decision
    /// depend on `seed` and its place in its game only. `deals=0` is for diagnostics: one
    /// deal, the cards as they really lie. `guess` [B, 36] f32: for every decision, logits
    /// of the chance that the opponent holds each card; the hidden cards are then dealt
    /// by them and not evenly.
    #[pyo3(signature = (ids, tries, offsets, deals, bouts = 1, seed = 0, guess = None))]
    fn rollouts(
        &self,
        py: Python<'_>,
        ids: PyReadonlyArray1<'_, i64>,
        tries: PyReadonlyArray1<'_, i64>,
        offsets: PyReadonlyArray1<'_, i64>,
        deals: usize,
        bouts: u32,
        seed: u64,
        guess: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<Rollouts> {
        let ids = ids.as_slice()?.to_vec();
        let guess = match &guess {
            Some(g) if g.shape() != [ids.len(), 36] => {
                return Err(PyValueError::new_err("guess: 36 logits for every game"));
            }
            Some(g) => Some(g.as_slice()?.to_vec()),
            None => None,
        };
        let (tries, offsets) = (tries.as_slice()?, offsets.as_slice()?);
        let bad = || PyValueError::new_err("offsets do not cut the moves to try into one part for every game");
        if offsets.len() != ids.len() + 1
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&(tries.len() as i64))
        {
            return Err(bad());
        }
        let mut parts = Vec::with_capacity(ids.len());
        for w in offsets.windows(2) {
            let part = tries.get(w[0] as usize..w[1] as usize).ok_or_else(bad)?;
            let part = part
                .iter()
                .map(|&t| usize::try_from(t).map_err(|_| PyValueError::new_err(format!("bad move index {t}"))))
                .collect::<PyResult<Vec<_>>>()?;
            parts.push(part);
        }
        let search = py
            .detach(|| match deals {
                0 => self.env.rollouts_peeking(&ids, &parts, bouts),
                _ => self.env.rollouts(&ids, &parts, deals, bouts, seed, guess.as_deref()),
            })
            .map_err(PyValueError::new_err)?;
        Ok(Rollouts { search })
    }

    #[getter]
    fn games(&self) -> usize {
        self.env.games()
    }

    #[getter]
    fn opponents(&self) -> Vec<String> {
        self.names.clone()
    }

    /// Decisions of at least `min` games (waits for them; fewer only when fewer games are
    /// not handed out already). A dict of arrays:
    /// ids [B], state [B, STATE_DIM] f32, hist [B, HIST_LEN, TOKEN_DIM] i64,
    /// actions [A, ACTION_DIM] i64 (legal moves of all games, game after game),
    /// offsets [B + 1]: the moves of row i are actions[offsets[i]:offsets[i + 1]].
    #[pyo3(signature = (min = 1))]
    fn observe<'py>(&self, py: Python<'py>, min: usize) -> PyResult<Bound<'py, PyDict>> {
        let obs = py.detach(|| self.env.observe(min));
        let b = obs.ids.len();
        let a = obs.actions.len() / ACTION_DIM;
        let d = PyDict::new(py);
        d.set_item("ids", obs.ids.into_pyarray(py))?;
        d.set_item("state", obs.state.into_pyarray(py).reshape([b, STATE_DIM])?)?;
        d.set_item("hist", obs.hist.into_pyarray(py).reshape([b, HIST_LEN, TOKEN_DIM])?)?;
        d.set_item("actions", obs.actions.into_pyarray(py).reshape([a, ACTION_DIM])?)?;
        d.set_item("offsets", obs.offsets.into_pyarray(py))?;
        Ok(d)
    }

    /// Play move `choices[i]` (an index into that game's legal moves) in game `ids[i]`.
    fn step(&self, py: Python<'_>, ids: PyReadonlyArray1<'_, i64>, choices: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let ids = ids.as_slice()?.to_vec();
        let choices = choices
            .as_slice()?
            .iter()
            .map(|&c| usize::try_from(c).map_err(|_| PyValueError::new_err(format!("bad move index {c}"))))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| self.env.step(&ids, &choices)).map_err(PyValueError::new_err)
    }

    /// Network decisions of the games finished since the last call, labelled with the final
    /// result for that player (+1 win, 0 draw, -1 durak): state [N, STATE_DIM],
    /// hist [N, HIST_LEN, TOKEN_DIM], action [N, ACTION_DIM] (the move played), reward [N],
    /// opp_hand [N] (the opponent's hidden hand then, bit c = card c).
    fn take_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.env.take_samples();
        let n = s.len();
        let d = PyDict::new(py);
        d.set_item("state", s.state.into_pyarray(py).reshape([n, STATE_DIM])?)?;
        d.set_item("hist", s.hist.into_pyarray(py).reshape([n, HIST_LEN, TOKEN_DIM])?)?;
        d.set_item("action", s.action.into_pyarray(py).reshape([n, ACTION_DIM])?)?;
        d.set_item("reward", s.reward.into_pyarray(py))?;
        d.set_item("opp_hand", s.opp_hand.into_pyarray(py))?;
        Ok(d)
    }

    /// Where the pool's time went since the last call (nanoseconds summed over threads)
    /// and how often: busy_ns, endgame_ns/endgame_moves (exact endgame moves for the
    /// network's seat), bot_ns/bot_moves, solve_ns/solves/solves_failed, observe_ns, decisions.
    fn take_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.env.take_stats();
        let d = PyDict::new(py);
        for (k, v) in [
            ("busy_ns", s.busy_ns),
            ("endgame_ns", s.endgame_ns),
            ("endgame_moves", s.endgame_moves),
            ("late_ns", s.late_ns),
            ("late_searches", s.late_searches),
            ("late_moves", s.late_moves),
            ("bot_ns", s.bot_ns),
            ("bot_moves", s.bot_moves),
            ("solve_ns", s.solve_ns),
            ("solves", s.solves),
            ("solves_failed", s.solves_failed),
            ("observe_ns", s.observe_ns),
            ("decisions", s.decisions),
        ] {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// Games finished since the last call, arrays of length N: opponent (index into
    /// `opponents`), result for the network's seat (seat 0 in self-play; +1, 0, -1),
    /// game (the slot) and round (the how-manyth game of that slot, from 0), seat (the
    /// network's), deal (a fingerprint of the deck order: equal numbers, the same deal),
    /// abandoned (bool: the game cycled and was dropped, result 0). To measure without
    /// favouring short games, count the first k rounds of every slot.
    fn take_outcomes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let outcomes = self.env.take_outcomes();
        let d = PyDict::new(py);
        let col = |f: fn(&Outcome) -> i64| outcomes.iter().map(f).collect::<Vec<i64>>();
        d.set_item("opponent", col(|o| o.opponent as i64).into_pyarray(py))?;
        d.set_item("result", col(|o| o.result as i64).into_pyarray(py))?;
        d.set_item("game", col(|o| o.game as i64).into_pyarray(py))?;
        d.set_item("round", col(|o| o.round as i64).into_pyarray(py))?;
        d.set_item("seat", col(|o| o.seat as i64).into_pyarray(py))?;
        d.set_item("deal", col(|o| o.deal as i64).into_pyarray(py))?;
        d.set_item("abandoned", outcomes.iter().map(|o| o.abandoned).collect::<Vec<bool>>().into_pyarray(py))?;
        Ok(d)
    }
}

/// Moves of pending decisions tried in random deals of the hidden cards, played on by the
/// caller's network for both seats (`VecEnv.rollouts`):
///
/// ```python
/// r = env.rollouts(obs["ids"], tries, offsets, deals=16)
/// while len(b := r.observe())["leaf"]:
///     ...                               # the best move of every row and its value
///     r.step(choices, values)
/// v = r.values()                        # root, action, deal, value
/// ```
#[pyclass(module = "durak_rs")]
struct Rollouts {
    search: Search,
}

#[pymethods]
impl Rollouts {
    /// Positions set up: decisions x moves tried x deals.
    fn __len__(&self) -> usize {
        self.search.len()
    }

    /// The positions waiting for the network, in the layout of `VecEnv.observe` (state,
    /// hist, actions, offsets) with leaf [B] (bool): true where only the value of the
    /// position is wanted and the rollout ends. No rows once every rollout is over.
    fn observe<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let search = &mut self.search;
        let batch = py.detach(|| search.observe());
        let b = batch.leaf.len();
        let a = batch.actions.len() / ACTION_DIM;
        let d = PyDict::new(py);
        d.set_item("state", batch.state.into_pyarray(py).reshape([b, STATE_DIM])?)?;
        d.set_item("hist", batch.hist.into_pyarray(py).reshape([b, HIST_LEN, TOKEN_DIM])?)?;
        d.set_item("actions", batch.actions.into_pyarray(py).reshape([a, ACTION_DIM])?)?;
        d.set_item("offsets", batch.offsets.into_pyarray(py))?;
        d.set_item("leaf", batch.leaf.into_pyarray(py))?;
        Ok(d)
    }

    /// For every row of the last `observe`: the best move (an index into the row's moves)
    /// and its value for the seat to move. A leaf takes the value; elsewhere the move is played.
    fn step(
        &mut self,
        py: Python<'_>,
        choices: PyReadonlyArray1<'_, i64>,
        values: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let choices = choices
            .as_slice()?
            .iter()
            .map(|&c| usize::try_from(c).map_err(|_| PyValueError::new_err(format!("bad move index {c}"))))
            .collect::<PyResult<Vec<_>>>()?;
        let values = values.as_slice()?.to_vec();
        let search = &mut self.search;
        py.detach(|| search.step(&choices, &values)).map_err(PyValueError::new_err)
    }

    /// The rollouts that are over, arrays of length N: root (index of the decision in the
    /// call of `VecEnv.rollouts`), action (the move tried, an index into its legal moves),
    /// deal (the same deals for every move of a decision) and value for the deciding seat
    /// (-1 durak ... +1 win).
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let v = self.search.values();
        let d = PyDict::new(py);
        let wide = |x: Vec<u32>| x.into_iter().map(i64::from).collect::<Vec<i64>>();
        d.set_item("root", wide(v.root).into_pyarray(py))?;
        d.set_item("action", wide(v.action).into_pyarray(py))?;
        d.set_item("deal", wide(v.deal).into_pyarray(py))?;
        d.set_item("value", v.value.into_pyarray(py))?;
        Ok(d)
    }
}

/// A saved network run without PyTorch, by the forward pass the browser will use
/// (`nn/core/src/net.rs`): `Net(weights)` with the bytes of a file that
/// `python -m durak_train.export` writes.
#[pyclass(module = "durak_rs", frozen)]
struct Net {
    net: Forward,
}

#[pymethods]
impl Net {
    #[new]
    fn new(weights: &[u8]) -> PyResult<Net> {
        Ok(Net { net: Forward::from_bytes(weights).map_err(PyValueError::new_err)? })
    }

    /// Where the weights come from, as the file says.
    #[getter]
    fn note(&self) -> String {
        self.net.note.clone()
    }

    /// The values [A] of all moves of an observation (state, hist, actions, offsets): what
    /// `QNet.moves` gives.
    fn values<'py>(
        &self,
        py: Python<'py>,
        state: PyReadonlyArray2<'_, f32>,
        hist: PyReadonlyArray3<'_, i64>,
        actions: PyReadonlyArray2<'_, i64>,
        offsets: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (state, hist, actions, offsets) =
            (state.as_slice()?, hist.as_slice()?, actions.as_slice()?, offsets.as_slice()?);
        check(state, hist, actions, offsets).map_err(PyValueError::new_err)?;
        let net = &self.net;
        Ok(py.detach(|| net.values(state, hist, actions, offsets)).into_pyarray(py))
    }

    /// The guess logits [B, 36] of the opponent's hand for positions (state, hist): what
    /// `QNet.guess` gives. An error without a guess head.
    fn guess<'py>(
        &self,
        py: Python<'py>,
        state: PyReadonlyArray2<'_, f32>,
        hist: PyReadonlyArray3<'_, i64>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (state, hist) = (state.as_slice()?, hist.as_slice()?);
        check(state, hist, &[], &vec![0; state.len() / STATE_DIM + 1]).map_err(PyValueError::new_err)?;
        let net = &self.net;
        let guess = py
            .detach(|| net.guess(state, hist))
            .ok_or_else(|| PyValueError::new_err("this network has no guess head"))?;
        let rows = guess.len() / 36;
        guess.into_pyarray(py).reshape([rows, 36])
    }

    /// How close this forward pass is to PyTorch's answers in a cases file
    /// (`python -m durak_train.export --cases`): decisions, moves, value_gap (the largest
    /// difference of a move's value), same_best (decisions with the same best move) and,
    /// with guesses in the file, guess_gap.
    fn agreement<'py>(&self, py: Python<'py>, cases: &[u8]) -> PyResult<Bound<'py, PyDict>> {
        let cases = Cases::from_bytes(cases).map_err(PyValueError::new_err)?;
        check(&cases.state, &cases.hist, &cases.actions, &cases.offsets).map_err(PyValueError::new_err)?;
        let net = &self.net;
        let a = py.detach(|| net.agreement(&cases));
        let d = PyDict::new(py);
        d.set_item("decisions", a.decisions)?;
        d.set_item("moves", a.moves)?;
        d.set_item("value_gap", a.value_gap)?;
        d.set_item("same_best", a.same_best)?;
        d.set_item("guess_gap", a.guess_gap)?;
        Ok(d)
    }
}

#[pymodule]
fn durak_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    m.add_class::<Rollouts>()?;
    m.add_class::<Net>()?;
    m.add("STATE_DIM", STATE_DIM)?;
    m.add("HIST_LEN", HIST_LEN)?;
    m.add("TOKEN_DIM", TOKEN_DIM)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    m.add("LATE_SEARCH_BUDGET", LATE_SEARCH_BUDGET)?;
    Ok(())
}
