//! The network without PyTorch: reads the weights that `durak_train.export` writes and
//! values moves as `QNet` in `nn/train/durak_train/model.py` does, within rounding.
//! Plain loops over f32 and no dependencies, so the same code runs natively and in
//! WebAssembly.
//!
//! Where the time would go, and what is done about it:
//! - the history goes through an LSTM, `HIST_LEN` steps for a position. Positions with
//!   the same moves seen from the same seat share it (in rollouts many do), and the
//!   padding before a short history is the same for every position: its steps are done
//!   once, when the weights are read;
//! - a token of the history and a move are sums of a few embeddings, so their products
//!   with the first weights they meet are tables, also made when the weights are read;
//! - the layers after a ReLU skip the zeros.
//!
//! Every sum runs in a fixed order, element by element: SIMD may speed it up but cannot
//! change the result.

use crate::encode::{ACTION_DIM, HIST_LEN, STATE_DIM, TOKEN_DIM};
use rustc_hash::FxHashMap;

/// Card sets at the start of a state, then the 4 values of the trump suit.
const SETS: usize = 8;
const TRUMP: usize = SETS * 36;
const WHO: usize = 3;
const KINDS: usize = 5;
const CARDS: usize = 37;
const BOUTS: usize = 2;
const TOKENS: usize = HIST_LEN * TOKEN_DIM;
/// Moves that go through the layers together: their activations stay in the cache.
const CHUNK: usize = 32;

/// The settings of `QNet`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub lstm: usize,
    pub card_dim: usize,
    pub kind_dim: usize,
    /// Suits are renamed so that trumps are suit 0 and the others keep their order.
    pub canonical: bool,
    /// 1: the output is the value. 3: durak, draw, win; the value is P(win) - P(durak).
    pub outcomes: usize,
    pub guess: bool,
}

/// A weights file as it is read: shapes and values by the tensors' names.
pub type Tensors = FxHashMap<String, (Vec<usize>, Vec<f32>)>;

struct Guesser {
    /// `[hidden, width]` and `[width, 36]`, transposed like the layers of `Net`.
    first_t: Vec<f32>,
    first_b: Vec<f32>,
    last_t: Vec<f32>,
    last_b: Vec<f32>,
}

pub struct Net {
    pub config: Config,
    /// Where the weights come from, as the file says.
    pub note: String,
    // The LSTM's input weights times each embedding, `[entries, 4 * lstm]`; both biases
    // are in `token_who`.
    token_who: Vec<f32>,
    token_kind: Vec<f32>,
    token_card: Vec<f32>,
    token_bout: Vec<f32>,
    /// `[lstm, 4 * lstm]`: row j is what h[j] adds to the gates.
    recurrent_t: Vec<f32>,
    /// `[HIST_LEN + 1, lstm]`: the LSTM's h and c after k padding tokens.
    pad_h: Vec<f32>,
    pad_c: Vec<f32>,
    /// `[STATE_DIM, hidden]` and `[lstm, hidden]`: the context layer, transposed.
    context_state_t: Vec<f32>,
    context_hist_t: Vec<f32>,
    context_b: Vec<f32>,
    /// The move layer times each embedding, `[entries, hidden]`.
    move_kind: Vec<f32>,
    move_card: Vec<f32>,
    /// The layers between ReLUs, each `[hidden, hidden]` transposed, and their biases.
    body_t: Vec<Vec<f32>>,
    body_b: Vec<Vec<f32>>,
    /// `[outcomes, hidden]`.
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    guesser: Option<Guesser>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| format!("the file is cut short: {n} bytes wanted at {}", self.at))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }

    fn text(&mut self) -> Result<String, String> {
        let n = self.u32()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| e.to_string())
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let bytes = self.take(n.checked_mul(4).ok_or("too many values")?)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn bytes_as_i64(&mut self, n: usize) -> Result<Vec<i64>, String> {
        Ok(self.take(n)?.iter().map(|&b| b as i64).collect())
    }
}

/// `[cols, rows]` of a `[rows, cols]` matrix.
fn transposed(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = w[r * cols + c];
        }
    }
    t
}

/// For every row of the embedding `emb` (`[entries, dim]`): the matrix `w` (`[rows,
/// cols]`) times it, where the embedding takes the columns from `from` on. `[entries, rows]`.
fn products(w: &[f32], rows: usize, cols: usize, from: usize, emb: &[f32], dim: usize) -> Vec<f32> {
    let entries = emb.len() / dim;
    let mut t = vec![0.0; entries * rows];
    for e in 0..entries {
        for r in 0..rows {
            let sum: f64 = (0..dim).map(|j| w[r * cols + from + j] as f64 * emb[e * dim + j] as f64).sum();
            t[e * rows + r] = sum as f32;
        }
    }
    t
}

/// tanh within 1e-6: a ratio of two polynomials (the one Eigen and TensorFlow use for
/// f32). No branches and no calls, so a loop of it is turned into SIMD.
#[allow(clippy::excessive_precision)]
#[inline(always)]
fn tanh(x: f32) -> f32 {
    const LIMIT: f32 = 7.905_311_107_635_498;
    let x = if x > LIMIT {
        LIMIT
    } else if x < -LIMIT {
        -LIMIT
    } else {
        x
    };
    let x2 = x * x;
    let mut p = -2.760_768_477_423_55e-16_f32;
    p = p * x2 + 2.000_187_904_824_77e-13;
    p = p * x2 + -8.604_671_522_137_35e-11;
    p = p * x2 + 5.122_297_090_371_14e-8;
    p = p * x2 + 1.485_722_357_179_79e-5;
    p = p * x2 + 6.372_619_288_754_36e-4;
    p = p * x2 + 4.893_524_558_917_86e-3;
    let mut q = 1.198_258_394_667_02e-6_f32;
    q = q * x2 + 1.185_347_056_866_54e-4;
    q = q * x2 + 2.268_434_632_439_00e-3;
    q = q * x2 + 4.893_525_185_543_85e-3;
    x * p / q
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    0.5 * tanh(0.5 * x) + 0.5
}

/// y += a[0] * w[0] + … + a[3] * w[3], element by element.
#[inline(always)]
fn add_four(y: &mut [f32], a: [f32; 4], w: [&[f32]; 4]) {
    let n = y.len();
    let (w0, w1, w2, w3) = (&w[0][..n], &w[1][..n], &w[2][..n], &w[3][..n]);
    for i in 0..n {
        y[i] += a[0] * w0[i] + a[1] * w1[i] + a[2] * w2[i] + a[3] * w3[i];
    }
}

/// y += Σ value * (row `index` of `wt`) over `terms` (index, value); `wt` has rows of `y.len()`.
fn add_rows(y: &mut [f32], terms: &[(u32, f32)], wt: &[f32]) {
    let m = y.len();
    let row = |j: u32| &wt[j as usize * m..][..m];
    let mut fours = terms.chunks_exact(4);
    for t in &mut fours {
        add_four(y, [t[0].1, t[1].1, t[2].1, t[3].1], [row(t[0].0), row(t[1].0), row(t[2].0), row(t[3].0)]);
    }
    for &(j, a) in fours.remainder() {
        for (y, w) in y.iter_mut().zip(row(j)) {
            *y += a * w;
        }
    }
}

/// y[r] += x[r] · `wt` for every row r: `x` is `[n, k]`, `wt` `[k, m]` (row j is what
/// input j adds), `y` `[n, m]`. Zeros in `x` cost nothing; with `relu`, nor do negatives:
/// that is y[r] += max(x[r], 0) · `wt`.
fn add_products(x: &[f32], k: usize, wt: &[f32], m: usize, y: &mut [f32], relu: bool, terms: &mut Vec<(u32, f32)>) {
    debug_assert_eq!(wt.len(), k * m);
    for (x, y) in x.chunks_exact(k).zip(y.chunks_exact_mut(m)) {
        terms.clear();
        if relu {
            terms.extend(x.iter().enumerate().filter(|v| *v.1 > 0.0).map(|(j, &v)| (j as u32, v)));
        } else {
            terms.extend(x.iter().enumerate().filter(|v| *v.1 != 0.0).map(|(j, &v)| (j as u32, v)));
        }
        add_rows(y, terms, wt);
    }
}

/// One step of the LSTM's cell: `gates` are the 4 * lstm sums before the nonlinearities
/// (input, forget, cell, output, as PyTorch orders them); `h` and `c` are updated.
fn cell(gates: &mut [f32], h: &mut [f32], c: &mut [f32]) {
    let l = h.len();
    let (input, rest) = gates.split_at_mut(l);
    let (forget, rest) = rest.split_at_mut(l);
    let (new, output) = rest.split_at_mut(l);
    for v in input.iter_mut() {
        *v = sigmoid(*v);
    }
    for v in forget.iter_mut() {
        *v = sigmoid(*v);
    }
    for v in new.iter_mut() {
        *v = tanh(*v);
    }
    for v in output.iter_mut() {
        *v = sigmoid(*v);
    }
    for i in 0..l {
        c[i] = forget[i] * c[i] + input[i] * new[i];
    }
    for i in 0..l {
        h[i] = output[i] * tanh(c[i]);
    }
}

fn small(v: i64, what: &str) -> u8 {
    u8::try_from(v).unwrap_or_else(|_| panic!("{what} {v} in the network's input"))
}

impl Net {
    /// Read a weights file of `python -m durak_train.export`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Net, String> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != b"DURAKNN1" {
            return Err("not a weights file of durak_train.export".into());
        }
        let mut c = [0; 8];
        for v in &mut c {
            *v = r.u32()?;
        }
        let config = Config {
            hidden: c[0],
            layers: c[1],
            lstm: c[2],
            card_dim: c[3],
            kind_dim: c[4],
            canonical: c[5] != 0,
            outcomes: c[6],
            guess: c[7] != 0,
        };
        let note = r.text()?;
        let mut tensors = Tensors::default();
        for _ in 0..r.u32()? {
            let name = r.text()?;
            let dims = r.u32()?;
            if dims > 4 {
                return Err(format!("{name} has {dims} dimensions"));
            }
            let shape = (0..dims).map(|_| r.u32()).collect::<Result<Vec<usize>, String>>()?;
            let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or("too many values")?;
            tensors.insert(name, (shape, r.f32s(n)?));
        }
        Net::new(config, note, tensors)
    }

    /// The network of `config` with the weights `tensors`, named as in the PyTorch module.
    pub fn new(config: Config, note: String, mut tensors: Tensors) -> Result<Net, String> {
        let Config { hidden: h, layers, lstm: l, card_dim: cd, kind_dim: kd, outcomes, .. } = config;
        if h == 0 || l == 0 || layers == 0 || cd == 0 || kd == 0 || !(outcomes == 1 || outcomes == 3) {
            return Err(format!("a network of {config:?}"));
        }
        // The guess head's middle layer is as wide as its weights are.
        let width = tensors.get("guesser.1.bias").map_or(0, |t| t.1.len());
        let mut take = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            let (found, values) = tensors.remove(name).ok_or_else(|| format!("no weights of {name}"))?;
            if found != shape {
                return Err(format!("{name} is {found:?}, not {shape:?}"));
            }
            Ok(values)
        };
        let token = cd + 3 * kd;
        let card = take("card.weight", &[CARDS, cd])?;
        let kind = take("kind.weight", &[KINDS, kd])?;
        let who = take("who.weight", &[WHO, kd])?;
        let bout = take("bout.weight", &[BOUTS, kd])?;
        let input = take("lstm.weight_ih_l0", &[4 * l, token])?;
        let recurrent = take("lstm.weight_hh_l0", &[4 * l, l])?;
        let bias_input = take("lstm.bias_ih_l0", &[4 * l])?;
        let bias_recurrent = take("lstm.bias_hh_l0", &[4 * l])?;
        let context = take("context.weight", &[h, STATE_DIM + l])?;
        let context_b = take("context.bias", &[h])?;
        let mv = take("move.weight", &[h, kd + cd])?;
        let (mut body_t, mut body_b) = (Vec::new(), Vec::new());
        for i in 0..layers - 1 {
            body_t.push(transposed(&take(&format!("body.{}.weight", 2 * i + 1), &[h, h])?, h, h));
            body_b.push(take(&format!("body.{}.bias", 2 * i + 1), &[h])?);
        }
        let out_w = take(&format!("body.{}.weight", 2 * layers - 1), &[outcomes, h])?;
        let out_b = take(&format!("body.{}.bias", 2 * layers - 1), &[outcomes])?;
        let guesser = if config.guess {
            Some(Guesser {
                first_t: transposed(&take("guesser.1.weight", &[width, h])?, width, h),
                first_b: take("guesser.1.bias", &[width])?,
                last_t: transposed(&take("guesser.3.weight", &[36, width])?, 36, width),
                last_b: take("guesser.3.bias", &[36])?,
            })
        } else {
            None
        };

        // A token is [who, kind, card, new bout] embedded and put side by side; a move is
        // [kind, card].
        let mut token_who = products(&input, 4 * l, token, 0, &who, kd);
        for row in token_who.chunks_exact_mut(4 * l) {
            for (v, (a, b)) in row.iter_mut().zip(bias_input.iter().zip(&bias_recurrent)) {
                *v += a + b;
            }
        }
        let context_t = transposed(&context, h, STATE_DIM + l);
        let mut net = Net {
            config,
            note,
            token_who,
            token_kind: products(&input, 4 * l, token, kd, &kind, kd),
            token_card: products(&input, 4 * l, token, 2 * kd, &card, cd),
            token_bout: products(&input, 4 * l, token, 2 * kd + cd, &bout, kd),
            recurrent_t: transposed(&recurrent, 4 * l, l),
            pad_h: vec![0.0; (HIST_LEN + 1) * l],
            pad_c: vec![0.0; (HIST_LEN + 1) * l],
            context_state_t: context_t[..STATE_DIM * h].to_vec(),
            context_hist_t: context_t[STATE_DIM * h..].to_vec(),
            context_b,
            move_kind: products(&mv, h, kd + cd, 0, &kind, kd),
            move_card: products(&mv, h, kd + cd, kd, &card, cd),
            body_t,
            body_b,
            out_w,
            out_b,
            guesser,
        };
        // The LSTM after k padding tokens, k = 1…HIST_LEN, from zeros.
        let (mut hs, mut cs, mut gates, mut terms) = (vec![0.0; l], vec![0.0; l], vec![0.0; 4 * l], Vec::new());
        for k in 1..=HIST_LEN {
            net.token_gates(&[0; TOKEN_DIM], &mut gates);
            add_products(&hs, l, &net.recurrent_t, 4 * l, &mut gates, false, &mut terms);
            cell(&mut gates, &mut hs, &mut cs);
            net.pad_h[k * l..(k + 1) * l].copy_from_slice(&hs);
            net.pad_c[k * l..(k + 1) * l].copy_from_slice(&cs);
        }
        Ok(net)
    }

    /// What a token adds to the gates before the LSTM's own state does.
    fn token_gates(&self, token: &[u8], gates: &mut [f32]) {
        let n = gates.len();
        fn row(table: &[f32], i: u8, n: usize) -> &[f32] {
            &table[i as usize * n..][..n]
        }
        let (who, kind) = (row(&self.token_who, token[0], n), row(&self.token_kind, token[1], n));
        let (card, bout) = (row(&self.token_card, token[2], n), row(&self.token_bout, token[3], n));
        for i in 0..n {
            gates[i] = who[i] + kind[i] + card[i] + bout[i];
        }
    }

    /// The new name of every suit in a position with the state `state`.
    fn suits(&self, state: &[f32]) -> [u8; 4] {
        if !self.config.canonical {
            return [0, 1, 2, 3];
        }
        let marks = &state[TRUMP..TRUMP + 4];
        let trump = (0..4).fold(0, |best, s| if marks[s] > marks[best] { s } else { best });
        let mut names = [0; 4];
        let mut next = 1;
        for (s, name) in names.iter_mut().enumerate() {
            if s != trump {
                *name = next;
                next += 1;
            }
        }
        names
    }

    /// The new code of every card code (0 for none, else index + 1) under `suits`.
    fn codes(suits: [u8; 4]) -> [u8; CARDS] {
        let mut codes = [0; CARDS];
        for c in 0..36 {
            codes[c + 1] = suits[c / 9] * 9 + (c % 9) as u8 + 1;
        }
        codes
    }

    /// The LSTM's last h for every history of `tokens` (suits already renamed). `[n, lstm]`.
    fn histories(&self, tokens: &[[u8; TOKENS]]) -> Vec<f32> {
        let (n, l) = (tokens.len(), self.config.lstm);
        // A history starts where its padding ends, from the state the padding leaves.
        // Those with less padding come first, so that the ones at work are a prefix.
        let pads: Vec<usize> = tokens
            .iter()
            .map(|t| t.chunks_exact(TOKEN_DIM).take_while(|c| c.iter().all(|&v| v == 0)).count())
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| pads[i]);
        let (mut h, mut c) = (vec![0.0; CHUNK * l], vec![0.0; CHUNK * l]);
        let mut gates = vec![0.0; CHUNK * 4 * l];
        let mut terms = Vec::new();
        let mut out = vec![0.0; n * l];
        // A few histories at a time, so that their states stay in the cache from step to step.
        for order in order.chunks(CHUNK) {
            let mut active = 0;
            for t in 0..HIST_LEN {
                while active < order.len() && pads[order[active]] == t {
                    h[active * l..(active + 1) * l].copy_from_slice(&self.pad_h[t * l..(t + 1) * l]);
                    c[active * l..(active + 1) * l].copy_from_slice(&self.pad_c[t * l..(t + 1) * l]);
                    active += 1;
                }
                for (p, gates) in gates.chunks_exact_mut(4 * l).take(active).enumerate() {
                    self.token_gates(&tokens[order[p]][t * TOKEN_DIM..(t + 1) * TOKEN_DIM], gates);
                }
                add_products(
                    &h[..active * l],
                    l,
                    &self.recurrent_t,
                    4 * l,
                    &mut gates[..active * 4 * l],
                    false,
                    &mut terms,
                );
                for ((gates, h), c) in
                    gates.chunks_exact_mut(4 * l).zip(h.chunks_exact_mut(l)).zip(c.chunks_exact_mut(l)).take(active)
                {
                    cell(gates, h, c);
                }
            }
            for (p, &i) in order.iter().enumerate() {
                // Nothing but padding: the state it leaves.
                let from = if p < active { &h[p * l..(p + 1) * l] } else { &self.pad_h[HIST_LEN * l..] };
                out[i * l..(i + 1) * l].copy_from_slice(from);
            }
        }
        out
    }

    /// The position part of the first layer for a batch of positions: `state` is
    /// `[n, STATE_DIM]` and `hist` `[n, HIST_LEN, TOKEN_DIM]` as `encode` writes them.
    /// `[n, hidden]`.
    pub fn contexts(&self, state: &[f32], hist: &[i64]) -> Vec<f32> {
        let (h, l) = (self.config.hidden, self.config.lstm);
        let n = state.len() / STATE_DIM;
        assert!(state.len() == n * STATE_DIM && hist.len() == n * TOKENS, "states and histories of different counts");
        // Histories that are the same once the suits are renamed go through the LSTM once.
        let mut index: FxHashMap<[u8; TOKENS], usize> = FxHashMap::default();
        let mut tokens: Vec<[u8; TOKENS]> = Vec::new();
        let mut which = Vec::with_capacity(n);
        for (state, hist) in state.chunks_exact(STATE_DIM).zip(hist.chunks_exact(TOKENS)) {
            let codes = Net::codes(self.suits(state));
            let mut key = [0; TOKENS];
            for (key, token) in key.chunks_exact_mut(TOKEN_DIM).zip(hist.chunks_exact(TOKEN_DIM)) {
                let card = codes[small(token[2], "card") as usize];
                key.copy_from_slice(&[
                    small(token[0], "seat"),
                    small(token[1], "kind"),
                    card,
                    small(token[3], "bout mark"),
                ]);
            }
            let next = tokens.len();
            which.push(*index.entry(key).or_insert_with(|| {
                tokens.push(key);
                next
            }));
        }
        let mut terms = Vec::new();
        let last = self.histories(&tokens);
        let mut from_hist = vec![0.0; tokens.len() * h];
        add_products(&last, l, &self.context_hist_t, h, &mut from_hist, false, &mut terms);

        let mut out = vec![0.0; n * h];
        for ((state, out), &u) in state.chunks_exact(STATE_DIM).zip(out.chunks_exact_mut(h)).zip(&which) {
            let suits = self.suits(state);
            for ((o, b), f) in out.iter_mut().zip(&self.context_b).zip(&from_hist[u * h..(u + 1) * h]) {
                *o = b + f;
            }
            terms.clear();
            for (i, &v) in state[..TRUMP].iter().enumerate() {
                if v != 0.0 {
                    let (set, card) = (i / 36, i % 36);
                    terms.push(((set * 36 + suits[card / 9] as usize * 9 + card % 9) as u32, v));
                }
            }
            if self.config.canonical {
                terms.push((TRUMP as u32, 1.0));
            }
            let rest = if self.config.canonical { TRUMP + 4 } else { TRUMP };
            terms
                .extend(state[rest..].iter().enumerate().filter(|v| *v.1 != 0.0).map(|(i, &v)| ((rest + i) as u32, v)));
            add_rows(out, &terms, &self.context_state_t);
        }
        out
    }

    /// The first `n` rows of `x` (`[_, hidden]`, before the first ReLU) through the
    /// layers: a value for each in `out`. `x` and `y` are scratch.
    fn body(&self, x: &mut Vec<f32>, y: &mut Vec<f32>, n: usize, out: &mut [f32], terms: &mut Vec<(u32, f32)>) {
        let h = self.config.hidden;
        for (wt, b) in self.body_t.iter().zip(&self.body_b) {
            for row in y.chunks_exact_mut(h).take(n) {
                row.copy_from_slice(b);
            }
            add_products(&x[..n * h], h, wt, h, &mut y[..n * h], true, terms);
            std::mem::swap(x, y);
        }
        let k = self.config.outcomes;
        for (row, out) in x.chunks_exact(h).zip(out.iter_mut()) {
            let mut raw = [0.0f32; 3];
            for (o, raw) in raw.iter_mut().enumerate().take(k) {
                let w = &self.out_w[o * h..(o + 1) * h];
                *raw = self.out_b[o] + row.iter().zip(w).map(|(&x, &w)| if x > 0.0 { x * w } else { 0.0 }).sum::<f32>();
            }
            *out = if k == 1 {
                raw[0]
            } else {
                // P(win) - P(durak) of the softmax.
                let top = raw[0].max(raw[1]).max(raw[2]);
                let e = [(raw[0] - top).exp(), (raw[1] - top).exp(), (raw[2] - top).exp()];
                (e[2] - e[0]) / (e[0] + e[1] + e[2])
            };
        }
    }

    /// The values of the moves `actions` (`[a, ACTION_DIM]`) of positions with the
    /// `contexts` and `state` given; the moves of position i are rows
    /// `offsets[i]..offsets[i + 1]`.
    pub fn values_from(&self, contexts: &[f32], state: &[f32], actions: &[i64], offsets: &[i64]) -> Vec<f32> {
        let h = self.config.hidden;
        let n = offsets.len().saturating_sub(1);
        assert!(contexts.len() == n * h && state.len() == n * STATE_DIM, "moves of {n} positions, not of those given");
        let total = actions.len() / ACTION_DIM;
        assert!(n == 0 || offsets[n] as usize == total, "the offsets do not cover the moves");
        let mut out = vec![0.0; total];
        let (mut x, mut y, mut terms) = (vec![0.0; CHUNK * h], vec![0.0; CHUNK * h], Vec::new());
        let (mut filled, mut done) = (0, 0);
        for i in 0..n {
            let context = &contexts[i * h..(i + 1) * h];
            let codes = Net::codes(self.suits(&state[i * STATE_DIM..(i + 1) * STATE_DIM]));
            for a in offsets[i] as usize..offsets[i + 1] as usize {
                let kind = small(actions[a * ACTION_DIM], "kind") as usize;
                let card = codes[small(actions[a * ACTION_DIM + 1], "card") as usize] as usize;
                let (kind, card) = (&self.move_kind[kind * h..][..h], &self.move_card[card * h..][..h]);
                let row = &mut x[filled * h..(filled + 1) * h];
                for j in 0..h {
                    row[j] = context[j] + (kind[j] + card[j]);
                }
                filled += 1;
                if filled == CHUNK {
                    self.body(&mut x, &mut y, filled, &mut out[done..done + filled], &mut terms);
                    done += filled;
                    filled = 0;
                }
            }
        }
        self.body(&mut x, &mut y, filled, &mut out[done..], &mut terms);
        out
    }

    /// The values of all legal moves of a batch of decisions, laid out as an observation
    /// (`env::Observation`, `search::Batch`): what `QNet.moves` gives.
    pub fn values(&self, state: &[f32], hist: &[i64], actions: &[i64], offsets: &[i64]) -> Vec<f32> {
        self.values_from(&self.contexts(state, hist), state, actions, offsets)
    }

    /// For positions with the `contexts` and `state` given: 36 logits each, the chance that
    /// the opponent holds each card, by the cards' own names (`QNet.guess`). None without
    /// a guess head.
    pub fn guess_from(&self, contexts: &[f32], state: &[f32]) -> Option<Vec<f32>> {
        let g = self.guesser.as_ref()?;
        let h = self.config.hidden;
        let width = g.first_b.len();
        let n = contexts.len() / h;
        assert!(contexts.len() == n * h && state.len() == n * STATE_DIM, "contexts and states of different counts");
        let mut out = vec![0.0; n * 36];
        let (mut mid, mut renamed, mut terms) = (vec![0.0; width], [0.0f32; 36], Vec::new());
        for ((context, state), out) in
            contexts.chunks_exact(h).zip(state.chunks_exact(STATE_DIM)).zip(out.chunks_exact_mut(36))
        {
            mid.copy_from_slice(&g.first_b);
            add_products(context, h, &g.first_t, width, &mut mid, true, &mut terms);
            renamed.copy_from_slice(&g.last_b);
            add_products(&mid, width, &g.last_t, 36, &mut renamed, true, &mut terms);
            let suits = self.suits(state);
            for (c, out) in out.iter_mut().enumerate() {
                *out = renamed[suits[c / 9] as usize * 9 + c % 9];
            }
        }
        Some(out)
    }

    /// `guess_from` for a batch of positions.
    pub fn guess(&self, state: &[f32], hist: &[i64]) -> Option<Vec<f32>> {
        self.guess_from(&self.contexts(state, hist), state)
    }

    /// How close this network's answers to `cases` are to PyTorch's.
    pub fn agreement(&self, cases: &Cases) -> Agreement {
        let contexts = self.contexts(&cases.state, &cases.hist);
        let values = self.values_from(&contexts, &cases.state, &cases.actions, &cases.offsets);
        let gap = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let (ours, _) = best(&values, &cases.offsets);
        let (theirs, _) = best(&cases.values, &cases.offsets);
        Agreement {
            decisions: ours.len(),
            moves: values.len(),
            value_gap: gap(&values, &cases.values),
            same_best: ours.iter().zip(&theirs).filter(|(a, b)| a == b).count(),
            guess_gap: match (&cases.guess, self.guess_from(&contexts, &cases.state)) {
                (Some(theirs), Some(ours)) => Some(gap(&ours, theirs)),
                _ => None,
            },
        }
    }
}

/// Whether the arrays are a batch of decisions the network takes (the layout of
/// `Net::values`); what is wrong with them if not. `Net` panics on what this refuses.
pub fn check(state: &[f32], hist: &[i64], actions: &[i64], offsets: &[i64]) -> Result<(), String> {
    let n = state.len() / STATE_DIM;
    if state.len() != n * STATE_DIM || hist.len() != n * TOKENS {
        return Err(format!(
            "{} state values and {} history values are not of the same decisions",
            state.len(),
            hist.len()
        ));
    }
    let moves = actions.len() / ACTION_DIM;
    if actions.len() != moves * ACTION_DIM || offsets.len() != n + 1 || offsets[0] != 0 || offsets[n] != moves as i64 {
        return Err(format!("{} offsets do not cover {moves} moves of {n} decisions", offsets.len()));
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err("the offsets go down".into());
    }
    let limits = [WHO, KINDS, CARDS, BOUTS];
    if hist.chunks_exact(TOKEN_DIM).any(|t| t.iter().zip(limits).any(|(&v, most)| v < 0 || v >= most as i64)) {
        return Err("a history token out of range".into());
    }
    if actions.chunks_exact(ACTION_DIM).any(|a| a[0] < 0 || a[0] >= KINDS as i64 || a[1] < 0 || a[1] >= CARDS as i64) {
        return Err("a move out of range".into());
    }
    Ok(())
}

/// For every decision of `offsets`: the index of its best move among its own (the first
/// of equals) and that move's value.
pub fn best(values: &[f32], offsets: &[i64]) -> (Vec<usize>, Vec<f32>) {
    let rows = offsets.windows(2).map(|w| {
        let moves = &values[w[0] as usize..w[1] as usize];
        let pick = (0..moves.len()).fold(0, |best, i| if moves[i] > moves[best] { i } else { best });
        (pick, moves[pick])
    });
    rows.unzip()
}

/// Decisions with PyTorch's answers, as `python -m durak_train.export --cases` writes them.
#[derive(Clone, Debug)]
pub struct Cases {
    pub state: Vec<f32>,
    pub hist: Vec<i64>,
    pub actions: Vec<i64>,
    pub offsets: Vec<i64>,
    /// PyTorch's value of every move.
    pub values: Vec<f32>,
    /// PyTorch's guess logits, 36 for a decision.
    pub guess: Option<Vec<f32>>,
}

impl Cases {
    pub fn from_bytes(bytes: &[u8]) -> Result<Cases, String> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != b"DURAKCS1" {
            return Err("not a cases file of durak_train.export".into());
        }
        let (decisions, moves, guesses, width) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        if width != STATE_DIM {
            return Err(format!("states of {width} values, not {STATE_DIM}"));
        }
        let state = r.f32s(decisions * STATE_DIM)?;
        let hist = r.bytes_as_i64(decisions * TOKENS)?;
        let offsets: Vec<i64> = (0..=decisions).map(|_| r.u32().map(|v| v as i64)).collect::<Result<_, _>>()?;
        if offsets[0] != 0 || offsets[decisions] as usize != moves || offsets.windows(2).any(|w| w[1] <= w[0]) {
            return Err("the offsets do not cover the moves".into());
        }
        let actions = r.bytes_as_i64(moves * ACTION_DIM)?;
        let values = r.f32s(moves)?;
        let guess = if guesses != 0 { Some(r.f32s(decisions * 36)?) } else { None };
        Ok(Cases { state, hist, actions, offsets, values, guess })
    }
}

/// `Net::agreement`.
#[derive(Clone, Copy, Debug)]
pub struct Agreement {
    pub decisions: usize,
    pub moves: usize,
    /// The largest difference between the two values of a move.
    pub value_gap: f32,
    /// Decisions where both find the same best move.
    pub same_best: usize,
    /// The largest difference between the two guess logits of a card.
    pub guess_gap: Option<f32>,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::rng::Rng;

    /// A small network with random weights, for tests elsewhere.
    pub(crate) fn random_net(seed: u64, guess: bool) -> Net {
        let config = Config { guess, ..configs()[0] };
        Net::new(config, String::new(), weights(config, seed)).unwrap()
    }

    #[test]
    fn tanh_is_within_a_millionth() {
        let mut worst = 0.0f64;
        for i in -120_000..=120_000 {
            let x = i as f32 / 10_000.0;
            worst = worst.max((tanh(x) as f64 - (x as f64).tanh()).abs());
            worst = worst.max((sigmoid(x) as f64 - 1.0 / (1.0 + (-x as f64).exp())).abs());
        }
        assert!(worst < 1e-6, "off by {worst}");
        assert_eq!(tanh(0.0), 0.0);
        assert!(tanh(1e9) <= 1.0 && tanh(-1e9) >= -1.0);
    }

    fn noise(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| (rng.below(20_001) as f32 / 10_000.0 - 1.0) * scale).collect()
    }

    /// Random weights for `config`, shaped as PyTorch's.
    fn weights(config: Config, seed: u64) -> Tensors {
        let Config { hidden: h, layers, lstm: l, card_dim: cd, kind_dim: kd, outcomes, .. } = config;
        let mut rng = Rng::new(seed);
        let mut t = Tensors::default();
        let mut put = |name: &str, shape: &[usize], scale: f32| {
            let values = noise(&mut rng, shape.iter().product(), scale);
            t.insert(name.to_string(), (shape.to_vec(), values));
        };
        put("card.weight", &[CARDS, cd], 1.0);
        put("kind.weight", &[KINDS, kd], 1.0);
        put("who.weight", &[WHO, kd], 1.0);
        put("bout.weight", &[BOUTS, kd], 1.0);
        put("lstm.weight_ih_l0", &[4 * l, cd + 3 * kd], 0.3);
        put("lstm.weight_hh_l0", &[4 * l, l], 0.3);
        put("lstm.bias_ih_l0", &[4 * l], 0.3);
        put("lstm.bias_hh_l0", &[4 * l], 0.3);
        put("context.weight", &[h, STATE_DIM + l], 0.2);
        put("context.bias", &[h], 0.2);
        put("move.weight", &[h, kd + cd], 0.2);
        for i in 0..layers - 1 {
            put(&format!("body.{}.weight", 2 * i + 1), &[h, h], 0.2);
            put(&format!("body.{}.bias", 2 * i + 1), &[h], 0.2);
        }
        put(&format!("body.{}.weight", 2 * layers - 1), &[outcomes, h], 0.2);
        put(&format!("body.{}.bias", 2 * layers - 1), &[outcomes], 0.2);
        if config.guess {
            put("guesser.1.weight", &[24, h], 0.2);
            put("guesser.1.bias", &[24], 0.2);
            put("guesser.3.weight", &[36, 24], 0.2);
            put("guesser.3.bias", &[36], 0.2);
        }
        t
    }

    /// Decisions of games played at random, as an observation: state, hist, actions, offsets.
    fn decisions(count: usize, seed: u64) -> (Vec<f32>, Vec<i64>, Vec<i64>, Vec<i64>) {
        use crate::encode::{Token, action_code, encode_history, encode_state};
        use crate::game::{Game, Phase, Rules};
        let mut rng = Rng::new(seed);
        let (mut state, mut hist, mut actions, mut offsets) = (Vec::new(), Vec::new(), Vec::new(), vec![0]);
        let mut legal = Vec::new();
        while offsets.len() <= count {
            let mut deck = crate::cards::new_deck();
            rng.shuffle(&mut deck);
            let mut g = Game::new(2, Rules::default(), deck, false).unwrap();
            let mut history = Vec::new();
            while let Some(actor) = g.actor() {
                g.legal_actions(&mut legal);
                if rng.below(5) == 0 && offsets.len() <= count {
                    let n = state.len();
                    state.resize(n + STATE_DIM, 0.0);
                    encode_state(&g, actor as usize, &mut state[n..]);
                    let n = hist.len();
                    hist.resize(n + TOKENS, 0);
                    encode_history(&history, actor as usize, &mut hist[n..]);
                    legal.iter().for_each(|&a| actions.extend_from_slice(&action_code(a)));
                    offsets.push((actions.len() / ACTION_DIM) as i64);
                }
                let a = legal[rng.below(legal.len())];
                let new_bout = g.phase() == Phase::Attack && g.table().is_empty();
                history.push(Token { seat: actor, action: a, new_bout });
                g.act(actor, a).unwrap();
            }
        }
        (state, hist, actions, offsets)
    }

    /// `QNet.moves` and `QNet.guess` for one decision, written straight from the PyTorch
    /// module with the weights as PyTorch has them: nothing shared with `Net` but the names.
    fn plain(config: Config, t: &Tensors, state: &[f32], hist: &[i64], actions: &[i64]) -> (Vec<f32>, Vec<f32>) {
        let Config { layers, lstm: l, card_dim: cd, kind_dim: kd, outcomes, .. } = config;
        let w = |name: &str| &t[name].1[..];
        let times = |w: &[f32], b: Option<&[f32]>, x: &[f64]| -> Vec<f64> {
            let cols = x.len();
            (0..w.len() / cols)
                .map(|r| {
                    let sum: f64 = x.iter().enumerate().map(|(j, x)| w[r * cols + j] as f64 * x).sum();
                    sum + b.map_or(0.0, |b| b[r] as f64)
                })
                .collect()
        };
        let emb = |name: &str, dim: usize, i: usize| -> Vec<f64> {
            w(name)[i * dim..(i + 1) * dim].iter().map(|&v| v as f64).collect()
        };
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());

        // Suits: trumps become suit 0, the others keep their order.
        let trump = (0..4).max_by(|&a, &b| state[TRUMP + a].total_cmp(&state[TRUMP + b]).then(b.cmp(&a))).unwrap();
        let name = |s: usize| {
            if !config.canonical {
                s
            } else if s == trump {
                0
            } else {
                1 + (0..s).filter(|&x| x != trump).count()
            }
        };
        let card =
            |code: i64| if code == 0 { 0 } else { name((code as usize - 1) / 9) * 9 + (code as usize - 1) % 9 + 1 };
        let mut s = vec![0.0f64; STATE_DIM];
        for set in 0..SETS {
            for c in 0..36 {
                s[set * 36 + name(c / 9) * 9 + c % 9] = state[set * 36 + c] as f64;
            }
        }
        for i in TRUMP..STATE_DIM {
            s[i] = state[i] as f64;
        }
        if config.canonical {
            s[TRUMP..TRUMP + 4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }

        let (mut hs, mut cs) = (vec![0.0f64; l], vec![0.0f64; l]);
        for token in hist.chunks_exact(TOKEN_DIM) {
            let mut x = emb("who.weight", kd, token[0] as usize);
            x.extend(emb("kind.weight", kd, token[1] as usize));
            x.extend(emb("card.weight", cd, card(token[2])));
            x.extend(emb("bout.weight", kd, token[3] as usize));
            let a = times(w("lstm.weight_ih_l0"), Some(w("lstm.bias_ih_l0")), &x);
            let b = times(w("lstm.weight_hh_l0"), Some(w("lstm.bias_hh_l0")), &hs);
            for i in 0..l {
                let gate = |k: usize| a[k * l + i] + b[k * l + i];
                cs[i] = sigmoid(gate(1)) * cs[i] + sigmoid(gate(0)) * gate(2).tanh();
                hs[i] = sigmoid(gate(3)) * cs[i].tanh();
            }
        }
        let mut input = s.clone();
        input.extend(&hs);
        let context = times(w("context.weight"), Some(w("context.bias")), &input);
        let relu = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x.max(0.0)).collect() };

        let mut values = Vec::new();
        for a in actions.chunks_exact(ACTION_DIM) {
            let mut x = emb("kind.weight", kd, a[0] as usize);
            x.extend(emb("card.weight", cd, card(a[1])));
            let mv = times(w("move.weight"), None, &x);
            let mut x: Vec<f64> = context.iter().zip(&mv).map(|(c, m)| c + m).collect();
            for i in 0..layers - 1 {
                x = times(
                    w(&format!("body.{}.weight", 2 * i + 1)),
                    Some(w(&format!("body.{}.bias", 2 * i + 1))),
                    &relu(&x),
                );
            }
            let last = 2 * layers - 1;
            let raw = times(w(&format!("body.{last}.weight")), Some(w(&format!("body.{last}.bias"))), &relu(&x));
            values.push(if outcomes == 1 {
                raw[0] as f32
            } else {
                let e: Vec<f64> = raw.iter().map(|x| x.exp()).collect();
                ((e[2] - e[0]) / (e[0] + e[1] + e[2])) as f32
            });
        }
        let mut guess = Vec::new();
        if config.guess {
            let mid = times(w("guesser.1.weight"), Some(w("guesser.1.bias")), &relu(&context));
            let renamed = times(w("guesser.3.weight"), Some(w("guesser.3.bias")), &relu(&mid));
            guess = (0..36).map(|c| renamed[name(c / 9) * 9 + c % 9] as f32).collect();
        }
        (values, guess)
    }

    fn configs() -> Vec<Config> {
        let base = Config {
            hidden: 24,
            layers: 3,
            lstm: 12,
            card_dim: 8,
            kind_dim: 4,
            canonical: true,
            outcomes: 1,
            guess: true,
        };
        vec![
            base,
            Config { canonical: false, ..base },
            Config { outcomes: 3, guess: false, layers: 1, ..base },
            Config { hidden: 40, layers: 4, lstm: 9, card_dim: 5, kind_dim: 3, ..base },
        ]
    }

    #[test]
    fn the_same_answers_as_the_plain_forward_pass() {
        let (state, hist, actions, offsets) = decisions(120, 5);
        for (k, config) in configs().into_iter().enumerate() {
            let t = weights(config, 100 + k as u64);
            let net = Net::new(config, String::new(), t.clone()).unwrap();
            let values = net.values(&state, &hist, &actions, &offsets);
            let guess = net.guess(&state, &hist);
            assert_eq!(guess.is_some(), config.guess);
            for i in 0..offsets.len() - 1 {
                let moves = offsets[i] as usize..offsets[i + 1] as usize;
                let (v, g) = plain(
                    config,
                    &t,
                    &state[i * STATE_DIM..(i + 1) * STATE_DIM],
                    &hist[i * TOKENS..(i + 1) * TOKENS],
                    &actions[moves.start * ACTION_DIM..moves.end * ACTION_DIM],
                );
                for (ours, theirs) in values[moves].iter().zip(&v) {
                    assert!((ours - theirs).abs() < 2e-5, "{config:?}, decision {i}: {ours} and {theirs}");
                }
                if let Some(guess) = &guess {
                    for (ours, theirs) in guess[i * 36..(i + 1) * 36].iter().zip(&g) {
                        assert!((ours - theirs).abs() < 2e-5, "{config:?}, decision {i}: guess {ours} and {theirs}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_batch_gives_what_its_positions_give_alone() {
        // Shared histories, the padding's shortcut and the chunks of moves change nothing:
        // not a bit.
        let (state, hist, actions, offsets) = decisions(150, 9);
        let config = configs()[0];
        let net = Net::new(config, String::new(), weights(config, 3)).unwrap();
        // Some decisions twice, so that histories are shared.
        let rows: Vec<usize> = (0..150).chain((0..150).step_by(3)).collect();
        let (mut s, mut h, mut a, mut o) = (Vec::new(), Vec::new(), Vec::new(), vec![0i64]);
        for &i in &rows {
            s.extend_from_slice(&state[i * STATE_DIM..(i + 1) * STATE_DIM]);
            h.extend_from_slice(&hist[i * TOKENS..(i + 1) * TOKENS]);
            a.extend_from_slice(&actions[offsets[i] as usize * ACTION_DIM..offsets[i + 1] as usize * ACTION_DIM]);
            o.push((a.len() / ACTION_DIM) as i64);
        }
        let together = net.values(&s, &h, &a, &o);
        let guesses = net.guess(&s, &h).unwrap();
        for (k, &i) in rows.iter().enumerate() {
            let moves = &actions[offsets[i] as usize * ACTION_DIM..offsets[i + 1] as usize * ACTION_DIM];
            let (state, hist) = (&state[i * STATE_DIM..(i + 1) * STATE_DIM], &hist[i * TOKENS..(i + 1) * TOKENS]);
            let alone = net.values(state, hist, moves, &[0, (moves.len() / ACTION_DIM) as i64]);
            assert_eq!(alone, &together[o[k] as usize..o[k + 1] as usize], "decision {i}");
            assert_eq!(net.guess(state, hist).unwrap(), &guesses[k * 36..(k + 1) * 36], "decision {i}");
        }
        let (pick, value) = best(&together, &o);
        assert!(pick.iter().zip(&value).enumerate().all(|(k, (&p, &v))| together[o[k] as usize + p] == v));
    }

    #[test]
    fn a_weights_file_is_read_back() {
        let config = configs()[0];
        let t = weights(config, 8);
        let mut bytes = b"DURAKNN1".to_vec();
        let c = [config.hidden, config.layers, config.lstm, config.card_dim, config.kind_dim, 1, config.outcomes, 1];
        c.iter().for_each(|&v| bytes.extend_from_slice(&(v as u32).to_le_bytes()));
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(b"test");
        bytes.extend_from_slice(&(t.len() as u32).to_le_bytes());
        for (name, (shape, values)) in &t {
            bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            shape.iter().for_each(|&d| bytes.extend_from_slice(&(d as u32).to_le_bytes()));
            values.iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
        }
        let read = Net::from_bytes(&bytes).unwrap();
        assert_eq!((read.config, read.note.as_str()), (config, "test"));
        let (state, hist, actions, offsets) = decisions(20, 2);
        let made = Net::new(config, String::new(), t).unwrap();
        assert_eq!(read.values(&state, &hist, &actions, &offsets), made.values(&state, &hist, &actions, &offsets));
        // A file cut short, and one of another kind.
        assert!(Net::from_bytes(&bytes[..bytes.len() - 5]).is_err());
        assert!(Net::from_bytes(b"DURAKCS1 and so on").is_err());
    }
}
