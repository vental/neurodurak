// The games of a measurement, played by the WebAssembly module, with the time of every move
// of the network's bot: for check.mjs. The same games and the same table as
// `cargo run --release --example netbot` natively.

/** What `Match.next()` answers. */
const NET = 0, OPPONENT = 1, SOLVE = 2, OVER = 3;
/** What `Match.net_move()` answers: how the move was chosen. */
const ENDGAME = 0, LATE = 1, NETWORK = 3, SEARCH = 4;

/**
 * Play `slots` slots of `rounds` games each against a bot of `level`.
 * `wasm`: the module's exports; `bot`: a `Bot`; `seed`: of the measurement, as in --seed.
 * `onSlot(done, slots)` is called after every slot. Results: a row a slot, a number a game
 * (1 the network won, 0 a draw, -1 it is the durak).
 */
export function play(wasm, bot, { seed, slots, rounds, level = 5, mirror = true, playOut = false }, onSlot) {
  const times = { net: [], search: [], searchDeck7: [], searchDeck3: [], late: [], lateFailed: [], endgame: [], solve: [] };
  const results = [];
  let positions = 0, switched = 0;
  const started = performance.now();
  for (let index = 0; index < slots; index++) {
    const match = new wasm.Match(BigInt(seed), index, level, mirror, playOut);
    const row = [];
    for (let round = 0; round < rounds; round++) {
      match.deal();
      for (;;) {
        const next = match.next();
        if (next === OVER) break;
        if (next === OPPONENT) {
          match.opponent_move();
          continue;
        }
        const t = performance.now();
        if (next === SOLVE) {
          match.solve();
          times.solve.push(performance.now() - t);
          continue;
        }
        const how = match.net_move(bot);
        const took = performance.now() - t;
        if (match.late_failed()) times.lateFailed.push(took);
        else if (how === ENDGAME) times.endgame.push(took);
        else if (how === LATE) times.late.push(took);
        else if (how === NETWORK) times.net.push(took);
        else if (how === SEARCH) {
          times.search.push(took);
          (match.deck_then() >= 7 ? times.searchDeck7 : times.searchDeck3).push(took);
        }
        if (how === SEARCH) {
          positions += match.positions() - 1;
          switched += match.switched() ? 1 : 0;
        }
      }
      row.push(match.result());
    }
    match.free();
    results.push(row);
    onSlot?.(index + 1, slots);
  }
  return { results, times, positions, switched, seconds: (performance.now() - started) / 1000 };
}

/** Count, mean, median, 95th and 99th percentile and the largest of `times` (ms). */
export function spread(times) {
  if (times.length === 0) return null;
  const sorted = Float64Array.from(times).sort();
  const at = (q) => sorted[Math.round((sorted.length - 1) * q)];
  const mean = sorted.reduce((a, b) => a + b, 0) / sorted.length;
  return { n: sorted.length, mean, median: at(0.5), p95: at(0.95), p99: at(0.99), max: sorted[sorted.length - 1] };
}

const ROWS = [
  ["net", "the network"],
  ["search", "rollouts"],
  ["searchDeck7", "  7 or more cards in the deck"],
  ["searchDeck3", "  3 to 6"],
  ["late", "last deck cards: search"],
  ["lateFailed", "  that gave nothing, then the rest"],
  ["endgame", "endgame move (solver)"],
  ["solve", "the endgame solved once"],
];

/** The share of games the network lost, won and drew, and the times as rows of numbers. */
export function summary(run) {
  const games = run.results.flat();
  const share = (x) => games.filter((r) => r === x).length / games.length;
  const rows = ROWS.map(([key, label]) => ({ key, label, ...spread(run.times[key]) })).filter((r) => r.n);
  const searched = run.times.search.length;
  return {
    games: games.length,
    durak: share(-1),
    won: share(1),
    draw: share(0),
    seconds: run.seconds,
    searchPositions: searched ? run.positions / searched : 0,
    searchSwitched: searched ? run.switched / searched : 0,
    rows,
  };
}

/** `summary` as the lines of text the native program prints. */
export function report(s) {
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const lines = [`durak ${pct(s.durak)}, won ${pct(s.won)}, draws ${pct(s.draw)} (${s.games} games, ${s.seconds.toFixed(0)} s)`];
  if (s.searchPositions) {
    lines.push(`    rollouts: another move than the network's in ${pct(s.searchSwitched)} of them, ${s.searchPositions.toFixed(0)} positions a decision`);
  }
  const num = (x) => x.toFixed(2).padStart(9);
  lines.push("    a move of the bot, ms:".padEnd(38) + "moves     mean   median      95%      99%      max");
  for (const r of s.rows) {
    lines.push("    " + r.label.padEnd(34) + String(r.n).padStart(5) + num(r.mean) + num(r.median) + num(r.p95) + num(r.p99) + num(r.max));
  }
  return lines;
}
