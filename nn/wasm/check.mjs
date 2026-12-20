// The WebAssembly build in Node (the same V8 as in Chrome): the network against PyTorch's
// answers, then games of a measurement with the time of every move.
//
//   node nn/wasm/check.mjs WEIGHTS [options]
//   --cases FILE       compare the network with PyTorch's answers (durak_train.export --cases)
//   --slots N          slots to play (default 0: no games); --rounds N games in each (2)
//   --seed N           the measurement's seed (7000001), --level N the opponent (5)
//   --search SPEC      rollouts, as --search of the native program; --late: the late-deck search
//   --late-budget N, --solve-budget N   as there (1000000, 300000)
//   --results FILE     write every game's result: a line a slot, a column a round
//   --expect FILE      results of the native program (its --results) that must be the same
//
// Build first: nn/wasm/build.sh.
import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import * as wasm from "./pkg/durak.js";
import { play, report, summary } from "./games.mjs";

const { values: a, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    cases: { type: "string" },
    slots: { type: "string", default: "0" },
    rounds: { type: "string", default: "2" },
    seed: { type: "string", default: "7000001" },
    level: { type: "string", default: "5" },
    search: { type: "string" },
    late: { type: "boolean", default: false },
    "late-budget": { type: "string", default: "1000000" },
    "solve-budget": { type: "string", default: "300000" },
    results: { type: "string" },
    expect: { type: "string" },
  },
});
if (positionals.length !== 1) {
  console.error("usage: node nn/wasm/check.mjs WEIGHTS [--cases FILE] [--slots N ...]");
  process.exit(2);
}
const file = new URL("./pkg/durak_bg.wasm", import.meta.url);
const binary = readFileSync(file);
wasm.initSync({ module: binary });
const weights = readFileSync(positionals[0]);
console.log(`${positionals[0]}: ${weights.length} bytes; module ${binary.length} bytes, SIMD ${wasm.simd() ? "on" : "off"}; node ${process.version}`);

let failed = false;
if (a.cases) {
  const t = performance.now();
  const c = JSON.parse(wasm.check(weights, readFileSync(a.cases)));
  const took = performance.now() - t;
  const guess = c.guess_gap === null ? "" : `, guesses within ${c.guess_gap.toExponential(2)}`;
  console.log(`${a.cases}: ${c.decisions} decisions, ${c.moves} moves: values within ${c.value_gap.toExponential(2)} of PyTorch's, ` +
    `the same best move in ${c.same_best}${guess} (${((1000 * took) / c.decisions).toFixed(0)} µs a decision)`);
  if (c.value_gap > 1e-4 || c.same_best < 0.999 * c.decisions) {
    console.log("FAILED: the network differs from PyTorch");
    failed = true;
  }
}

// The Table interface: one game of the network against bot3, every view parsed.
{
  const bot = new wasm.Bot(weights, undefined, false, 0, 0);
  const table = new wasm.Table(1n);
  let moves = 0;
  while (!table.is_over() && moves < 2000) {
    const seat = table.actor();
    const views = [0, 1].map((s) => JSON.parse(table.view(s)));
    const legal = Array.from(table.legal());
    const move = seat === 0 ? Array.from(table.net_move(bot, 5n)).slice(0, 3) : Array.from(table.bot_move(3, 5n));
    let listed = false;
    for (let i = 0; i < legal.length; i += 3) listed ||= legal[i] === move[0] && legal[i + 1] === move[1] && (move[0] !== 2 || legal[i + 2] === move[2]);
    if (!listed || views[seat].actor !== seat || views[0].hand.length !== views[1].players[0].cardCount || legal.length % 3 !== 0) {
      console.log(`FAILED: Table at move ${moves}: move ${move} of ${legal}, views ${JSON.stringify(views)}`);
      failed = true;
      break;
    }
    moves++;
  }
  console.log(`Table: a game of ${moves} moves, ${table.is_over() ? `over, durak ${table.durak()}` : "NOT over"}`);
  failed ||= !table.is_over();
  table.free();
  bot.free();
}

const slots = Number(a.slots);
if (slots > 0) {
  const bot = new wasm.Bot(weights, a.search, a.late, Number(a["late-budget"]), Number(a["solve-budget"]));
  console.log(`${bot.note()}; ${a.search === undefined ? "the network" : `rollouts: ${a.search || "defaults"}`}${a.late ? ", last deck cards: search" : ""}`);
  const run = play(wasm, bot, { seed: a.seed, slots, rounds: Number(a.rounds), level: Number(a.level) });
  console.log(`vs bot${a.level}: ` + report(summary(run)).join("\n"));
  const text = run.results.map((row) => row.join(" ")).join("\n") + "\n";
  if (a.results) writeFileSync(a.results, text);
  if (a.expect) {
    const expected = readFileSync(a.expect, "utf8").split("\n").filter(Boolean).slice(0, slots)
      .map((line) => line.split(" ").slice(0, Number(a.rounds)).join(" ")).join("\n") + "\n";
    const games = slots * Number(a.rounds);
    if (text === expected) {
      console.log(`the same result as natively in each of ${games} games`);
    } else {
      const mine = text.split(/\s+/), theirs = expected.split(/\s+/);
      const differ = mine.filter((r, i) => r !== theirs[i]).length;
      console.log(`FAILED: ${differ} of ${games} games end differently than natively`);
      failed = true;
    }
  }
}
process.exit(failed ? 1 : 0);
