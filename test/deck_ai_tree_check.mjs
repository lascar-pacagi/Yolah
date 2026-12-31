// The search that runs in doc/deck_ai.html (section 3.4) against the same code compiled for this
// computer (test/final_deck_mcts_check.sh exemple): the same visits and the same share of wins after
// 1, 100, … 20 000 iterations. Without fused multiply-add on both sides: WebAssembly has none, and
// one rounding is enough to change a random draw, then the search.
// `node test/deck_ai_tree_check.mjs`, after doc/build_deck_doc.py.
import { execFileSync } from 'child_process';
import fs from 'fs';
import path from 'path';
import { createRequire } from 'module';
const here = path.dirname(new URL(import.meta.url).pathname), require = createRequire(import.meta.url);
const html = fs.readFileSync(path.join(here, '../doc/deck_ai.html'), 'utf8');
const code = html.match(/<script id="tree-engine">([\s\S]*?)<\/script>/)[1];
const native = execFileSync('bash', [path.join(here, 'final_deck_mcts_check.sh'), 'exemple'], { env: { ...process.env, EXTRA: '-ffp-contract=off' }, encoding: 'utf8' });
const NAMES = ['aucune carte', 'Meteores', 'Cage', 'Zugzwang (+1)'];
const SEARCH = native.split(/^(?=\d+ itérations)/m).slice(1).map(t => [parseInt(t), ...NAMES.map(name => {
  const r = t.split('\n').map(l => l.trim()).find(l => l.startsWith(name + ' '));
  return r ? r.slice(name.length).match(/[\d.]+/g).map(Number) : [0, 0];
})]);
const m = await new Function('require', '__filename', '__dirname', code + '\nreturn SearchEngine;')(require, here, here)();
const text = (name, n = 0) => m.cwrap(name, 'string', Array(n).fill('number'));
const run = m.cwrap('run', 'number', ['number']);
let bad = 0;
const check = (ok, what) => { if (!ok) { bad++; console.log('DIFFERENT: ' + what); } };
for (const followed of [false, true]) {              // the second time, some iterations are followed step by step
  m._start();
  const t0 = Date.now();
  for (const [n, ...choices] of SEARCH) {
    while (run(0) < n) {
      if (!followed || run(0) % 97) { run(1); continue; }
      const t = JSON.parse(text('follow')()), before = JSON.parse(text('tree', 4)(13, 7, 1, 1)), after = JSON.parse(text('tree', 4)(13, 7, 1, 0));
      check(before.map(x => x[0]).join() === after.map(x => x[0]).join(), `the same nodes before and after iteration ${run(0)}`);
      for (const [i, x] of after.entries()) check(x[3] - before[i][3] === (x[0] === 0 || t.path.includes(x[0]) ? 1 : 0), `visits of node ${x[0]}, iteration ${run(0)}`);
      for (const c of t.choices) {                   // the choice taken has the best score
        const mine = c.rows.find(r => r[0] === c.chosen);
        if (!c.fresh) check(mine && mine[2] + mine[3] > c.rows[0][2] + c.rows[0][3] - 2e-4, `choice at node ${c.node}, iteration ${run(0)}`);
      }
    }
    const rows = JSON.parse(text('rows', 1)(0)).rows;
    [0, 10, 11, 29].forEach((card, i) => {
      const r = rows.find(x => x[0] === card * 256), [visits, q] = choices[i];
      check(r[1] === visits && (!visits || Math.abs(100 * r[2] - q) < 0.06), `${n} iterations, card ${card}: ${r} instead of ${choices[i]}`);
    });
  }
  console.log(`20 000 iterations${followed ? ', some of them followed' : ''}: ${((Date.now() - t0) / 1000).toFixed(1)} s`);
}
console.log(bad ? `${bad} differences` : 'the same search');
process.exit(bad ? 1 : 0);
