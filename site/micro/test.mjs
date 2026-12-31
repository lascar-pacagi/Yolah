// node test.mjs [games] — the WebAssembly MicroPlayer against the native one: the same moves at
// equal depth, on whole games after 4 random moves; then the depth reached in 200 ms.
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import load from '../js/micro.mjs';

// a .js file: node takes it as a module only this way
const { Yolah, name } = await import('data:text/javascript,' + encodeURIComponent(readFileSync('../js/yolah.js', 'utf8')));

const wasm = await load(), games = Number(process.argv[2] ?? 60);
const native = text => spawnSync('./out/micro_native', { input: text, encoding: 'utf8' }).stdout.trim().split('\n').map(l => l.split(' ').map(Number));
let seed = 1;
const random = n => (seed = (seed * 48271) % 2147483647) % n;
const median = v => v.sort((a, b) => a - b)[v.length >> 1];

let moves = 0, same = 0, nodes = 0, illegal = 0;
for (let g = 0; g < games; g++) {
  const y = new Yolah(), depth = 1 + g % 6, asked = [];
  let text = 's\n';
  wasm._start();
  const play = (from, to) => { y.play(from, to); wasm._play(from, to); text += `p ${from} ${to}\n`; };
  for (let i = 0; i < 4; i++) { const m = y.moves(); play(...m[random(m.length)]); }
  while (!y.over) {
    const m = wasm._think(1e6, depth), from = m & 63, to = m >> 6;
    asked.push([m, wasm._last_depth(), wasm._last_nodes()]);
    text += `t 1000000 ${depth}\n`;
    if (!y.moves().some(([a, b]) => a === from && b === to)) { illegal++; console.log('illegal', name(from), name(to)); break; }
    play(from, to);
  }
  native(text).forEach((r, i) => { moves++; same += r[0] === asked[i][0]; nodes += r[2] === asked[i][2]; });
}
console.log(`${games} games, depths 1 to 6: ${same}/${moves} same moves, ${nodes}/${moves} same numbers of nodes, ${illegal} illegal`);

const lines = { wasm: [], native: [] };
for (let g = 0; g < 40; g++) {
  const y = new Yolah();
  let text = 's\n';
  wasm._start();
  for (let i = 0; i < 4 + g % 4 * 10 && !y.over; i++) { const m = y.moves(), [a, b] = m[random(m.length)]; y.play(a, b); wasm._play(a, b); text += `p ${a} ${b}\n`; }
  if (y.moves().length < 2) continue;
  wasm._think(200, 56);
  const w = [wasm._last_depth(), wasm._last_nodes()], n = native(text + 't 200 56\n')[0].slice(1);
  if (w[0] === 56 || n[0] === 56 || w[1] < 50000) continue;   // solved before the end of the time
  lines.wasm.push(w); lines.native.push(n);
}
for (const [k, v] of Object.entries(lines))
  console.log(`${k}: in 200 ms, ${v.length} positions, median depth ${median(v.map(x => x[0]))}, ${(5 * median(v.map(x => x[1])) / 1e6).toFixed(2)} M nodes/s`);
