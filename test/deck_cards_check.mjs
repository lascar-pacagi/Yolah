// The examples of doc/deck_cards.html, played again with the rules inside the page: every action must
// be allowed, every card must be played (or do its work), every sentence that gives points must
// agree with the score. `node test/deck_cards_check.mjs [-v]`, after doc/build_deck_cards.py.
import fs from 'fs';
import path from 'path';
import { createRequire } from 'module';
const here = path.dirname(new URL(import.meta.url).pathname), verbose = process.argv.includes('-v');
const require = createRequire(import.meta.url);
const html = fs.readFileSync(process.env.PAGE || path.join(here, '../doc/deck_cards.html'), 'utf8');
const part = id => html.match(new RegExp(`<script id="${id}">([\\s\\S]*?)</script>`))[1];
const load = (code, names) => new Function('module', 'require', '__filename', '__dirname', code + `\nreturn {${names}};`)(undefined, require, here, here);
const { DeckEngine } = load(part('engine'), 'DeckEngine');
const { SCENES, position, parseAction, Game, sqName } = load(part('scenes') + part('game'), 'SCENES,position,parseAction,Game,sqName');
const game = new Game(await DeckEngine());
let bad = 0;
const wrong = (id, what) => { bad++; console.log(`card ${id}: ${what}`); };
for (let id = 1; id <= 115; id++) {
  const e = SCENES[id];
  if (!e) { wrong(id, 'no example'); continue; }
  const p = position(id);
  game.setup(p);
  let st = game.state(), done = 0;
  if (st.pc[0].length !== 4 || st.pc[1].length !== 4) wrong(id, 'not 4 pieces a side ' + JSON.stringify(p));
  if (verbose) console.log(`\n${id}  ${e.t}  [free ${st.free}]`);
  const before = [0, 0];
  for (const [text, words] of e.s) {
    const want = parseAction(text);
    try {
      if (want.look) {
        const r = game.slides();
        if (verbose) console.log('   ?', want.look.map(q => sqName(q) + ': ' + (r[q] || []).map(sqName).join(' ')).join(' | '), '—', words);
        continue;
      }
      const side = st.side, f = game.find(want);
      game.play(f.index);
      const now = game.state(), gain = [now.score[0] - st.score[0], now.score[1] - st.score[1]];
      if (want.card === id) done = 1;
      if (verbose) console.log(`   ${side ? 'W' : 'B'} ${text}  +${gain}  —`, words);
      if (now.side === side && !want.failed) wrong(id, text + ': same side to move');
      // "N points" or "1 point" in the sentence: the points of this action, in one or two parts
      const said = [...words.matchAll(/(\d+) points?/g)].map(m => +m[1]);
      const got = gain[0] + gain[1], last = now.over ? Math.abs(now.diff - (now.score[0] - now.score[1])) : 0;
      if (said.length && got + last !== said.reduce((x, y) => x + y, 0) && !(/en plus/.test(words) && got === said[0] + 1) && !said.includes(got) && !said.includes(gain[1 - side]) && !said.includes(last)
          && !(/encore 1|chacune|cases traversées/.test(words))) wrong(id, `${text}: gains ${gain}, the sentence says "${words}"`);
      st = now;
    } catch (x) { wrong(id, text + ': ' + x.message); break; }
  }
  if (!done && !(id >= 103 && id <= 109) && ![70, 72, 74, 75, 86, 87, 88].includes(id)) wrong(id, 'the card is never played');
}
console.log(bad ? `${bad} errors` : '115 examples: every action is allowed by the rules');
process.exit(bad ? 1 : 0);
