// The page: the gallery, the panel of the chosen card, its example and the reader's own moves.
const $ = s => document.querySelector(s);
const esc = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const SIDE = ['Noir', 'Blanc'];
const wait = ms => new Promise(r => setTimeout(r, calm.matches ? 0 : ms));
const BY_ID = Object.fromEntries(CARDS.map(c => [c.id, c]));
const label = id => BY_ID[id].name + (BY_ID[id].label ? ' (' + BY_ID[id].label + ')' : '');

// ── The gallery ──
const gallery = $('#gallery');
for (const cat of CATEGORIES) {
  const list = CARDS.filter(c => c.cat === cat.key);
  const s = document.createElement('section');
  s.dataset.cat = cat.key;
  s.style.setProperty('--cat', cat.color);
  s.innerHTML = `<h2><svg viewBox="-50 -50 100 100" aria-hidden="true"><path d="${cat.icon}"/></svg>${cat.name}<small>${list.length} cartes</small></h2><div class="cards">` +
    list.map(c => `<button class="card${c.label ? ' two' : ''}" data-id="${c.id}" aria-label="${esc(c.name)}${c.label ? ', ' + esc(c.label) : ''}"><img loading="lazy" alt="" src="${IMAGES[c.image]}">
      <span class="price">${c.price ?? '–'}</span><span class="name">${esc(c.name)}</span><span class="label">${esc(c.label || '')}</span></button>`).join('') + '</div>';
  gallery.appendChild(s);
}
gallery.addEventListener('click', e => { const b = e.target.closest('.card'); if (b) location.hash = 'carte-' + b.dataset.id; });

let shownCat = '';
const plain = t => t.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/’/g, "'");
function filter() {
  const words = plain($('#search').value).split(/\s+/).filter(Boolean);
  let n = 0;
  for (const c of CARDS) {
    const text = plain([c.name, c.label || '', c.rule, 'n' + c.id].join(' '));
    const ok = (!shownCat || c.cat === shownCat) && words.every(w => text.includes(w));
    gallery.querySelector(`[data-id="${c.id}"]`).hidden = !ok;
    n += ok;
  }
  for (const s of gallery.children) s.hidden = !s.querySelector('.card:not([hidden])');
  $('#none').hidden = n > 0;
}
$('#cats').innerHTML = `<button data-cat="" aria-pressed="true">Toutes</button>` + CATEGORIES.map(c => `<button data-cat="${c.key}" aria-pressed="false" style="--cat:${c.color}">${c.name}</button>`).join('');
$('#cats').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b) return;
  shownCat = b.dataset.cat;
  for (const o of $('#cats').children) o.setAttribute('aria-pressed', o === b);
  filter();
});
$('#search').addEventListener('input', filter);

// ── The panel ──
let game, board, card = null, scene, steps, at = 0, own = false, sel = null, run = 0;   // run: changes when what is under way must stop
const visible = () => CARDS.filter(c => !gallery.querySelector(`[data-id="${c.id}"]`).hidden);

function open(id) {
  card = BY_ID[id]; scene = SCENES[id];
  steps = scene.s.map(([text, words]) => ({ want: parseAction(text), words }));
  for (const b of gallery.querySelectorAll('.card')) b.toggleAttribute('data-open', +b.dataset.id === id);
  const cat = CATEGORIES.find(c => c.key === card.cat);
  $('#panel').style.setProperty('--cat', cat.color);
  $('#art').innerHTML = `<img alt="" src="${IMAGES[card.image]}"><span class="price">${card.price ?? '–'}</span><span class="name">${esc(card.name)}</span>`;
  $('#title').textContent = card.name;
  $('#meta').textContent = `n° ${id} · ${cat.name} · ` + (card.price ? `${card.price} point${card.price > 1 ? 's' : ''} au draft` : 'retirée du draft');
  $('#rule').textContent = card.rule;
  const kin = CARDS.filter(c => c.kin === card.kin);
  $('#kin').innerHTML = kin.length > 1 ? 'Variantes : ' + kin.map(c => c === card ? `<b>${esc(c.label || c.name)}</b>` : `<a href="#carte-${c.id}">${esc(c.label || c.name)}</a>`).join(' · ') : '';
  $('#notes').innerHTML = (scene.n || []).map(t => `<li>${esc(t)}</li>`).join('');
  document.body.classList.add('panel-open');
  $('#panel').scrollTop = 0;
  counters();
  example(0);
}

// The counters that the opponent could play right after the card, on this very example.
function counters() {
  const i = steps.findIndex(s => s.want.card === card.id && !s.want.failed);
  let list = [];
  if (i >= 0) {
    game.setup(position(card.id));
    for (const s of steps.slice(0, i + 1)) if (!s.want.look) game.play(game.find(s.want).index);
    if (!game.state().over) list = game.answers();
  }
  $('#counters').innerHTML = list.length ? 'Sur cet exemple, l’adversaire pourrait répondre par : ' + list.map(c => `<a href="#carte-${c}">${esc(BY_ID[c].name)}</a>`).join(', ') + '.' : '';
}

// ── The example ──
function lookAt(squares) {
  const can = game.slides();
  board.mark(squares, squares.flatMap(q => can[q] || []));
}
function buttons() {
  $('#back').disabled = at === 0;
  $('#next').disabled = at === steps.length;
  $('#next').textContent = at === 0 ? '▶ Voir l’exemple' : at === steps.length ? 'Exemple terminé' : 'Suite ▶';
  $('#count').textContent = at ? `${at} / ${steps.length}` : '';
}
function example(n) {                          // straight to the step n
  run++; own = false; sel = null; at = n;
  game.setup(position(card.id));
  let trail = null;
  for (const s of steps.slice(0, n)) {
    if (s.want.look) continue;
    const before = game.state(), f = game.find(s.want);
    trail = f.action[0] >= 0 ? wayOf(s.want.copy || s.want.card, f.action[0], f.action[1], f.action[2], before) : null;
    game.play(f.index);
  }
  const st = game.state();
  board.show(st, null, false); board.drawTrail(trail); board.decorate(st); board.ask(); board.mark();
  if (n && steps[n - 1].want.look) lookAt(steps[n - 1].want.look);
  $('#say').textContent = n ? steps[n - 1].words : scene.t;
  status(st); buttons(); mode();
}
async function next() {
  if (at === steps.length) return;
  const mine = ++run, { want, words } = steps[at++];
  $('#say').textContent = words;
  buttons();
  if (want.look) { board.drawTrail(null); lookAt(want.look); return; }
  const before = game.state(), f = game.find(want);
  game.play(f.index);
  await act(before, f, want.copy || want.card, mine);
}
// Shows an action already played in `game`: the effect then the slide, or the slide then the rest.
async function act(before, f, id, mine, slid = false) {
  const [a, b, x] = f.action, now = game.state();
  board.mark(); board.ask(); board.drawTrail(null);
  let view = before;
  if (f.between) { await board.show(view = f.between); await wait(550); if (mine !== run) return; }
  if (a >= 0 && !slid) {
    const way = wayOf(id, a, b, x, view), who = before.pc[0].includes(a) || view.pc[0].includes(a) ? 0 : 1;
    const mid = { pc: view.pc.map((p, t) => t === who ? p.map(q => q === a ? b : q) : p), holes: [...view.holes, a] };
    if (id === 6) mid.holes.push(x);
    if (id === 114) mid.holes = now.holes;
    if (id === 5) mid.holes = mid.holes.filter(q => q !== b);
    await board.show(mid, way);
    if (mine !== run) return;
    board.drawTrail(way);
    const rest = now.pc.some((p, t) => p.some(q => !mid.pc[t].includes(q))) || now.holes.length !== mid.holes.length || now.holes.some(q => !mid.holes.includes(q));
    if (rest) { await wait(350); if (mine !== run) return; }
  }
  await board.show(now);
  if (mine !== run) return;
  board.decorate(now); status(now);
}

// ── What is going on ──
const turns = n => n + (n > 1 ? ' tours' : ' tour');
const GOALS = [[1, 'Alignement'], [2, 'Geôlier'], [4, 'Dernier mot'], [8, 'Territoire'], [16, 'Cibles'], [32, 'Fraternité, 2 pièces'], [64, 'Fraternité, 3 pièces'], [128, 'Fraternité, 4 pièces']];
function status(st) {
  const [b, w] = st.score;
  let extra = '';
  if (st.over && st.hunt < 0 && st.diff !== b - w) extra = ` · avec Dernier mot : ${SIDE[st.diff > b - w ? 0 : 1]} +2`;
  $('#score').innerHTML = `<span class="who b${!st.over && !st.side ? ' on' : ''}">Noir <b>${b}</b></span><span class="who w${!st.over && st.side ? ' on' : ''}">Blanc <b>${w}</b></span><span>${st.over ? 'Partie finie' + extra : 'À ' + SIDE[st.side] + ' de jouer'}</span><span>${st.free} case${st.free > 1 ? 's' : ''} libre${st.free > 1 ? 's' : ''}</span>`;
  const l = [];
  if (st.hunt >= 0) l.push(`${SIDE[st.hunt]} gagne la partie : la pièce visée est enfermée.`);
  for (let t = 0; t < 2; t++) {
    const me = SIDE[t], he = SIDE[1 - t];
    if (st.frozen[t]) l.push(`${me} passe son prochain tour.`);
    if (st.shield[t].length) l.push(`${me} ne peut ni entrer ni passer dans les cases bleues, à son prochain tour.`);
    if (st.forced[t] >= 0) l.push(`${me} doit bouger la pièce ${sqName(st.forced[t])}.`);
    if (st.swap[t]) l.push(`${me} doit glisser une pièce de l’adversaire.`);
    if (st.embargo[t][0]) l.push(`Embargo sur ${me}, encore ${turns(st.embargo[t][0])} : ` + [`chaque carte jouée donne 2 points à ${he}.`, 'aucune carte, sauf Libération.', 'jouer une carte lui coûte son tour suivant.'][st.embargo[t][1]]);
    if (st.restr[t][0]) l.push(`${me} ne glisse ` + (st.restr[t][2] < 7 ? 'que de deux cases au plus' : st.restr[t][1] === 0x55 ? 'qu’en ligne ou en colonne' : 'qu’en diagonale') + `, encore ${turns(st.restr[t][0])}.`);
    if (st.zoneTurns[t]) l.push(`Cases rayées interdites à ${me}, encore ${turns(st.zoneTurns[t])}.`);
    if (st.offTurns[t]) l.push(`Quarts sombres fermés à ${me}, encore ${turns(st.offTurns[t])}.`);
    if (st.kingTurns[t]) l.push(`${he} doit protéger la pièce couronnée, encore ${turns(st.kingTurns[t])}.`);
    for (const [bit, name] of GOALS) if (st.obj[t] & bit) l.push(`Objectif de ${me} : ${name}` + (st.done[t] & bit ? ', atteint.' : '.'));
    if (st.rest[t] && st.hand[t].length) l.push(`${me} vient de jouer une carte : à ce tour ou au prochain, seulement un contre.`);
  }
  $('#effects').innerHTML = l.map(t => `<li>${esc(t)}</li>`).join('');
}

// ── The reader plays ──
const HOLE = 'le trou à rouvrir', CLOSE = 'la case à fermer', AIM = 'la pièce adverse à viser', QUARTER = ['un premier quart à garder ouvert', 'le deuxième'];
const WORDS = {
  6: ['la case du premier pas'], 8: [CLOSE], 10: ['une première case à fermer', 'la deuxième'], 11: ['la pièce adverse à enfermer'], 12: [HOLE],
  14: ['le trou à déplacer', 'sa nouvelle place'], 15: ['un premier trou à rouvrir', 'le deuxième'], 16: ['la pièce adverse à échanger'],
  22: ['la pièce à protéger'], 23: ['la pièce à protéger'], 31: [CLOSE], 32: [HOLE], 33: [HOLE, CLOSE], 35: ['une première case à fermer', 'la deuxième'],
  36: ['une première case à fermer', 'la deuxième, à côté'], 37: [CLOSE], 38: [HOLE], 39: ['la pièce adverse à décaler', 'la case où elle va'], 41: [HOLE],
  44: [CLOSE], 45: ['la pièce adverse qui devra bouger'], 46: [HOLE], 48: [HOLE], 49: [CLOSE], 50: ['la pièce adverse à enfermer'], 51: ['le trou à déplacer', 'sa nouvelle place'],
  53: [HOLE], 78: [AIM], 79: [AIM], 80: [AIM], 81: [AIM], 89: QUARTER, 90: QUARTER, 91: QUARTER, 92: QUARTER,
  98: ['', 'la case à fermer, à côté d’une pièce adverse'], 112: ['la pièce adverse à repousser'], 113: ['la pièce adverse à repousser'], 115: ['la pièce autour de laquelle tout se rouvre'],
};
const EITHER = new Set([10, 15, 35, 36, 89, 90, 91, 92]);      // two squares chosen in any order
const GIVEN = new Set([97, 99, 100]);                          // the squares follow from the opponent's card
const FIELD = { a: 0, b: 1, x: 2, y: 3 };
const quarter = q => ((q & 7) > 3 ? 4 : 0) + (q > 31 ? 32 : 0);
const isQuarter = id => id >= 89 && id <= 92;

function mode() {
  $('#mode-example').setAttribute('aria-pressed', !own);
  $('#mode-own').setAttribute('aria-pressed', own);
  $('#example-controls').hidden = own;
  $('#own-controls').hidden = !own;
}
function takeOver() {
  example(scene.own || 0);
  own = true;
  mode(); turn();
}
function turn(wanted) {                        // the side to move chooses a card, or none
  const st = game.state();
  sel = null;
  board.mark(); board.ask();
  $('#undo').disabled = !st.undo || st.undo <= startUndo();
  const pick = $('#hand');
  pick.innerHTML = '';
  if (st.over) { $('#say').textContent = 'La partie est finie.'; return; }
  const keys = game.playable();
  const plainMove = game.actions(0, 0), passOnly = plainMove.length === 1 && plainMove[0][0] < 0;
  const mine = keys.find(k => k >> 8 === card.id && !st.side);
  let key = wanted ?? mine ?? keys.find(k => k) ?? 0;
  if (!keys.includes(key)) key = 0;
  const add = (k, text, off) => {
    const b = document.createElement('button');
    b.textContent = text; b.disabled = !!off; b.setAttribute('aria-pressed', k === key && !off);
    if (off) b.title = 'Pas jouable à ce tour';
    b.addEventListener('click', () => turn(k));
    pick.appendChild(b);
  };
  add(0, passOnly ? 'Passer' : 'Sans carte');
  for (const k of keys) if (k) add(k, (k >> 8 === 93 || k >> 8 === 94 ? 'Joker = ' + BY_ID[k & 255].name : label(k >> 8)));
  for (const c of st.hand[st.side]) if (!keys.some(k => k >> 8 === c)) add(-1, label(c), true);
  begin(key);
}
const startUndo = () => steps.slice(0, scene.own || 0).filter(s => !s.want.look).length;

function begin(key) {
  const id = key >> 8, copy = key & 255, st = game.state(), who = SIDE[st.side];
  sel = { key, id, rule: copy || id, st, who, picked: [], between: null, slid: false, chosen: {} };
  if (id && !copy && game.bySquare(id)) { game.pickStart(id); squares(); return; }
  sel.list = game.actions(id, copy).map((v, i) => [...v, i]);
  sel.first = sel.list;
  if (sel.list[0][5]) { confirm('Cette carte va être arrêtée par un Blindage.', 'Jouer ' + BY_ID[id].name); return; }
  sel.lazy = !!sel.list[0][6];
  sel.order = sel.lazy ? ['x', 'y'] : sel.rule === 6 ? ['a', 'x', 'b'] : ['a', 'b', 'x', 'y'];
  ask();
}
function confirm(text, button, then = () => finish(sel.list[0])) {
  $('#say').textContent = `${sel.who} : ${text}`;
  const b = document.createElement('button');
  b.className = 'primary go'; b.textContent = button;
  b.addEventListener('click', () => { b.remove(); then(); });
  $('#hand').appendChild(b);
}
// The next decision of an action: a field of `sel.list` on which the actions left differ.
function ask() {
  const { rule, order, list, chosen } = sel;
  while (order.length) {
    const f = order[0], col = FIELD[f], pair = EITHER.has(rule) && (f === 'x' || f === 'y');
    let can = pair && f === 'x' ? [...new Set(list.flatMap(v => [v[2], v[3]]))]
            : pair ? [...new Set(list.map(v => v[2] === chosen.x ? v[3] : v[2]))]
            : [...new Set(list.map(v => v[col]))];
    const single = can.length === 1 && (f === 'x' || f === 'y') && (!sel.lazy || GIVEN.has(rule) || (rule === 98 && f === 'x')) && rule !== 44 && rule !== 46;
    if (can.every(v => v < 0) || single) { order.shift(); continue; }
    const words = f === 'a' ? (sel.st.swap[sel.st.side] || rule === 95 || rule === 96 ? 'la pièce adverse à faire glisser' : 'la pièce à déplacer')
                : f === 'b' ? 'la case d’arrivée' : (WORDS[rule] || ['une case', 'une case'])[f === 'x' ? 0 : 1];
    $('#say').textContent = `${sel.who} : choisissez ${words}.`;
    const lit = isQuarter(rule) && (f === 'x' || f === 'y') ? [...Array(64).keys()].filter(q => can.includes(quarter(q))) : can;
    // the piece can still be changed while its arrival is asked for
    const others = (f === 'b' || (rule === 6 && f === 'x')) && !sel.slid ? [...new Set(sel.first.map(v => v[0]))].filter(q => q !== chosen.a) : [];
    marks(f === 'b' ? can : []);
    board.ask(lit, others, q => {
      if (!lit.includes(q)) { sel.list = sel.first; sel.chosen = {}; sel.order = sel.lazyDone ? ['a', 'b'] : rule === 6 ? ['a', 'x', 'b'] : ['a', 'b', 'x', 'y']; choose('a', q); return; }
      choose(f, lit === can ? q : quarter(q));
    });
    return;
  }
  if (sel.lazy && chosen.x === undefined && chosen.y === undefined && !sel.agreed) {     // nothing to choose in the effect
    confirm('l’effet d’abord, puis une glissade.', 'Jouer ' + BY_ID[sel.id].name, () => { sel.agreed = true; ask(); });
    return;
  }
  if (sel.lazy) {                              // the effect is chosen: now its slides
    const mine = ++run;
    sel.lazy = false; sel.lazyDone = true;
    sel.list = game.effect(list[0][7]).map((v, i) => [...v, i]);
    sel.first = sel.list; sel.between = game.between(); sel.chosen = {}; sel.order = ['a', 'b'];
    board.mark(); board.ask();
    board.show(sel.between).then(() => { if (mine === run) ask(); });
    return;
  }
  if (list[0][0] < 0 && list[0][2] < 0) {
    confirm(sel.id ? 'cette carte se joue sans bouger de pièce.' : 'aucun coup possible.', sel.id ? 'Jouer ' + BY_ID[sel.id].name : 'Passer');
    return;
  }
  finish(list[0]);
}
function marks(dots) {
  const c = sel.chosen;
  const q = [sel.slid ? -1 : c.a, isQuarter(sel.rule) ? -1 : c.x].filter(v => v >= 0);
  board.mark(q, dots);
}
function choose(f, v) {
  const { rule, list, chosen } = sel, pair = EITHER.has(rule) && (f === 'x' || f === 'y');
  chosen[f] = v;
  sel.list = list.filter(u => pair ? u[2] === v || u[3] === v : u[FIELD[f]] === v);
  sel.order = sel.order.slice(sel.order.indexOf(f) + 1);
  // the slide comes first and something is left to choose: show it at once
  if (f === 'b' && sel.order.length && new Set(sel.list.map(u => u[2] + ',' + u[3])).size > 1) {
    const mine = ++run, st = sel.st, { a, b } = chosen;
    sel.slid = true;
    const mid = { pc: st.pc.map(p => p.map(q => q === a ? b : q)), holes: [...st.holes, a] };
    board.mark(); board.ask();
    board.show(mid, [a, b]).then(() => { if (mine === run) ask(); });
    return;
  }
  ask();
}
// Targets, Forbidden zone: two or three squares in any order. Abnegation: a piece, then one square given, one taken…
function squares() {
  const need = game.squaresNeeded(sel.id), p = sel.picked;
  const go = () => {
    sel.list = game.pickActions().map((v, i) => [...v, i]);
    sel.first = sel.list; sel.lazyDone = true; sel.order = ['a', 'b']; sel.chosen = {};
    if (!need) sel.between = game.between();
    ask();
  };
  $('#hand').querySelectorAll('.go').forEach(b => b.remove());
  if (need) {
    if (p.length === need) { [...p].sort((x, y) => x - y).forEach(q => game.pick(q)); go(); return; }
    $('#say').textContent = `${sel.who} : choisissez ${sel.id === 77 ? 'une case à viser' : 'une case à interdire'} (${p.length + 1} sur ${need}).`;
    board.mark(p);
    board.ask(game.reachable(sel.id).filter(q => !p.includes(q)), p, q => { p.includes(q) ? p.splice(p.indexOf(q), 1) : p.push(q); squares(); });
    return;
  }
  const can = game.pickNext(), n = p.length;
  const view = { pc: sel.st.pc, holes: sel.st.holes.filter(q => !p.slice(1).includes(q)).concat(p.slice(1).filter(q => !sel.st.holes.includes(q))) };
  board.show(view); board.mark(p.slice(0, 1));
  if (!can.length) { go(); return; }
  $('#say').textContent = `${sel.who} : choisissez ` + (!n ? 'la pièce qui donne ses cases.' : n % 2 ? 'une case à fermer autour d’elle' + (n > 1 ? ', ou arrêtez-vous là.' : '.') : 'un trou à rouvrir en échange.');
  if (can.includes(64)) {
    const b = document.createElement('button');
    b.className = 'primary go'; b.textContent = 'S’arrêter là';
    b.addEventListener('click', () => { game.pick(64); b.remove(); go(); });
    $('#hand').appendChild(b);
  }
  board.ask(can.filter(q => q < 64), [], q => { p.push(q); game.pick(q); squares(); });
}
async function finish(v) {
  const mine = ++run, { st, rule, slid, between, lazyDone } = sel;
  game.play(v[7]);
  sel = null;
  $('#hand').querySelectorAll('button').forEach(b => { b.disabled = true; });
  $('#undo').disabled = false;
  await act(lazyDone && between ? { ...st, ...between } : st, { action: v, between: null }, rule, mine, slid);
  if (mine === run) turn();
}

// ── Buttons, keyboard, address ──
$('#next').addEventListener('click', next);
$('#back').addEventListener('click', () => example(at - 1));
$('#restart').addEventListener('click', () => own ? takeOver() : example(0));
$('#mode-example').addEventListener('click', () => example(0));
$('#mode-own').addEventListener('click', takeOver);
$('#undo').addEventListener('click', () => {
  run++; game.undo();
  const st = game.state();
  board.show(st, null, false); board.drawTrail(null); board.decorate(st); status(st); turn();
});
const go = d => { const v = visible(), i = v.indexOf(card); const c = v[(i + d + v.length) % v.length]; if (c) location.hash = 'carte-' + c.id; };
$('#previous-card').addEventListener('click', () => go(-1));
$('#next-card').addEventListener('click', () => go(1));
$('#close').addEventListener('click', () => { document.body.classList.remove('panel-open'); history.replaceState(null, '', location.pathname + location.search); });
addEventListener('keydown', e => {
  if (e.target.closest('input') || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'ArrowRight') go(1);
  else if (e.key === 'ArrowLeft') go(-1);
  else if (e.key === 'Escape') $('#close').click();
});
const fromHash = () => +(location.hash.match(/^#carte-(\d+)$/) || [])[1];
addEventListener('hashchange', () => {
  const id = fromHash();
  if (!BY_ID[id]) return;
  open(id);
  gallery.querySelector(`[data-id="${id}"]`).scrollIntoView({ block: 'nearest' });
});
DeckEngine().then(m => {
  game = new Game(m);
  board = new Board($('#board'));
  const id = fromHash();
  open(BY_ID[id] ? id : 11);
  if (!BY_ID[id]) document.body.classList.remove('panel-open');
});
