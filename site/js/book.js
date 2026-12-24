// The interactive additions to the book. The pages of the book are made by book/web_pages.py;
// an addition is placed here, next to the figure, the table or the listing that has the given id.
import { Yolah, FREE, BLACK, WHITE, HOLE, name, square, BOOK_GAME } from './yolah.js';
import { Board } from './boards.js';
import { t, points } from './lang.js';
import { showLines } from './lines.js';
import { processor } from './cpu.js';

const node = (tag, parent, text = '', cls = '') => {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  parent?.append(e);
  return e;
};
const binary = b => b.toString(2).padStart(64, '0');
const svg = (tag, attrs, parent) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent?.append(e);
  return e;
};
// A five-pointed star in the middle of a square (10 × 10).
const STAR = [...Array(10).keys()].map(i => {
  const r = i % 2 ? 1.25 : 3, a = Math.PI * (i / 5 - .5);
  return `${(5 + r * Math.cos(a)).toFixed(2)},${(5.2 + r * Math.sin(a)).toFixed(2)}`;
}).join(' ');
const star = (g, cls = '') => svg('polygon', { points: STAR, class: 'star ' + cls }, g);
// The number of its bit in the corner of each square; light on a hole or a black piece.
function bitNumbers(board, cells) {
  board.cells.forEach((g, sq) => svg('text', { x: .7, y: 2.7, class: 'bit' + (cells[sq] === HOLE || cells[sq] === BLACK ? ' light-bit' : '') }, g).textContent = sq);
}
// `a`b`c`: b in code.
function rich(parent, text) {
  text.split('`').forEach((x, i) => { if (x) i % 2 ? node('code', parent, x) : parent.append(x); });
  return parent;
}

// The line `line` (from 1) of a listing is the current one; `text` is marked in it, even across the spans of the colours.
function showLine(code, line, text) {
  code.querySelectorAll('mark').forEach(m => m.replaceWith(...m.childNodes));
  code.normalize();
  const lines = code.querySelectorAll('.l');
  lines.forEach((l, i) => l.classList.toggle('cur', i + 1 === line));
  const at = text ? lines[line - 1].textContent.indexOf(text) : -1;
  if (at < 0) return;
  let pos = 0;
  const walker = document.createTreeWalker(lines[line - 1], NodeFilter.SHOW_TEXT), nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const n of nodes) {
    const from = Math.max(at - pos, 0), to = Math.min(at + text.length - pos, n.length);
    pos += n.length;
    if (from >= to) continue;
    const range = document.createRange();
    range.setStart(n, from); range.setEnd(n, to);
    range.surroundContents(document.createElement('mark'));
  }
}
// A move: an orange arrow, as in the figures of the book.
function arrow(board, from, to) {
  const at = sq => [10 * (sq & 7) + 5, 75 - 10 * (sq >> 3)];
  const [x1, y1] = at(from), [x2, y2] = at(to), d = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / d, uy = (y2 - y1) / d;
  const g = svg('g', { class: 'last-move' }, board.svg);
  const hx = x2 - 3 * ux, hy = y2 - 3 * uy;   // the base of the head
  svg('line', { x1: x1 - ux, y1: y1 - uy, x2: hx, y2: hy }, g);
  svg('polygon', { points: `${x2},${y2} ${hx - 1.6 * uy},${hy + 1.6 * ux} ${hx + 1.6 * uy},${hy - 1.6 * ux}` }, g);
}
// The buttons and the keys that go from step to step; `draw` shows the step `steps.at`.
// In the elements `own`, the arrows have another use. With `period` (ms), a button goes through the steps by itself.
function stepper(box, count, own, draw, period = 0) {
  const bar = node('div', box, '', 'board-bar steps');
  const button = (text, label, to) => {
    const b = node('button', bar, text);
    b.type = 'button'; b.onclick = () => { steps.stop(); steps.go(to()); };
    b.setAttribute('aria-label', label);
    return b;
  };
  const steps = {
    at: 0, count, bar,
    go(n) {
      if (n < 0 || n >= steps.count) return;
      steps.at = n;
      first.disabled = back.disabled = n === 0;
      next.disabled = last.disabled = n === steps.count - 1;
      draw();
    },
    stop() { clearInterval(timer); timer = 0; if (run) run.textContent = t('Play', 'Lecture'); },
  };
  let timer = 0, run = null;
  const first = button('|◀', t('Beginning', 'Début'), () => 0);
  const back = button('◀', t('Previous step', 'Étape précédente'), () => steps.at - 1);
  if (period) {
    run = node('button', bar, t('Play', 'Lecture'), 'play');
    run.type = 'button';
    run.onclick = () => {
      if (timer) return steps.stop();
      if (steps.at === steps.count - 1) steps.go(0);
      timer = setInterval(() => { steps.go(steps.at + 1); if (steps.at === steps.count - 1) steps.stop(); }, period);
      run.textContent = 'Pause';
    };
  }
  const next = button('▶', t('Next step', 'Étape suivante'), () => steps.at + 1);
  const last = button('▶|', t('Last step', 'Dernière étape'), () => steps.count - 1);
  box.addEventListener('keydown', e => {
    const n = { ArrowLeft: steps.at - 1, ArrowRight: steps.at + 1, Home: 0, End: steps.count - 1 }[e.key];
    if (n === undefined || e.target.closest(own)) return;
    e.preventDefault();
    steps.stop();
    steps.go(n);
  });
  return steps;
}

// Section 1.1.3: the example game, move by move, with the figure of the book for each move.
function replay(box) {
  node('p', box, t('The game of Figures 1.7 to 1.9, move by move: the buttons, the slider or the arrow keys.', 'La partie des figures 1.7 à 1.9, coup par coup\u00a0: avec les boutons, le curseur ou les flèches du clavier.'));
  const view = node('div', box, '', 'replay');
  const board = new Board(view);
  view.tabIndex = 0;   // the arrow keys, once the board is clicked
  view.setAttribute('aria-label', t('Example game: the arrow keys go from move to move', 'Partie d\u2019exemple\u00a0: les flèches vont de coup en coup'));
  view.onclick = () => view.focus();
  const slider = node('input', box, '', 'moves');
  Object.assign(slider, { type: 'range', min: 0, max: BOOK_GAME.length, value: 0 });
  slider.setAttribute('aria-label', t('Move', 'Coup'));
  slider.oninput = () => { const n = Number(slider.value); stop(); go(n); };
  const bar = node('div', box, '', 'board-bar steps');
  const button = (text, label, f) => {
    const b = node('button', bar, text);
    b.type = 'button'; b.onclick = f;
    if (label) b.setAttribute('aria-label', label);
    return b;
  };
  const first = button('|◀', t('Initial position', 'Position initiale'), () => { stop(); go(0); });
  const back = button('◀', t('Previous move', 'Coup précédent'), () => { stop(); go(ply - 1); });
  const run = button('', '', () => {
    if (timer) return stop();
    if (ply === BOOK_GAME.length) go(0);
    const step = () => { go(ply + 1, true); if (ply === BOOK_GAME.length) stop(); };
    timer = setInterval(step, 1000);
    step();
  });
  run.classList.add('play');
  const next = button('▶', t('Next move', 'Coup suivant'), () => { stop(); go(ply + 1, true); });
  const last = button('▶|', t('Last move', 'Dernier coup'), () => { stop(); go(BOOK_GAME.length); });
  const status = node('p', box, '', 'status replay-status');
  status.setAttribute('role', 'status');
  let ply = 0, y = new Yolah(), timer = 0;
  function stop() { clearInterval(timer); timer = 0; draw(); }
  // the position after `n` moves; `slide`: the last piece moves to its square
  function go(n, slide = false) {
    if (n < 0 || n > BOOK_GAME.length) return;
    y = new Yolah();
    for (const [from, to] of BOOK_GAME.slice(0, n)) y.play(from, to);
    ply = n;
    draw();
    if (slide && n) board.slide(...BOOK_GAME[n - 1]);
  }
  function draw() {
    board.svg.querySelectorAll('.over, .last-move').forEach(g => g.remove());   // the slide and the arrow of a move already passed
    board.draw(y);
    if (ply) arrow(board, ...BOOK_GAME[ply - 1]);
    slider.value = ply;
    first.disabled = back.disabled = ply === 0;
    next.disabled = last.disabled = ply === BOOK_GAME.length;
    run.textContent = timer ? 'Pause' : t('Play', 'Lecture');
    // the figure of the book for this position: "1.7k"
    const sub = document.getElementById(ply ? `fig-game_example_move${ply}` : 'fig-game_example_init');
    const number = sub?.parentElement.querySelector(':scope > figcaption .n')?.textContent.match(/\d+\.\d+/)?.[0];
    const letter = sub?.querySelector('figcaption')?.textContent.match(/^\((\w)\)/)?.[1];
    // two lines of fixed place: the move, then the score and the figure
    const move = node('span'), score = node('span');
    if (ply) {
      const [from, to] = BOOK_GAME[ply - 1];
      const side = sub?.querySelector('figcaption')?.textContent.match(/\((?:\w)\) .*\((.*)\)/)?.[1];
      move.textContent = `${t('Move', 'Coup')} ${ply}${side ? ` (${side})` : ''}${t(':', '\u00a0:')} ${name(from)}:${name(to)}` +
        (ply === BOOK_GAME.length ? t('. White wins.', '. Les Blancs gagnent.') : '');
    } else move.textContent = t('Initial position', 'Position initiale');
    score.textContent = points(y.score[BLACK], y.score[WHITE]);
    if (number && letter) {
      score.append(' · ', t('Figure ', 'figure '));
      node('a', score, number + letter).href = '#' + sub.id;
    }
    status.replaceChildren(move, score);
  }
  box.addEventListener('keydown', e => {
    if (e.target === slider) return;   // the slider has its own keys
    const n = { ArrowLeft: ply - 1, ArrowRight: ply + 1, Home: 0, End: BOOK_GAME.length }[e.key];
    if (n === undefined || n < 0 || n > BOOK_GAME.length) return;
    e.preventDefault();
    stop();
    go(n, e.key === 'ArrowRight');
  });
  draw();
}

// Section 2.1: a board and its 64 bits. Each click on a square or on a bit changes both.
function bitboards(box) {
  const sets = [   // the position of figure 2.1
    { kind: BLACK, label: t('Black pieces', 'Pièces noires'), start: 0b00000010_10000000_00000001_00000000_00100000_00000000_00000000_00000000n },
    { kind: WHITE, label: t('White pieces', 'Pièces blanches'), start: 0b00000000_00100000_00000100_00000000_00000000_00000000_00101000_00000000n },
    { kind: HOLE, label: t('Holes', 'Trous'), start: 0b10010001_00000000_00111000_11111000_01011000_00100001_00000011_11000001n },
  ];
  for (const s of sets) s.bits = s.start;
  let set = sets[0], last = -1;

  node('p', box, t('Click a square, or a bit, to change it. Bit 0 (a1) is the last one of the number: each line is read from h to a.',
    'Cliquez sur une case, ou sur un bit, pour changer sa valeur. Le bit 0 (a1) est le dernier du nombre\u00a0: chaque ligne se lit de h à a.'));
  const choices = node('div', box, '', 'board-bar');
  for (const s of sets) {
    s.button = node('button', choices, s.label);
    s.button.onclick = () => { set = s; last = -1; draw(); };
  }
  const pair = node('div', box, '', 'pair');
  const board = new Board(node('div', pair, '', 'side'), flip);

  // The number, eight bits a line: line 8 of the board is its beginning, and file a is on the right.
  const table = node('table', node('div', pair, '', 'side'), '', 'bits');
  const head = node('tr', node('thead', table));
  node('td', head);
  for (const f of 'hgfedcba') node('th', head, f).scope = 'col';
  const body = node('tbody', table), cells = [];
  for (let rank = 7; rank >= 0; rank--) {
    const row = node('tr', body);
    node('th', row, String(rank + 1)).scope = 'row';
    for (let file = 7; file >= 0; file--) {
      const sq = 8 * rank + file;
      cells[sq] = node('td', row);
      cells[sq].onclick = () => flip(sq);   // with the keyboard: the board
    }
  }
  const status = node('p', box, '', 'status');
  status.setAttribute('role', 'status');
  const value = node('dl', box);
  const line = label => { node('dt', value, label); return node('code', node('dd', value)); };
  const lines = { bin: line(t('Binary', 'Binaire')), hex: line(t('Hexadecimal', 'Hexadécimal')), dec: line(t('Decimal', 'Décimal')) };
  const end = node('div', box, '', 'board-bar');
  node('button', end, t('Empty the board', 'Vider le plateau')).onclick = () => { set.bits = 0n; last = -1; draw(); };
  node('button', end, t('Back to figure 2.1', 'Revenir à la figure 2.1')).onclick = () => { set.bits = set.start; last = -1; draw(); };

  function flip(sq) {
    set.bits ^= 1n << BigInt(sq);
    last = sq;
    draw();
  }
  function draw() {
    const bits = [...binary(set.bits)].reverse();   // bits[0]: bit 0, square a1
    board.draw({ cells: bits.map(b => b === '1' ? set.kind : FREE), reach: () => [] }, last);
    board.cells.forEach((g, sq) => {
      const n = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      const stone = bits[sq] === '1' && set.kind !== HOLE;   // its number is written on the piece
      n.setAttribute('x', stone ? 5 : .7); n.setAttribute('y', stone ? 5.9 : 2.7);
      n.setAttribute('class', 'bit' + (stone ? ' middle' : '') + (bits[sq] === '1' && set.kind !== WHITE ? ' light-bit' : ''));
      n.textContent = sq;
      g.append(n);
      g.setAttribute('aria-label', `${name(sq)}, bit ${sq}${t(':', ' :')} ${bits[sq]}`);
      cells[sq].textContent = bits[sq];
      cells[sq].className = (bits[sq] === '1' ? 'one' : '') + (sq === last ? ' last' : '');
    });
    for (const s of sets) s.button.setAttribute('aria-pressed', s === set);
    const count = bits.filter(b => b === '1').length;
    status.textContent = last < 0 ? t(`${count} ${count === 1 ? 'bit' : 'bits'} set to 1.`, `${count} ${count > 1 ? 'bits' : 'bit'} à 1.`)
      : t(`Square ${name(last)}: bit ${last} is now ${bits[last]}.`, `Case ${name(last)}\u00a0: le bit ${last} vaut maintenant ${bits[last]}.`);
    lines.bin.replaceChildren('0b', ...binary(set.bits).match(/.{8}/g).flatMap((b, i) => i ? ["'", document.createElement('wbr'), b] : [b]));
    lines.hex.textContent = '0x' + set.bits.toString(16).padStart(16, '0');
    lines.dec.textContent = set.bits.toLocaleString(document.documentElement.lang);
  }
  draw();
}

// Section 2.2: shift<D>(players) on a board, with or without the masks FileABB and FileHBB.
const FULL = (1n << 64n) - 1n, FileABB = 0x0101010101010101n, FileHBB = FileABB << 7n;
const TABLE_2_9 = Array(64).fill(FREE);   // the board of table 2.9
for (const sq of [63, 49, 29, 0]) TABLE_2_9[sq] = BLACK;
for (const sq of [56, 36, 11, 7]) TABLE_2_9[sq] = WHITE;
for (const sq of [35, 27, 28]) TABLE_2_9[sq] = HOLE;
// [name, step on the board (file, rank), the mask, the code of listing 4]
const DIRS = [
  ['NORTH_WEST', -1, 1, 'FileABB', '<< NORTH_WEST'], ['NORTH', 0, 1, '', '<< NORTH'], ['NORTH_EAST', 1, 1, 'FileHBB', '<< NORTH_EAST'],
  ['WEST', -1, 0, 'FileABB', '>> -WEST'], null, ['EAST', 1, 0, 'FileHBB', '<< EAST'],
  ['SOUTH_WEST', -1, -1, 'FileABB', '>> -SOUTH_WEST'], ['SOUTH', 0, -1, '', '>> -SOUTH'], ['SOUTH_EAST', 1, -1, 'FileHBB', '>> -SOUTH_EAST'],
].map(d => d && { name: d[0], df: d[1], dr: d[2], mask: d[3], op: d[4], step: BigInt(8 * d[2] + d[1]) });
const BY_NAME = Object.fromEntries(DIRS.filter(Boolean).map(d => [d.name, d]));
const maskOf = (d, on = true) => on && d.mask ? (d.mask === 'FileABB' ? FileABB : FileHBB) : 0n;
const shift = (b, d, on = true) => {
  const x = b & ~maskOf(d, on);
  return d.step > 0 ? (x << d.step) & FULL : x >> -d.step;
};
const bitsOf = (cells, kinds) => cells.reduce((b, c, sq) => kinds.includes(c) ? b | 1n << BigInt(sq) : b, 0n);
const squares = b => [...Array(64).keys()].filter(sq => (b >> BigInt(sq)) & 1n);
// One line of a <dl>: the name of a bitboard, then its 64 bits; the bit `marked` stands out.
function bitLine(dl, label, b, cls = '', marked = -1) {
  const dt = node('dt', dl, '', cls);
  node('code', dt, label);
  const dd = node('dd', dl, '', cls);
  const c = node('code', dd);
  c.append('0b', ...binary(b).match(/.{8}/g).flatMap((x, i) => i ? ["'", document.createElement('wbr'), x] : [x]));
  if (marked < 0) return;
  const at = 63 - marked, range = document.createRange();
  const byte = [...c.childNodes].filter(n => n.length === 8)[at >> 3];
  range.setStart(byte, at & 7); range.setEnd(byte, (at & 7) + 1);
  const m = document.createElement('mark');
  m.className = 'chosen';
  range.surroundContents(m);
}
// The squares of the board where the position can be changed: free, black, white, hole, free...
function editable(host, cells, changed) {
  const board = new Board(host, sq => { cells[sq] = (cells[sq] + 1) % 4; changed(sq); });
  return board;
}

function shifts(box) {
  let cells = [...TABLE_2_9], dir = BY_NAME.EAST, masks = true, last = -1;

  node('p', box, t('Click a square to put a black piece, a white piece or a hole on it, or to empty it. Then choose a direction: the stars of the second board show shift<D>(players), where players = black | white.',
    'Cliquez sur une case pour y mettre une pièce noire, une pièce blanche ou un trou, ou pour la vider. Choisissez ensuite une direction\u00a0: les étoiles du second plateau montrent shift<D>(players), où players = black | white.'));
  const bar = node('div', box, '', 'shift-bar');
  const compass = node('div', bar, '', 'compass');
  compass.setAttribute('role', 'group');
  compass.setAttribute('aria-label', 'Direction');
  for (const d of DIRS) {
    if (!d) { node('span', compass); continue; }
    d.button = node('button', compass, d.name);
    d.button.type = 'button';
    d.button.onclick = () => { dir = d; draw(); };
  }
  const label = node('label', bar, '', 'masks');
  const check = node('input', label);
  check.type = 'checkbox'; check.checked = true;
  check.onchange = () => { masks = check.checked; draw(); };
  label.append(t(' With the masks FileABB and FileHBB', ' Avec les masques FileABB et FileHBB'));

  const pair = node('div', box, '', 'pair');
  const left = node('figure', pair, '', 'side'), right = node('figure', pair, '', 'side');
  const board = editable(left, cells, sq => { last = sq; draw(); });
  node('figcaption', left, 'players = black | white');
  const after = new Board(right);
  const caption = node('figcaption', right);
  const status = node('p', box, '', 'status');
  status.setAttribute('role', 'status');
  const value = node('dl', box, '', 'stack');
  const end = node('div', box, '', 'board-bar');
  node('button', end, t('Empty the board', 'Vider le plateau')).onclick = () => { cells.fill(FREE); last = -1; draw(); };
  node('button', end, t('Back to Table 2.9', 'Revenir à la table 2.9')).onclick = () => { cells.splice(0, 64, ...TABLE_2_9); last = -1; draw(); };

  function draw() {
    const players = bitsOf(cells, [BLACK, WHITE]);
    const result = shift(players, dir, masks);
    const wrong = result & ~shift(players, dir);   // where the masks would have kept nothing
    // the pieces whose square in direction D is off the board
    const gone = [], wrapped = [];
    for (const sq of squares(players)) {
      const f = (sq & 7) + dir.df, r = (sq >> 3) + dir.dr;
      if (r < 0 || r > 7) gone.push(name(sq));
      else if (f < 0 || f > 7) {
        const to = sq + Number(dir.step);   // without the mask, the bit goes to the other edge, if it is still in the 64 bits
        if (masks || to < 0 || to > 63) gone.push(name(sq)); else wrapped.push([name(sq), name(to)]);
      }
    }
    board.draw({ cells, reach: () => [] }, last);
    after.draw({ cells: Array(64).fill(FREE), reach: () => [] });
    bitNumbers(after, []);
    for (const sq of squares(result)) {
      const bad = (wrong >> BigInt(sq)) & 1n;
      const from = cells[sq - Number(dir.step)];   // the piece whose bit has come here
      star(after.cells[sq], bad ? 'wrong' : from === BLACK ? 'black-star' : 'white-star');
      after.cells[sq].setAttribute('aria-label', `${name(sq)}, bit ${sq}, ${bad ? t('wrong square', 'case incorrecte') : t('star', 'étoile')}`);
    }
    for (const d of DIRS) d?.button.setAttribute('aria-pressed', d === dir);
    caption.textContent = `shift<${dir.name}>(players)`;

    const parts = [];
    if (gone.length) parts.push(t(`No longer on the board: ${gone.join(', ')}.`, `Ne ${gone.length > 1 ? 'sont' : 'est'} plus sur le plateau\u00a0: ${gone.join(', ')}.`));
    for (const [from, to] of wrapped) parts.push(t(`Without the mask, the piece on ${from} ends up on ${to} (red star).`, `Sans le masque, la pièce en ${from} se retrouve en ${to} (étoile rouge).`));
    status.textContent = parts.join(' ') || t('Every piece has a square in this direction.', 'Chaque pièce a une case dans cette direction.');

    value.replaceChildren();
    bitLine(value, 'players', players);
    const m = masks && dir.mask;
    if (m) bitLine(value, `~${dir.mask}`, ~maskOf(dir) & FULL);
    bitLine(value, m ? `(players & ~${dir.mask}) ${dir.op}` : `players ${dir.op}`, result);
  }
  draw();
}

// Section 2.2: the code of game_over() run step by step, next to the board of the bitboard it computes.
function gameOver(box) {
  box.classList.add('wide');   // the code and the board side by side
  const cells = [...TABLE_2_9];
  const AROUND = ['NORTH', 'SOUTH', 'EAST', 'WEST', 'NORTH_EAST', 'NORTH_WEST', 'SOUTH_EAST', 'SOUTH_WEST'];
  // [line of listing 6, what is marked in the line, the sentence of the book]
  const STEPS = [
    [1, '', t('The starting position. Each step runs a part of the code.', 'La position de départ. Chaque étape exécute une partie du code.')],
    [2, '', t('On line 2, we retrieve in `possible` the bitboard with bits set at free positions.', 'À la ligne 2, on récupère dans `possible` le bitboard où il y a des 1 dans les positions libres.')],
    [3, '', t('On line 3, we create the `players` bitboard with bits set at positions occupied by either player.', 'À la ligne 3, on crée le bitboard `players` qui contient des 1 dans les positions occupées par l\u2019un des joueurs.')],
    ...AROUND.map((d, i) => [[4, 5, 5, 6, 6, 7, 7, 8][i], `shift<${d}>(players)`,
      t('Lines 4 to 8 create the `around_players` bitboard with bits set at positions around each player\u2019s pieces.', 'Les lignes 4 à 8 permettent de créer le bitboard `around_players` qui contient des 1 aux positions autour de chacune des pièces des joueurs.')]),
    [9, '', t('Finally, on line 9, we test whether no free position exists adjacent to either player.', 'Enfin, à la ligne 9, on teste s\u2019il n\u2019existe aucune position libre à côté d\u2019un des joueurs.')],
  ];

  node('p', box, t('Run the code of Listing 6 step by step; the board shows the bitboard just computed, with the number of each bit. Click a square to change the position.',
    'Exécutez le code du listing 6 pas à pas\u00a0; le plateau montre le bitboard qui vient d\u2019être calculé, avec le numéro de chaque bit. Cliquez sur une case pour changer la position.'));
  const pair = node('div', box, '', 'pair code-pair');
  const code = document.getElementById('lst-game_over').querySelector('pre').cloneNode(true);
  code.removeAttribute('id');
  node('div', pair, '', 'side code-side').append(code);
  const right = node('figure', pair, '', 'side');
  const board = editable(right, cells, () => draw());
  const caption = node('figcaption', right);
  const steps = stepper(box, STEPS.length, 'svg', () => draw());
  const status = node('p', box, '', 'status code-status');
  status.setAttribute('role', 'status');
  const value = node('dl', box, '', 'stack');
  const end = node('div', box, '', 'board-bar');
  node('button', end, t('Empty the board', 'Vider le plateau')).onclick = () => { cells.fill(FREE); draw(); };
  node('button', end, t('Back to Table 2.9', 'Revenir à la table 2.9')).onclick = () => { cells.splice(0, 64, ...TABLE_2_9); draw(); };
  // every piece walled in by holes, free squares elsewhere: possible is not 0, but around_players & possible is
  node('button', end, t('Pieces walled in', 'Pièces enfermées')).onclick = () => {
    cells.fill(FREE);
    for (const sq of ['a1', 'b1', 'a2', 'b2']) cells[square(sq)] = BLACK;
    for (const sq of ['g7', 'h7', 'g8', 'h8']) cells[square(sq)] = WHITE;
    for (const sq of ['a3', 'b3', 'c3', 'c2', 'c1', 'f6', 'g6', 'h6', 'f7', 'f8']) cells[square(sq)] = HOLE;
    steps.go(STEPS.length - 1);
  };

  function draw() {
    const step = steps.at;
    const possible = ~bitsOf(cells, [HOLE]) & ~bitsOf(cells, [BLACK]) & ~bitsOf(cells, [WHITE]) & FULL;
    const players = bitsOf(cells, [BLACK, WHITE]);
    const terms = Math.min(Math.max(step - 2, 0), AROUND.length);   // the shifts already done
    const around = AROUND.slice(0, terms).reduce((r, d) => r | shift(players, BY_NAME[d]), 0n);
    const [line, part, sentence] = STEPS[step];
    // the bitboard just computed
    const shown = step === 0 ? null : step === 1 ? ['possible', possible] : step === 2 ? ['players', players]
      : step < STEPS.length - 1 ? ['around_players', around] : ['around_players & possible', around & possible];

    showLine(code, line, part);
    board.draw({ cells, reach: () => [] });
    bitNumbers(board, cells);
    if (shown) for (const sq of squares(shown[1])) star(board.cells[sq]);
    caption.textContent = shown ? shown[0] : 'black, white, holes';

    status.replaceChildren();
    rich(node('span', status), sentence);
    if (part) rich(node('span', status), t(`Added: \`${part}\`.`, `Ajouté\u00a0: \`${part}\`.`));
    if (step === STEPS.length - 1) {
      const over = (around & possible) === 0n;
      rich(node('span', status), over ? t('`around_players & possible` is 0: `game_over()` returns `true`.', '`around_players & possible` vaut 0\u00a0: `game_over()` renvoie `true`.')
        : t(`\`around_players & possible\` is not 0 (${squares(around & possible).length} stars): \`game_over()\` returns \`false\`.`,
            `\`around_players & possible\` ne vaut pas 0 (${squares(around & possible).length} étoiles)\u00a0: \`game_over()\` renvoie \`false\`.`));
    }
    // the four bitboards, always in their place; those not computed yet are greyed
    value.replaceChildren();
    const end = STEPS.length - 1;
    [['possible', possible, 1, 1], ['players', players, 2, 2], ['around_players', around, 3, end - 1], ['around_players & possible', around & possible, end, end]]
      .forEach(([label, b, from, to]) => bitLine(value, label, step >= from ? b : 0n, step < from ? 'todo' : step <= to ? 'cur' : ''));
  }
  steps.go(0);
}

// Section 2.3.1: Listing 7 with the MAGIC constant found for K = 7, run step by step for the bitboard whose bit is chosen on the board.
const MAGIC_7 = 0x65e4d4ee86638416n;
const POSITIONS_128 = [
  63, -1, 54, -1, 49, 55, 33, -1, 50, -1, -1, 56, 34, -1, 43, -1,
  51, -1, -1, 11, -1, -1, 57,  3, 39, 35, 14, -1, 44, 22, -1, -1,
  52, 31, -1, -1, -1, -1, 12, 20, -1, 18, -1, -1, 58, -1, -1,  4,
  60, 40,  0, 36, -1, 15, -1, -1, 45, -1, 27, 23,  6, -1, -1, -1,
  62, 53, 48, 32, -1, -1, -1, 42, -1, 10, -1,  2, 38, 13, 21, -1,
  30, -1, -1, 19, 17, -1, -1, -1, 59, -1, -1, -1, -1, 26,  5, -1,
  61, 47, -1, 41,  9,  1, 37, -1, 29, -1, 16, -1, -1, -1, 25, -1,
  46, -1,  8, -1, 28, -1, -1, 24, -1,  7, -1, -1, -1, -1, -1, -1];
function magic(box) {
  let bit = 3;
  const K = 7n;
  // [line of listing 7, what is marked in the line, the sentence]
  const STEPS = [
    [3, 'uint64_t bitboard', t('The key: a bitboard with one set bit. Click a bit to choose it.', 'La clé\u00a0: un bitboard avec un seul bit à 1. Cliquez sur un bit pour le choisir.')],
    [4, 'bitboard * MAGIC', t('We multiply the key by the `MAGIC` constant (modulo 2⁶⁴: the bits beyond bit 63 are lost).', 'On multiplie la clé par la constante `MAGIC` (modulo 2⁶⁴\u00a0: les bits au-delà du bit 63 sont perdus).')],
    [4, '>> (64 - K)', t('Then we right-shift to keep only the `K` most significant bits of the result.', 'Ensuite on décale vers la droite pour ne garder que les `K` bits de poids forts du résultat.')],
    [4, 'return', t('The index in decimal.', 'L\u2019index en décimal.')],
    [0, '', t('The `positions` array gives the position of the set bit.', 'Le tableau `positions` donne la position du bit à 1.')],
  ];

  rich(node('p', box), t('Listing 7 with the `MAGIC` constant and `K == 7` found by the program of Listing 8, run step by step as above, for the set bit you choose.',
    'Le listing 7 avec la constante `MAGIC` et `K == 7` trouvés par le programme du listing 8, exécuté pas à pas comme ci-dessus, pour le bit à 1 que vous choisissez.'));
  const pair = node('div', box, '', 'code-pair');
  const code = document.getElementById('lst-magic_perfect_hashing').querySelector('pre').cloneNode(true);
  code.removeAttribute('id');
  const lines = [...code.querySelectorAll('.l')];
  // the values of the execution of listing 8 in place of //... and 6
  const comment = lines[0].querySelector('.c1');
  if (comment) {
    const v = document.createElement('span'); v.className = 'mh'; v.textContent = '0x65e4d4ee86638416';
    const semi = document.createElement('span'); semi.className = 'p'; semi.textContent = ';';
    comment.replaceWith(v, semi);
  }
  const six = [...lines[1].querySelectorAll('.mi')].find(e => e.textContent === '6');
  if (six) six.textContent = '7';
  node('div', pair, '', 'side code-side').append(code);
  // the 64 bits of the value just computed, bit 63 first; a click chooses the set bit of the key
  const right = node('figure', box, '', 'bits64');
  const strip = node('div', right, '', 'strip');
  strip.setAttribute('role', 'group');
  strip.setAttribute('aria-label', t('The 64 bits', 'Les 64 bits'));
  const cells = [];
  for (let i = 63; i >= 0; i--) {
    const c = node('button', strip);
    c.type = 'button';
    node('span', c, '0', 'v');
    node('span', c, String(i), 'n');
    c.onclick = () => { bit = i; draw(); };
    cells[i] = c;
  }
  const caption = node('figcaption', right);
  const steps = stepper(box, STEPS.length, '.strip', () => draw());
  const status = node('p', box, '', 'status code-status');
  status.setAttribute('role', 'status');
  const chain = node('pre', box, '', 'code chain');
  const value = node('dl', box, '', 'stack');
  const table = node('div', box, '', 'positions');
  table.setAttribute('aria-label', 'positions[128]');
  const slots = POSITIONS_128.map((p, i) => {
    const c = node('span', table, String(p), p < 0 ? 'empty' : '');
    c.title = `positions[${i}] == ${p}`;
    return c;
  });

  // 64 bits, the K most significant marked
  function bits(dl, label, b, cls = '', top = false) {
    const dt = node('dt', dl, '', cls);
    node('code', dt, label);
    const c = node('code', node('dd', dl, '', cls));
    const s = binary(b);
    c.append('0b');
    s.match(/.{8}/g).forEach((x, i) => {
      if (i) c.append("'", document.createElement('wbr'));
      if (top && i === 0) { node('mark', c, x.slice(0, 7)); c.append(x.slice(7)); } else c.append(x);
    });
  }
  function draw() {
    const step = steps.at;
    const key = 1n << BigInt(bit);
    const product = key * MAGIC_7 & FULL;
    const index = product >> (64n - K);
    const found = POSITIONS_128[Number(index)];
    const [line, part, sentence] = STEPS[step];

    showLine(code, line, part);

    // the strip: the value of the step, the K most significant bits of the product marked
    const shown = step === 0 ? key : step === 1 ? product : step < 4 ? index : BigInt(found);   // the position itself, not the bitboard 1 << position
    cells.forEach((c, i) => {
      const on = (shown >> BigInt(i)) & 1n;
      c.firstChild.textContent = on ? '1' : '0';
      c.classList.toggle('on', !!on);
      c.classList.toggle('top', step === 1 && i >= 57);
      c.setAttribute('aria-label', `bit ${i}: ${on ? 1 : 0}`);
    });
    caption.textContent = ['bitboard', 'bitboard * MAGIC', 'bitboard * MAGIC >> (64 - K)', 'bitboard * MAGIC >> (64 - K)', `positions[${index}] == ${found}`][step];

    status.replaceChildren();
    rich(node('span', status), sentence);
    if (step === 1) rich(node('span', status), t(`The ${K} most significant bits are bits 57 to 63.`, `Les ${K} bits de poids forts sont les bits 57 à 63.`));
    if (step === 4) rich(node('span', status), t(`\`positions[${index}] == ${found}\`: the number ${found} (in binary above), the position of the set bit of the parameter.`, `\`positions[${index}] == ${found}\`\u00a0: le nombre ${found} (en binaire ci-dessus), la position du bit à 1 du paramètre.`));

    // the computation as in the book, one line more at each step
    const key_text = bit < 16 ? '0b1' + '0'.repeat(bit) : '0x' + key.toString(16);
    chain.textContent = [
      `   positions[${key_text} * 0x65e4d4ee86638416 >> (64 - 7)]`,
      `== positions[0x${product.toString(16).padStart(16, '0')} >> 57]`,
      `== positions[0x${index.toString(16)}]`,
      `== positions[${index}]`,
      `== ${found}`,
    ].slice(0, step + 1).join('\n');

    value.replaceChildren();
    bits(value, 'bitboard', key, step === 0 ? 'cur' : '');
    bits(value, 'MAGIC', MAGIC_7);
    bits(value, 'bitboard * MAGIC', step >= 1 ? product : 0n, step < 1 ? 'todo' : step === 1 ? 'cur' : '', step >= 1);
    bits(value, '>> (64 - K)', step >= 2 ? index : 0n, step < 2 ? 'todo' : step < 4 ? 'cur' : '');
    bits(value, 'positions[index]', step >= 4 ? BigInt(found) : 0n, step < 4 ? 'todo' : 'cur');
    slots.forEach((c, i) => c.classList.toggle('cur', step >= 3 && i === Number(index)));
  }
  steps.go(0);
}

// Section 2.3.2: from the board of figure 2.2 to the moves of figure 2.3, with the bitboards of tables 2.11 to 2.14 one after the other.
function movesD3(box) {
  box.classList.add('wide');
  const D3 = 19;
  const start = new Yolah();
  for (const [from, to] of BOOK_GAME.slice(0, 23)) start.play(from, to);
  const y = start.copy(), empty = start.copy();
  empty.cells.fill(FREE);
  const toBits = list => list.reduce((b, sq) => b | 1n << BigInt(sq), 0n);
  const mask = toBits(empty.reach(D3));

  rich(node('p', box), t('From the board to the possible moves of the piece at `d3`, one bitboard after the other. Click a square of the first board to change the obstacles.',
    'Du plateau aux coups possibles de la pièce en `d3`, un bitboard après l\u2019autre. Cliquez sur une case du premier plateau pour changer les obstacles.'));
  // [caption, sentence, bitboard; none for a real board]
  const STEPS = [
    [t('the board', 'le plateau'), t('The board, with the piece at `d3`.', 'Le plateau, avec la pièce en `d3`.')],
    ['mask', t('`mask` isolates the board squares reachable by the piece at `d3` without considering obstacles.', '`mask` permet d\u2019isoler les cases du plateau atteignables par la pièce en `d3` sans prendre en considération les obstacles.'), () => mask],
    ['board', t('In `board`, set bits represent the position of black or white pieces and holes.', 'Dans `board`, les bits à 1 représentent la position des pièces noires ou blanches et des trous.'), () => bitsOf([...y.cells], [BLACK, WHITE, HOLE])],
    ['occupancies = mask & board', t('`occupancies` gives the obstacles on the possible trajectories of the piece at `d3`.', '`occupancies` donne les obstacles sur les trajectoires possibles de la pièce en `d3`.'), () => mask & bitsOf([...y.cells], [BLACK, WHITE, HOLE])],
    ['MOVES_D3[occupancies * MAGIC >> (64 - K)]', t('With `occupancies`, we index `MOVES_D3` to obtain the bitboard of possible moves from square `d3`.', 'Grâce à `occupancies`, on indexe `MOVES_D3` pour obtenir le bitboard des coups possibles à partir de la case `d3`.'), () => toBits(y.reach(D3))],
    [t('the possible moves', 'les coups possibles'), t('Each set bit is a square where the piece at `d3` can move (white crosses).', 'Chaque bit à 1 est une case où la pièce en `d3` peut se rendre (croix blanches).')],
  ];
  const grid = node('div', box, '', 'flow');
  const views = STEPS.map(([label, , bits], i) => {
    const figure = node('figure', grid, '', bits ? 'bitboard' : '');
    const board = new Board(figure, i ? null : sq => { y.cells[sq] = (y.cells[sq] + 3) % 4; draw(); }, sq => sq !== D3);   // free, hole, white, black, free...
    node('figcaption', figure, label);
    return { figure, board };
  });
  const steps = stepper(box, STEPS.length, 'svg', () => draw());
  const status = node('p', box, '', 'status flow-status');
  status.setAttribute('role', 'status');
  const end = node('div', box, '', 'board-bar');
  node('button', end, t('Back to Figure 2.2', 'Revenir à la figure 2.2')).onclick = () => { y.cells.set(start.cells); draw(); };

  function draw() {
    STEPS.forEach(([, , bits], i) => {
      const { figure, board } = views[i];
      figure.classList.toggle('later', i > steps.at);
      figure.classList.toggle('cur', i === steps.at);
      board.draw(bits ? empty : y);
      if (bits) {
        const b = bits();
        board.cells.forEach((g, sq) => {
          const one = (b >> BigInt(sq)) & 1n;
          g.classList.toggle('one', !!one);
          svg('text', { x: 5, y: 7, class: 'digit' }, g).textContent = one;
          g.setAttribute('aria-label', `${name(sq)}: ${one}`);
        });
        return;
      }
      board.cells[D3].firstChild.after(svg('rect', { width: 10, height: 10, class: 'origin' }));
      if (i) for (const sq of y.reach(D3)) svg('path', { d: 'M2.8 2.8 7.2 7.2 M7.2 2.8 2.8 7.2', class: 'cross' }, board.cells[sq]);
    });
    status.replaceChildren();
    rich(status, STEPS[steps.at][1]);
  }
  steps.go(0);
}

// Section 2.3.2: the masks of tables 2.12 and 2.15 and of figure 2.5, for any square, with their numbers of configurations.
function masks(box) {
  box.classList.add('wide');
  const D3 = 19;
  let piece = D3;
  const empty = new Yolah();
  empty.cells.fill(FREE);
  const file = sq => sq % 8, rank = sq => sq >> 3, border = n => n === 0 || n === 7;
  // the edges of the listing that finds the constants: not those the piece is on
  const edge = sq => (border(rank(sq)) && rank(sq) !== rank(piece)) || (border(file(sq)) && file(sq) !== file(piece));
  const straight = sq => file(sq) === file(piece) || rank(sq) === rank(piece);
  const number = n => n.toLocaleString(t('en-US', 'fr-FR'));
  const power = (parent, k) => { parent.append('2'); node('sup', parent, String(k)); };

  node('p', box, t('The masks and the number of obstacle configurations to enumerate for each of them. Click a square to put the piece there.',
    'Les masques et, pour chacun, le nombre de configurations d\u2019obstacles à énumérer. Cliquez sur une case pour y placer la pièce.'));
  const grid = node('div', box, '', 'masks-row');
  const views = [
    [t('with the edges', 'avec les bords'), () => true],
    [t('without the edges', 'sans les bords'), sq => !edge(sq)],
    [t('orthogonal', 'orthogonal'), sq => !edge(sq) && straight(sq)],
    [t('diagonal', 'diagonal'), sq => !edge(sq) && !straight(sq)],
  ].map(([label, keep]) => {
    const figure = node('figure', grid, '', 'bitboard');
    node('figcaption', figure, label, 'name');
    const board = new Board(figure, sq => { piece = sq; draw(); });
    return { keep, board, caption: node('figcaption', figure) };
  });
  const total = node('p', box, '', 'total');
  total.setAttribute('role', 'status');
  const status = node('p', box, '', 'status flow-status');
  const end = node('div', box, '', 'board-bar steps');
  node('button', end, t('Back to d3', 'Revenir en d3')).onclick = () => { piece = D3; draw(); };

  function draw() {
    const reach = empty.reach(piece);
    const [all, , orthogonal, diagonal] = views.map(({ keep, board, caption }) => {
      const mask = reach.filter(keep);
      board.draw(empty);
      board.cells.forEach((g, sq) => {
        const one = mask.includes(sq);
        g.classList.toggle('one', one);
        if (sq === piece) g.firstChild.after(svg('rect', { width: 10, height: 10, class: 'piece-square' }));
        svg('text', { x: 5, y: 7, class: 'digit' }, g).textContent = one ? 1 : 0;
        g.setAttribute('aria-label', `${name(sq)}: ${one ? 1 : 0}`);
      });
      caption.replaceChildren();
      power(caption, mask.length);
      caption.append(` = ${number(2 ** mask.length)}`);
      return mask.length;
    });
    const split = 2 ** orthogonal + 2 ** diagonal;
    total.replaceChildren();
    rich(total, t(`For \`${name(piece)}\`, by splitting without the edges: `, `Pour \`${name(piece)}\`, en scindant sans les bords\u00a0: `));
    power(total, orthogonal); total.append(' + '); power(total, diagonal);
    total.append(t(` = ${number(split)} configurations instead of ${number(2 ** all)}, about ${number(Math.round(2 ** all / split))} times fewer.`,
      ` = ${number(split)} configurations au lieu de ${number(2 ** all)}, soit environ ${number(Math.round(2 ** all / split))} fois moins.`));
    status.textContent = border(file(piece)) || border(rank(piece))
      ? t('The piece is on an edge: we do not exclude the squares of this edge, except the corners.', 'La pièce est sur un bord\u00a0: nous n\u2019excluons pas les cases de ce bord, sauf les coins.') : '';
  }
  draw();
}

// Section 2.3.3: the idea of listing 12 on a board of 4 × 4 squares, for the orthogonal moves of a piece at a2:
// one thing after the other, then the obstacle configurations one by one, each in the slot of its index.
function searchMagic(box) {
  box.classList.add('wide');
  const K = 3, PIECE = 4, MASK = [5, 6, 8];   // a2; b2, c2 and a3
  const RAYS = [[5, 6, 7], [8, 12], [0]];
  const occupancies = [...Array(2 ** K).keys()].map(n => MASK.reduce((occ, sq, i) => n >> i & 1 ? occ | 1 << sq : occ, 0));   // in the order of the listing
  const possible = occupancies.map(occ => {
    let moves = 0;
    for (const ray of RAYS) for (const sq of ray) { if (occ >> sq & 1) break; moves |= 1 << sq; }
    return moves;
  });
  const hex = n => '0x' + n.toString(16).padStart(4, '0');
  const hash = occ => (magic * occ & 0xffff) >> 16 - K;
  const names = b => [...Array(16).keys()].filter(sq => b >> sq & 1).map(sq => '`' + 'abcd'[sq % 4] + (1 + (sq >> 2)) + '`');
  const list = b => names(b).join(', ').replace(/, ([^,]*)$/, t(' and $1', ' et $1'));
  const number = n => n.toLocaleString(t('en-US', 'fr-FR'));
  const FIRST = 0x03d0;   // configurations 2 and 4 share an index (same moves), 5 and 7 collide
  let magic = FIRST, tries = 0;

  // A small board: the piece, the mask, or a configuration and its possible moves.
  function small(host, j, mask) {
    const s = svg('svg', { viewBox: '-4 -1 45 46', class: 'yolah-board', 'aria-hidden': 'true' }, host);
    for (let sq = 0; sq < 16; sq++) {
      const f = sq % 4, r = sq >> 2;
      const g = svg('g', { transform: `translate(${10 * f} ${30 - 10 * r})` }, s);
      svg('rect', { width: 10, height: 10, class: (f + r) % 2 ? 'light' : 'dark' }, g);
      if (sq === PIECE) svg('rect', { width: 10, height: 10, class: 'origin' }, g);
      if (mask && MASK.includes(sq)) svg('rect', { x: 3, y: 3, width: 6, height: 6, class: 'maybe' }, g);
      const hole = j !== undefined && occupancies[j] >> sq & 1;
      if (hole) svg('rect', { width: 10, height: 10, class: 'hole' }, g);
      if (host === view) svg('text', { x: .7, y: 2.7, class: 'bit' + (hole ? ' light-bit' : '') }, g).textContent = sq;   // the number of its bit
      if (j === undefined) continue;
      if (possible[j] >> sq & 1) svg('path', { d: host === view ? 'M4.4 4.4 8 8 M8 4.4 4.4 8' : 'M2.8 2.8 7.2 7.2 M7.2 2.8 2.8 7.2', class: 'cross' }, g);
    }
    for (let i = 0; i < 4; i++) {
      svg('text', { x: 10 * i + 5, y: 43.5, class: 'label' }, s).textContent = 'abcd'[i];
      svg('text', { x: -2.4, y: 36.2 - 10 * i, class: 'label' }, s).textContent = i + 1;
    }
  }

  rich(node('p', box), t('Before we detail Listing 12, here is a small example to gain some intuition about the method used to find a `MAGIC` constant.',
    'Avant de détailler le listing 12, voici un petit exemple pour gagner en intuition sur la méthode qu\u2019il utilise pour trouver une constante `MAGIC`.'));
  const pair = node('div', box, '', 'search');
  const left = node('div', pair, '', 'search-board');
  const view = node('div', left);
  const caption = node('p', left, '', 'search-caption');
  const steps = stepper(left, 3 + occupancies.length, 'svg', () => draw());
  const right = node('div', pair, '', 'search-side');
  const status = node('div', right, '', 'status search-status');
  status.setAttribute('role', 'status');
  const later = node('div', right);
  const chain = node('pre', later, '', 'code chain search-chain');
  const table = node('div', later, '', 'search-table');
  const slots = occupancies.map((_, index) => {
    const slot = node('div', table, '', 'slot');
    const inside = node('div', slot, '', 'inside');
    node('span', slot, String(index), 'index');
    return { slot, inside };
  });
  const bar = node('div', later, '', 'board-bar');
  const button = (label, action) => { const b = node('button', bar, label); b.type = 'button'; b.onclick = action; };
  const few = () => { const r = () => Math.floor(Math.random() * 65536); return r() & r() & r(); };
  const different = (i, j) => hash(occupancies[i]) === hash(occupancies[j]) && possible[i] !== possible[j];
  const suits = () => occupancies.every((_, j) => occupancies.every((_, i) => !different(i, j)));
  button(t('Another random MAGIC', 'Un autre MAGIC au hasard'), () => { magic = few(); tries = 0; steps.go(2); });
  button(t('Search until one is found', 'Chercher jusqu\u2019à en trouver un'), () => { tries = 0; do { magic = few(); tries++; } while (!suits()); steps.go(2); });

  function draw() {
    const j = steps.at - 3, shown = j >= 0;
    view.replaceChildren();
    small(view, shown ? j : undefined, steps.at === 1 || steps.at === 2);
    caption.textContent = shown ? t(`Configuration ${j + 1} of ${occupancies.length}`, `Configuration ${j + 1} sur ${occupancies.length}`) : '';
    later.style.visibility = steps.at < 2 ? 'hidden' : '';

    // the table: the configurations seen so far, each in the slot of its index
    const index = shown ? hash(occupancies[j]) : -1;
    const seen = slots.map((_, i) => occupancies.map((_, n) => n).filter(n => n <= j && hash(occupancies[n]) === i));
    slots.forEach(({ slot, inside }, i) => {
      const bad = seen[i].some(n => different(seen[i][0], n));
      slot.className = 'slot' + (i === index ? ' cur' : '') + (bad ? ' bad' : seen[i].length > 1 ? ' same' : '');
      inside.className = 'inside' + (seen[i].length > 4 ? ' nine' : seen[i].length > 1 ? ' four' : '');
      inside.replaceChildren();
      seen[i].forEach(n => small(inside, n));
      slot.setAttribute('aria-label', t(`index ${i}: ${seen[i].length} configuration(s)`, `indice ${i}\u00a0: ${seen[i].length} configuration(s)`));
    });

    chain.replaceChildren();
    if (shown) {
      const product = (magic * occupancies[j] & 0xffff).toString(2).padStart(16, '0');
      chain.append(`   occupancies * MAGIC >> (16 - K)\n== ${hex(occupancies[j])} * ${hex(magic)} >> (16 - ${K})\n== 0b`);
      node('mark', chain, product.slice(0, K));
      chain.append(`${product.slice(K)} >> ${16 - K}\n== `);
      node('mark', chain, String(index));
    } else chain.append(`   occupancies * MAGIC >> (16 - K)\n\nMAGIC = ${hex(magic)}\nK = ${K}`);

    status.replaceChildren();
    const say = (text, cls) => rich(node('p', status, '', cls), text);
    if (steps.at === 0) say(t('A board of 4 × 4 squares, with a piece at `a2`. Its bitboards have only 16 bits. We consider the orthogonal moves of the piece.', 'Un plateau de 4 × 4 cases, avec une pièce en `a2`. Ses bitboards n\u2019ont que 16 bits. On considère les coups orthogonaux de la pièce.'));
    if (steps.at === 1) say(t('Without the edges, there can be an obstacle on 3 squares: `b2`, `c2` and `a3`. There are 2³ = 8 obstacle configurations, and `K` is 3.', 'Sans les bords, il peut y avoir un obstacle sur 3 cases\u00a0: `b2`, `c2` et `a3`. Il y a 2³ = 8 configurations d\u2019obstacles, et `K` vaut 3.'));
    if (steps.at === 2) {
      say(tries ? t(`After ${number(tries)} random numbers, here is a \`MAGIC\`: \`${hex(magic)}\`.`, `Au bout de ${number(tries)} nombres aléatoires, voici un \`MAGIC\`\u00a0: \`${hex(magic)}\`.`) : t(`We test a random \`MAGIC\`: \`${hex(magic)}\`.`, `On teste un \`MAGIC\` au hasard\u00a0: \`${hex(magic)}\`.`));
      say(t('Once the formula is applied, each obstacle configuration must have its own index in the table. Only configurations with the same possible moves can share one.', 'Une fois la formule appliquée, chaque configuration d\u2019obstacles doit avoir son index dans la table. Seules des configurations qui ont les mêmes coups possibles peuvent en partager un.'));
    }
    if (!shown) return;
    const occ = occupancies[j], before = seen[index].filter(n => n < j), clash = before.find(n => different(n, j));
    say(occ ? t(`Obstacles: ${list(occ)}. The index is ${index}.`, `Obstacles\u00a0: ${list(occ)}. L\u2019index est ${index}.`) : t(`No obstacle. The index is ${index}.`, `Aucun obstacle. L\u2019index est ${index}.`));
    if (!before.length) say(t('This slot is free.', 'Cette case de la table est libre.'));
    else if (clash === undefined) say(t(`The slot is already taken by configuration ${before[0] + 1}, but the possible moves are the same: it is not a collision.`, `Cette case de la table est déjà prise par la configuration ${before[0] + 1}, mais les coups possibles sont les mêmes\u00a0: ce n\u2019est pas une collision.`), 'fine');
    else say(t(`The slot is already taken by configuration ${clash + 1}, whose possible moves are different: it is a collision.`, `Cette case de la table est déjà prise par la configuration ${clash + 1}, dont les coups possibles sont différents\u00a0: c\u2019est une collision.`), 'wrong');
    const wrong = seen.map((list, i) => list.some(n => different(list[0], n)) ? i : -1).filter(i => i >= 0).join(', ');
    if (j === occupancies.length - 1) say(suits() ? t('There is no collision: we have found a `MAGIC` for `a2`!', 'Il n\u2019y a pas de collision\u00a0: on a trouvé un `MAGIC` pour `a2`\u00a0!') : t(`Collision at index ${wrong}: this \`MAGIC\` is not suitable, we try another one.`, `Collision à l\u2019index ${wrong}\u00a0: ce \`MAGIC\` ne convient pas, on en essaie un autre.`), 'verdict');
  }
  steps.go(0);
}

// Section 2.3.4: Yolah::moves of listing 21 run step by step for Black, in two positions: one where
// a piece away from the edges has obstacles on four edge squares, and the end of the example game's moves for Black.
function generateMoves(box) {
  box.classList.add('wide');
  const FIRST = 19, LAST = 34;   // the lines of the function in the listing
  const SLOTS = 10;              // the cells of the array that are shown
  // the first position: a1 to h1, then a2 to h2… (Black has 9 moves); the second: after move 48 of the example game (Black has none)
  const POSITION = '#.###.## ........ .#.#.B.# ##W##..# ######W# #..#B### ..#.#W#W #.###B#B', LAST_MOVE = 48;
  let cells, STEPS, sentence;

  // moves_bb(from, occupied): the last square of each line is always there, even with an obstacle on it (the edges are ignored)
  function movesBb(from, occupied) {
    let b = 0n;
    for (const { df, dr } of Object.values(BY_NAME))
      for (let f = (from & 7) + df, r = (from >> 3) + dr; f >= 0 && f < 8 && r >= 0 && r < 8; f += df, r += dr) {
        const bit = 1n << BigInt(8 * r + f), inside = f + df >= 0 && f + df < 8 && r + dr >= 0 && r + dr < 8;
        if (occupied & bit && inside) break;
        b |= bit;
      }
    return b;
  }
  const list = b => squares(b).map(sq => `\`${name(sq)}\``).join(', ');

  // The execution of the function: one object a step, with the values of the variables after it.
  function run() {
    const steps = [], array = [];
    const occupied = bitsOf([...cells], [BLACK, WHITE, HOLE]);
    let bb = bitsOf([...cells], [BLACK]), b, from = -1;
    // `stars`: the bitboard shown on the board, `bad`: those of its bits that are occupied squares
    const step = (line, part, say, more = {}) => steps.push({ line, part, say, bb, b, from, array: [...array], ...more });
    const none = { bb: undefined, pointer: false };
    step(19, 'uint8_t player', [sentence, t('We generate the moves of the black player: `player` is `BLACK`.', 'On génère les coups du joueur noir\u00a0: `player` vaut `BLACK`.')], none);
    step(20, 'move_list = moves.move_list', [t('The pointer `move_list` points to the beginning of the `moves.move_list` array.', 'Le pointeur `move_list` pointe sur le début du tableau `moves.move_list`.')], { bb: undefined });
    step(21, 'occupied', [t('In `occupied`, set bits represent the position of black or white pieces and holes.', 'Dans `occupied`, les bits à 1 représentent la position des pièces noires ou blanches et des trous.')], { bb: undefined, occupied, shown: 'occupied', stars: occupied });
    step(22, 'bb', [t('The bitboard `bb` gives the positions of the pieces of player `player`.', 'Le bitboard `bb` donne les positions des pièces du joueur `player`.')], { shown: 'bb', stars: bb });
    while (bb) {
      from = squares(bb)[0];
      b = undefined;
      const piece = name(from);
      step(24, 'pop_lsb(bb)', [t(`We retrieve the square corresponding to the position of the rightmost set bit in \`bb\`: bit ${from}, so \`from\` is \`${piece}\`.`, `On récupère la case correspondant à la position du bit à 1 le plus à droite dans \`bb\`\u00a0: le bit ${from}, donc \`from\` vaut \`${piece}\`.`)], { shown: 'bb', stars: bb, chosen: ['bb', from] });
      bb &= bb - 1n;
      step(24, 'pop_lsb(bb)', [t(`\`pop_lsb\` also clears bit ${from} of \`bb\`.`, `De plus, \`pop_lsb\` met un 0 à la place du 1 dans le bit ${from} de \`bb\`.`)], { shown: 'bb', stars: bb, chosen: ['bb', from] });
      b = movesBb(from, occupied);
      const bad = b & occupied;
      step(25, 'moves_bb(from, occupied)', [t(`\`moves_bb\` generates the bitboard of the moves of the piece at \`${piece}\`.`, `\`moves_bb\` génère le bitboard des coups de la pièce en \`${piece}\`.`),
        bad ? t('As the obstacles on the edges are ignored, some moves land on occupied squares (red stars).', 'Comme les obstacles sur les bords sont ignorés, des coups arrivent sur des cases occupées (étoiles rouges).') : ''],
        { shown: 'moves_bb(from, occupied)', stars: b, bad });
      b &= ~occupied;
      step(25, '& ~occupied', [bad ? t(`We remove the moves that land on occupied squares: ${list(bad)}.`, `On élimine les coups qui sont sur des cases occupées\u00a0: ${list(bad)}.`)
        : t('We remove the moves that land on occupied squares: here, there are none.', 'On élimine les coups qui sont sur des cases occupées\u00a0: ici, il n\u2019y en a pas.'),
        b ? '' : t('`b` is 0: this piece has no possible move.', '`b` vaut 0\u00a0: cette pièce n\u2019a aucun coup possible.')], { shown: 'b', stars: b });
      while (b) {
        const to = squares(b)[0];
        b &= b - 1n;
        array.push(`${piece}:${name(to)}`);
        step(27, '*move_list++ = Move(from, pop_lsb(b))', [t(`We retrieve the destination square \`${name(to)}\` with \`pop_lsb\`, and place the move \`${array.at(-1)}\` in the array.`, `On récupère la case d\u2019arrivée \`${name(to)}\` avec \`pop_lsb\`, et on place le coup \`${array.at(-1)}\` dans le tableau.`),
          b ? '' : t('`b` is 0: all the moves of this piece are in the array.', '`b` vaut 0\u00a0: tous les coups de cette pièce sont dans le tableau.')], { shown: 'b', stars: b, to, chosen: ['b', to] });
      }
    }
    b = undefined; from = -1;
    step(23, 'bb', [t('`bb` is 0: we have iterated over each piece of the player, the loop ends.', '`bb` vaut 0\u00a0: on a parcouru chaque pièce du joueur, la boucle se termine.')], { shown: 'bb', stars: 0n });
    step(30, 'move_list == moves.move_list', [array.length ? t('The pointer `move_list` no longer points to the beginning of the array: the player has at least one move available.', 'Le pointeur `move_list` ne pointe plus sur le début du tableau\u00a0: le joueur a au moins un coup à sa disposition.')
      : t('The pointer `move_list` still points to the beginning of the array: the player has no move available.', 'Le pointeur `move_list` pointe toujours sur le début du tableau\u00a0: le joueur n\u2019a aucun coup à sa disposition.')]);
    if (!array.length) {
      array.push('none()');
      step(31, '*move_list++ = Move::none()', [t('We add the pass move, `Move::none()`, as the only possible move for the player.', 'On ajoute le coup indiquant que le joueur passe, `Move::none()`, comme unique coup possible pour le joueur.')]);
    }
    step(33, 'moves.last = move_list', [t('We set the end pointer `moves.last` to the cell just after the one containing the last move.', 'On place le pointeur de fin `moves.last` sur la case juste après celle contenant le dernier coup.'),
      array[0] === 'none()' ? '' : t(`The black player has ${array.length} possible moves.`, `Le joueur noir a ${array.length} coups possibles.`)], { last: true });
    // `occupied` is known from line 21
    steps.forEach((s, i) => { if (i > 1) s.occupied = occupied; });
    return steps;
  }

  rich(node('p', box), t('Run the function `Yolah::moves` of Listing 21 step by step: the board shows the bitboard just computed, and the array `moves.move_list` fills up move after move.',
    'Exécutez la fonction `Yolah::moves` du listing 21 pas à pas\u00a0: le plateau montre le bitboard qui vient d\u2019être calculé, et le tableau `moves.move_list` se remplit coup après coup.'));
  const pair = node('div', box, '', 'pair code-pair');
  const code = document.getElementById('lst-get_moves').querySelector('pre').cloneNode(true);
  code.removeAttribute('id');
  code.querySelectorAll('.l').forEach((l, i) => { if (i + 1 < FIRST || i + 1 > LAST) l.remove(); });
  code.querySelector('code').style.counterReset = `line ${FIRST - 1}`;   // the numbers of the listing
  node('div', pair, '', 'side code-side').append(code);
  const right = node('figure', pair, '', 'side');
  const board = new Board(right);
  const caption = node('figcaption', right);
  node('p', box, 'moves.move_list', 'array-name');
  const table = node('div', box, '', 'move-array');
  const slots = [...Array(SLOTS).keys()].map(i => {
    const slot = node('div', table);
    return { slot, index: node('span', slot, String(i), 'index'), move: node('span', slot, '', 'move'), pointer: node('span', slot, '', 'pointer') };
  });
  const steps = stepper(box, 1, 'svg', () => draw());
  const status = node('p', box, '', 'status code-status');
  status.setAttribute('role', 'status');
  const value = node('dl', box, '', 'stack');
  const end = node('div', box, '', 'board-bar');
  const choices = [t('Position with possible moves', 'Position avec des coups possibles'), t('Position without any possible move', 'Position sans aucun coup possible')].map((label, i) => {
    const b = node('button', end, label);
    b.type = 'button'; b.onclick = () => choose(i);
    return b;
  });

  function choose(i) {
    const y = new Yolah();
    if (i) for (const [from, to] of BOOK_GAME.slice(0, LAST_MOVE)) y.play(from, to);
    cells = i ? y.cells : [...POSITION.replaceAll(' ', '')].map(c => ({ B: BLACK, W: WHITE, '#': HOLE, '.': FREE })[c]);
    sentence = i ? t(`The position after move ${LAST_MOVE} of the example game.`, `La position après le coup ${LAST_MOVE} de la partie d\u2019exemple.`)
      : t('The piece at `f3` is not on an edge of the board.', 'La pièce en `f3` n\u2019est pas sur un bord du plateau.');
    choices.forEach((b, j) => b.setAttribute('aria-pressed', i === j));
    STEPS = run();
    steps.count = STEPS.length;
    steps.go(0);
  }
  function draw() {
    const s = STEPS[steps.at], before = STEPS[steps.at - 1];
    showLine(code, s.line - FIRST + 1, s.part);
    board.svg.querySelectorAll('.last-move').forEach(g => g.remove());
    board.draw({ cells, reach: () => [] });
    bitNumbers(board, cells);
    if (s.from >= 0) {   // the piece under consideration: an orange square, the number of its bit on the piece
      const g = board.cells[s.from];
      g.classList.add('picked');
      g.querySelector('.bit').remove();
      if (s.to === undefined) svg('text', { x: 5, y: 6.5, class: 'picked-bit' }, g).textContent = s.from;
    }
    for (const sq of squares(s.stars ?? 0n)) if (sq !== s.from) star(board.cells[sq], (s.bad ?? 0n) >> BigInt(sq) & 1n ? 'wrong' : '');
    if (s.to !== undefined) arrow(board, s.from, s.to);
    caption.textContent = s.shown ?? 'black, white, holes';

    slots.forEach(({ slot, move, pointer }, i) => {
      const here = s.pointer !== false && i === s.array.length;
      move.textContent = s.array[i] ?? '';
      slot.classList.toggle('new', i === s.array.length - 1 && s.array.length > (before?.array.length ?? 0));
      slot.classList.toggle('here', here);
      pointer.textContent = here ? (s.last ? '▲ moves.last' : '▲ move_list') : '';
    });
    status.replaceChildren(...s.say.filter(Boolean).map(text => rich(node('span'), text)));
    value.replaceChildren();
    for (const v of ['occupied', 'bb', 'b']) bitLine(value, v, s[v] ?? 0n, s[v] === undefined ? 'todo' : s.shown === v || (v === 'b' && s.bad !== undefined) ? 'cur' : '', s.chosen?.[0] === v ? s.chosen[1] : -1);
  }
  choose(0);
}

// [id, the block that contains it and after which the addition is placed, the addition, the title of a leaflet that is closed at first]
const ADDITIONS = [
  ['fig-game_example_end', 'figure.figure', replay],
  ['tab-empty_positions_game_example_move21', '.text > ul', bitboards],
  ['lst-files_and_ranks', 'figure', shifts],
  ['lst-game_over', 'figure', gameOver],
  // the example of the positions array, after listing 8
  [() => [...document.querySelectorAll('pre.code')].find(p => p.textContent.includes('0x2f26a774331c20b0')), '', magic],
  // the paragraph that ends with MOVES_D3[occupancies * MAGIC >> (64 - K)]
  [() => [...document.querySelectorAll('.text > p')].find(p => p.textContent.includes('MOVES_D3[occupancies')), '', movesD3],
  ['fig-diagonal_orthogonal_masks_d3', 'figure.figure', masks],
  // just before listing 12
  [() => document.getElementById('lst-find_magic')?.previousElementSibling, '', searchMagic],
  ['lst-get_moves', 'figure', generateMoves],
  // after the list that explains the counters of listing 32
  [() => document.getElementById('lst-perf_chapter02_1')?.nextElementSibling, '', box => processor(box, stepper), t('To go further: what happens inside the processor?', 'Pour aller plus loin\u00a0: que se passe-t-il dans le processeur\u00a0?')],
];
for (const [id, block, make, leaflet] of ADDITIONS) {
  const place = typeof id === 'function' ? id() : document.getElementById(id)?.closest(block);
  if (!place) continue;
  const box = node(leaflet ? 'details' : 'aside', null, '', leaflet ? 'try wide leaflet' : 'try');
  node(leaflet ? 'summary' : 'p', box, leaflet ?? t('Try it', 'À vous de jouer'), 't');
  place.after(box);
  make(box);
}
// what was asked for in the address has moved down
if (location.hash.length > 1) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
showLines();
