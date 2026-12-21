// The interactive additions to the book. The pages of the book are made by book/web_pages.py;
// an addition is placed here, next to the figure, the table or the listing that has the given id.
import { Yolah, FREE, BLACK, WHITE, HOLE, name, BOOK_GAME } from './yolah.js';
import { Board } from './boards.js';
import { t, points } from './lang.js';

const node = (tag, parent, text = '', cls = '') => {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  parent?.append(e);
  return e;
};
const binary = b => b.toString(2).padStart(64, '0');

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
  const next = button('▶', t('Next move', 'Coup suivant'), () => { stop(); go(ply + 1, true); });
  const last = button('▶|', t('Last move', 'Dernier coup'), () => { stop(); go(BOOK_GAME.length); });
  const status = node('p', box, '', 'status');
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
    board.draw(y);
    if (ply) {   // the last move: its square of arrival, and the hole it left
      const [from, to] = BOOK_GAME[ply - 1];
      board.cells[to].setAttribute('class', 'selected');
      const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      for (const [k, v] of Object.entries({ x: .6, y: .6, width: 8.8, height: 8.8, class: 'from' })) r.setAttribute(k, v);
      board.cells[from].append(r);
    }
    slider.value = ply;
    first.disabled = back.disabled = ply === 0;
    next.disabled = last.disabled = ply === BOOK_GAME.length;
    run.textContent = timer ? 'Pause' : t('Play', 'Lecture');
    // the figure of the book for this position: "1.7k"
    const sub = document.getElementById(ply ? `fig-game_example_move${ply}` : 'fig-game_example_init');
    const number = sub?.parentElement.querySelector(':scope > figcaption .n')?.textContent.match(/\d+\.\d+/)?.[0];
    const letter = sub?.querySelector('figcaption')?.textContent.match(/^\((\w)\)/)?.[1];
    status.replaceChildren();
    if (ply) {
      const [from, to] = BOOK_GAME[ply - 1];
      const side = sub?.querySelector('figcaption')?.textContent.match(/\((?:\w)\) .*\((.*)\)/)?.[1];
      status.append(`${t('Move', 'Coup')} ${ply}${side ? ` (${side})` : ''}${t(':', '\u00a0:')} ${name(from)}:${name(to)}. ${points(y.score[BLACK], y.score[WHITE])}.`);
      if (ply === BOOK_GAME.length) status.append(t(' White wins.', ' Les Blancs gagnent.'));
    } else status.append(t('Initial position.', 'Position initiale.'));
    if (number && letter) {
      status.append(' ', t('See Figure ', 'Voir la figure '));
      const a = node('a', status, number + letter);
      a.href = '#' + sub.id;
    }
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
function shifts(box) {
  const FULL = (1n << 64n) - 1n, FileABB = 0x0101010101010101n, FileHBB = FileABB << 7n;
  const start = Array(64).fill(FREE);   // the board of table 2.9
  for (const sq of [63, 49, 29, 0]) start[sq] = BLACK;
  for (const sq of [56, 36, 11, 7]) start[sq] = WHITE;
  for (const sq of [35, 27, 28]) start[sq] = HOLE;
  // [name, step on the board (file, rank), the mask, the code of listing 4]
  const DIRS = [
    ['NORTH_WEST', -1, 1, 'FileABB', '<< NORTH_WEST'], ['NORTH', 0, 1, '', '<< NORTH'], ['NORTH_EAST', 1, 1, 'FileHBB', '<< NORTH_EAST'],
    ['WEST', -1, 0, 'FileABB', '>> -WEST'], null, ['EAST', 1, 0, 'FileHBB', '<< EAST'],
    ['SOUTH_WEST', -1, -1, 'FileABB', '>> -SOUTH_WEST'], ['SOUTH', 0, -1, '', '>> -SOUTH'], ['SOUTH_EAST', 1, -1, 'FileHBB', '>> -SOUTH_EAST'],
  ].map(d => d && { name: d[0], df: d[1], dr: d[2], mask: d[3], op: d[4], step: BigInt(8 * d[2] + d[1]) });
  const ALL = { name: 'ALL' };
  let cells = [...start], dir = DIRS[5], masks = true, last = -1;

  node('p', box, t('Click a square to put a black piece, a white piece or a hole on it, or to empty it. Then choose a direction: the stars of the second board show shift<D>(players), where players = black | white.',
    'Cliquez sur une case pour y mettre un pion noir, un pion blanc ou un trou, ou pour la vider. Choisissez ensuite une direction\u00a0: les étoiles du second plateau montrent shift<D>(players), où players = black | white.'));
  const bar = node('div', box, '', 'shift-bar');
  const compass = node('div', bar, '', 'compass');
  compass.setAttribute('role', 'group');
  compass.setAttribute('aria-label', 'Direction');
  for (const d of [...DIRS.slice(0, 4), ALL, ...DIRS.slice(5)]) {
    d.button = node('button', compass, d === ALL ? t('All 8', 'Les 8') : d.name);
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
  const board = new Board(left, sq => { cells[sq] = (cells[sq] + 1) % 4; last = sq; draw(); });
  node('figcaption', left, t('players = black | white', 'players = black | white'));
  const after = new Board(right);
  const caption = node('figcaption', right);
  const status = node('p', box, '', 'status');
  status.setAttribute('role', 'status');
  const value = node('dl', box, '', 'stack');
  const end = node('div', box, '', 'board-bar');
  node('button', end, t('Empty the board', 'Vider le plateau')).onclick = () => { cells = Array(64).fill(FREE); last = -1; draw(); };
  node('button', end, t('Back to Table 2.9', 'Revenir à la table 2.9')).onclick = () => { cells = [...start]; last = -1; draw(); };

  const bits = kinds => cells.reduce((b, c, sq) => kinds.includes(c) ? b | 1n << BigInt(sq) : b, 0n);
  const mask = (d, on) => on && d.mask ? (d.mask === 'FileABB' ? FileABB : FileHBB) : 0n;
  const shift = (b, d, on) => {
    const x = b & ~mask(d, on);
    return d.step > 0 ? (x << d.step) & FULL : x >> -d.step;
  };
  const squares = b => [...Array(64).keys()].filter(sq => (b >> BigInt(sq)) & 1n);
  const write = (label, b, code = true) => {
    node('dt', value, '').append(...(code ? [node('code', null, label)] : [label]));
    const dd = node('code', node('dd', value));
    dd.append('0b', ...binary(b).match(/.{8}/g).flatMap((x, i) => i ? ["'", document.createElement('wbr'), x] : [x]));
  };

  function draw() {
    const players = bits([BLACK, WHITE]);
    const dirs = dir === ALL ? DIRS.filter(Boolean) : [dir];
    const result = dirs.reduce((r, d) => r | shift(players, d, masks), 0n);
    const kept = dirs.reduce((r, d) => r | shift(players, d, true), 0n);   // what the masks keep
    const wrong = result & ~kept;
    // the pieces whose square in direction D is off the board
    const gone = [], wrapped = [];
    for (const d of dirs) for (const sq of squares(players)) {
      const f = (sq & 7) + d.df, r = (sq >> 3) + d.dr;
      if (r < 0 || r > 7) { if (dir !== ALL) gone.push(name(sq)); }
      else if ((f < 0 || f > 7) && dir !== ALL) {
        const to = sq + Number(d.step);   // without the mask, the bit goes to the other edge, if it is still in the 64 bits
        if (masks || to < 0 || to > 63) gone.push(name(sq)); else wrapped.push([name(sq), name(to)]);
      }
    }
    board.draw({ cells, reach: () => [] }, last);
    after.draw({ cells: Array(64).fill(FREE), reach: () => [] });
    after.cells.forEach((g, sq) => {
      const on = (result >> BigInt(sq)) & 1n;
      if (!on) return;
      const bad = (wrong >> BigInt(sq)) & 1n;
      const s = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      s.setAttribute('x', 5); s.setAttribute('y', 8.4);
      s.setAttribute('class', 'star' + (bad ? ' wrong' : ''));
      s.textContent = '∗';
      g.append(s);
      g.setAttribute('aria-label', `${name(sq)}, ${bad ? t('wrong square', 'case incorrecte') : t('star', 'étoile')}`);
    });
    for (const d of [...DIRS.filter(Boolean), ALL]) d.button.setAttribute('aria-pressed', d === dir);
    caption.textContent = dir === ALL ? 'around_players' : `shift<${dir.name}>(players)`;

    const free = bits([FREE]);
    if (dir === ALL) {
      const n = squares(result & free).length;
      status.textContent = (wrong ? t('Without the masks, some stars (in red) are on wrong squares. ', 'Sans les masques, certaines étoiles (en rouge) sont sur des cases incorrectes. ') : '') +
        (n ? t(`around_players & possible: ${n} free ${n > 1 ? 'squares' : 'square'} next to a piece, game_over() returns false.`,
               `around_players & possible\u00a0: ${n} ${n > 1 ? 'cases libres' : 'case libre'} à côté d'une pièce, game_over() renvoie false.`)
           : t('around_players & possible == 0: no free square next to a piece, game_over() returns true.',
               'around_players & possible == 0\u00a0: aucune case libre à côté d\u2019une pièce, game_over() renvoie true.'));
    } else {
      const parts = [];
      if (gone.length) parts.push(t(`No longer on the board: ${gone.join(', ')}.`, `Ne ${gone.length > 1 ? 'sont' : 'est'} plus sur le plateau\u00a0: ${gone.join(', ')}.`));
      for (const [from, to] of wrapped) parts.push(t(`Without the mask, the piece on ${from} ends up on ${to}.`, `Sans le masque, le pion en ${from} se retrouve en ${to}.`));
      status.textContent = parts.join(' ') || t('Every piece has a square in this direction.', 'Chaque pièce a une case dans cette direction.');
    }

    value.replaceChildren();
    write('players', players);
    if (dir === ALL) {
      write('around_players', result);
      write('possible', free);
      write('around_players & possible', result & free);
    } else {
      const m = masks && dir.mask;
      if (m) write(`~${dir.mask}`, ~mask(dir, true) & FULL);
      write(m ? `(players & ~${dir.mask}) ${dir.op}` : `players ${dir.op}`, result);
    }
  }
  draw();
}

// [id, the block that contains it and after which the addition is placed, the addition]
const ADDITIONS = [
  ['fig-game_example_end', 'figure.figure', replay],
  ['tab-empty_positions_game_example_move21', '.text > ul', bitboards],
  ['lst-files_and_ranks', 'figure', shifts],
];
for (const [id, block, make] of ADDITIONS) {
  const place = document.getElementById(id)?.closest(block);
  if (!place) continue;
  const box = node('aside', null, '', 'try');
  node('p', box, t('Try it', 'À vous de jouer'), 't');
  place.after(box);
  make(box);
}
// what was asked for in the address has moved down
if (location.hash.length > 1) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
