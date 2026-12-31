// The flat boards of the pages: <div data-board="show|play|watch" ...>.
//   data-moves="d5b7 e5f5"   the moves already played
//   data-select="d5"         the piece whose moves are shown
import { Yolah, FREE, BLACK, WHITE, HOLE, name, square, other, smallPlayer, BOOK_GAME } from './yolah.js';
import { t, points } from './lang.js';

const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent?.append(e);
  return e;
};
const WORD = { [FREE]: t('free', 'libre'), [BLACK]: t('black piece', 'pièce noire'), [WHITE]: t('white piece', 'pièce blanche'), [HOLE]: t('hole', 'trou') };

export class Board {
  // `usable`: the squares that can be clicked (all of them by default).
  constructor(host, onSquare, usable = () => true) {
    this.svg = el('svg', { viewBox: '-5 -2 87 87', class: 'yolah-board', role: 'group', 'aria-label': t('Yolah board', 'Plateau de Yolah') });
    el('rect', { x: -.2, y: -.2, width: 80.4, height: 80.4, class: 'frame' }, this.svg);
    this.cells = [];
    for (let sq = 0; sq < 64; sq++) {
      const x = 10 * (sq & 7), y = 70 - 10 * (sq >> 3);
      const g = el('g', { transform: `translate(${x} ${y})`, 'data-sq': sq }, this.svg);
      el('rect', { width: 10, height: 10, class: ((sq & 7) + (sq >> 3)) % 2 ? 'light' : 'dark' }, g);
      this.cells.push(g);
      if (onSquare && usable(sq)) {
        g.setAttribute('role', 'button');
        g.setAttribute('tabindex', -1);
        g.addEventListener('click', () => onSquare(sq));
        g.addEventListener('keydown', e => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSquare(sq); }
          const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
          if (!d) return;
          e.preventDefault();   // the page does not scroll, even at the edge of the board
          for (let x = (sq & 7) + d[0], y = (sq >> 3) + d[1]; x >= 0 && x < 8 && y >= 0 && y < 8; x += d[0], y += d[1])
            if (usable(8 * y + x)) return this.focus(8 * y + x);
        });
      }
    }
    if (onSquare) this.cells.find((_, sq) => usable(sq)).setAttribute('tabindex', 0);
    for (let i = 0; i < 8; i++) {
      el('text', { x: 10 * i + 5, y: 84.3, class: 'label' }, this.svg).textContent = 'abcdefgh'[i];
      el('text', { x: -3.2, y: 76.2 - 10 * i, class: 'label' }, this.svg).textContent = i + 1;
    }
    host.append(this.svg);
  }
  focus(sq) {
    this.cells.forEach((c, i) => { if (c.hasAttribute('role')) c.setAttribute('tabindex', i === sq ? 0 : -1); });
    this.cells[sq].focus();
  }
  draw(y, selected = -1) {
    const targets = new Set(selected >= 0 ? y.reach(selected) : []);
    this.cells.forEach((g, sq) => {
      while (g.childNodes.length > 1) g.lastChild.remove();
      g.setAttribute('class', sq === selected ? 'selected' : '');
      const c = y.cells[sq];
      if (c === HOLE) el('rect', { width: 10, height: 10, class: 'hole' }, g);
      else if (c !== FREE) el('circle', { cx: 5, cy: 5, r: 3.8, class: `stone ${c === BLACK ? 'black' : 'white'}` }, g);
      else if (targets.has(sq)) el('circle', { cx: 5, cy: 5, r: 1.3, class: 'dot' }, g);
      g.setAttribute('aria-label', `${name(sq)}, ${WORD[c]}${targets.has(sq) ? t(', possible move', ', coup possible') : sq === selected ? t(', selected', ', choisie') : ''}`);
    });
  }
  // The piece now on `to` slides there from `from`.
  slide(from, to) {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const g = this.cells[to], stone = g.querySelector('.stone'), dx = 10 * ((from & 7) - (to & 7)), dy = 10 * ((to >> 3) - (from >> 3));
    const over = el('g', { transform: g.getAttribute('transform'), class: 'over' }, this.svg);   // above all the squares
    const copy = stone.cloneNode();
    over.append(copy);
    stone.style.visibility = 'hidden';
    copy.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'translate(0, 0)' }], { duration: 450, easing: 'ease-in-out' })
      .onfinish = () => { over.remove(); stone.style.visibility = ''; };
  }
}

function button(text, parent, onclick) {
  const b = document.createElement('button');
  b.type = 'button'; b.textContent = text; b.onclick = onclick;
  parent.append(b);
  return b;
}
function bar(host) {
  const d = document.createElement('div');
  d.className = 'board-bar';
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  d.append(status);
  host.append(d);
  return [d, status];
}

// A position of the text: clicking a piece shows its moves.
function show(host) {
  const y = new Yolah();
  for (const m of (host.dataset.moves ?? '').split(' ').filter(Boolean)) y.play(square(m), square(m.slice(2)));
  let selected = host.dataset.select ? square(host.dataset.select) : -1;
  const board = new Board(host, sq => {
    selected = sq === selected ? -1 : sq;
    board.draw(y, selected);
  }, sq => y.cells[sq] === BLACK || y.cells[sq] === WHITE);
  board.draw(y, selected);
}

// The levels: the small player, then the program of micro-worker.js, stopped at a depth (the same
// strength on every machine) or after a time.
const LEVELS = [[t('Easy', 'Facile')], [t('Medium', 'Moyen'), { ms: 5000, depth: 3 }], [t('Hard', 'Difficile'), { ms: 200, depth: 56 }]];
let worker, broken = false, asked = 0;
const waiting = new Map();   // the answers expected, by number
// The move of the program, null if this browser cannot run it.
function think(moves, limits) {
  if (!worker) {
    worker = new Worker(new URL('micro-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data: { id, move } }) => { waiting.get(id)(move); waiting.delete(id); };
    worker.onerror = () => { broken = true; for (const answer of waiting.values()) answer(null); waiting.clear(); };
  }
  if (broken) return null;
  return new Promise(answer => {
    waiting.set(++asked, answer);
    worker.postMessage({ id: asked, moves, ...limits });
  });
}

// A game against the program.
function play(host) {
  let y, moves, selected, passed, busy = false, round = 0;
  const board = new Board(host, sq => {
    if (busy || y.over) return;
    if (selected >= 0 && y.reach(selected).includes(sq)) return move(selected, sq);
    selected = y.cells[sq] === y.turn && sq !== selected ? sq : -1;
    refresh();
  });
  const [d, status] = bar(host);
  button(t('New game', 'Nouvelle partie'), d, start);
  const level = document.createElement('select');
  level.setAttribute('aria-label', t('Level', 'Niveau'));
  LEVELS.forEach(([text], i) => level.add(new Option(text, i, i === 1, i === 1)));
  d.append(level);
  function start() {
    y = new Yolah(); moves = []; selected = -1; passed = false; busy = false; round++;
    refresh();
  }
  function move(from, to) {
    const side = y.turn;
    y.play(from, to);
    moves.push([from, to]);
    selected = -1;
    passed = !y.over && y.turn === side;
    refresh();
    board.slide(from, to);
    if (!y.over && y.turn === WHITE) answer();
  }
  async function answer() {
    busy = true;
    const r = round, limits = LEVELS[level.value][1];
    await new Promise(ok => setTimeout(ok, 450));   // the slide ends first
    if (r !== round) return;   // a new game has started meanwhile
    let choice;
    if (limits && moves.length > 1)   // the first answer comes from the small player: not always the same game
      choice = await think(moves, limits);
    if (r !== round) return;
    busy = false;
    move(...(choice ?? smallPlayer(y)));
  }
  function refresh() {
    board.draw(y, selected);
    const [, b, w] = y.score, black = t('Black', 'Les Noirs'), white = t('White', 'Les Blancs');
    const pass = passed ? (y.turn === BLACK ? white : black) + t(' cannot move and passes. ', ' ne peuvent plus jouer et passent. ') : '';
    status.textContent = points(b, w) + '. ' + pass + (y.over ? (b === w ? t('A draw.', 'Égalité.') : (b > w ? black : white) + t(' wins.', ' gagnent.'))
      : y.turn === BLACK ? t('Click a black piece, then a square.', 'Cliquez sur une pièce noire, puis sur une case.') : t('White is thinking…', 'Les Blancs réfléchissent…'));
  }
  start();
}

// The home page: the example game of the book, move by move.
function watch(host) {
  const board = new Board(host, null);
  host.prepend(board.svg);
  const score = host.querySelector('[data-score]'), go = host.querySelector('[data-play]'), back = host.querySelector('[data-reset]');
  let y, ply, timer = 0;
  const label = () => {
    const end = ply === BOOK_GAME.length;
    score.textContent = ply ? t('Move', 'Coup') + ` ${ply}${t(':', ' :')} ` + points(y.score[BLACK], y.score[WHITE]) + (end ? t('. White wins.', '. Les Blancs gagnent.') : '') : t('Initial position', 'Position initiale');
    go.textContent = timer ? 'Pause' : end ? t('Watch again', 'Revoir') : ply ? t('Resume', 'Reprendre') : t('Watch a game', 'Voir une partie');
    back.hidden = !ply;
  };
  const stop = () => { clearInterval(timer); timer = 0; };
  const reset = () => { stop(); y = new Yolah(); ply = 0; board.draw(y); label(); };
  const step = () => {
    const [from, to] = BOOK_GAME[ply++];
    y.play(from, to);
    if (ply === BOOK_GAME.length) stop();
    board.draw(y);
    board.slide(from, to);
    label();
  };
  go.onclick = () => {
    if (timer) { stop(); return label(); }
    if (ply === BOOK_GAME.length) reset();
    timer = setInterval(step, 1000);
    step();
  };
  back.onclick = reset;
  const game = host.querySelector('[data-game]');   // on the home page
  if (game) game.onclick = () => { stop(); host.replaceChildren(); play(host); };   // the same board, to play
  reset();
}

const KINDS = { show, play, watch };
for (const host of document.querySelectorAll('[data-board]')) KINDS[host.dataset.board](host);
