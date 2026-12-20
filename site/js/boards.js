// The flat boards of the pages: <div data-board="show|play" ...>.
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
  constructor(host, onSquare) {
    this.svg = el('svg', { viewBox: '-5 -2 87 87', class: 'yolah-board', role: 'group', 'aria-label': t('Yolah board', 'Plateau de Yolah') });
    el('rect', { x: -.2, y: -.2, width: 80.4, height: 80.4, class: 'frame' }, this.svg);
    this.cells = [];
    for (let sq = 0; sq < 64; sq++) {
      const x = 10 * (sq & 7), y = 70 - 10 * (sq >> 3);
      const g = el('g', { transform: `translate(${x} ${y})`, 'data-sq': sq }, this.svg);
      el('rect', { width: 10, height: 10, class: ((sq & 7) + (sq >> 3)) % 2 ? 'light' : 'dark' }, g);
      this.cells.push(g);
      if (onSquare) {
        g.setAttribute('role', 'button');
        g.addEventListener('click', () => onSquare(sq));
        g.addEventListener('keydown', e => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSquare(sq); }
          const d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: 8, ArrowDown: -8 }[e.key];
          if (d && this.cells[sq + d]) { e.preventDefault(); this.focus(sq + d); }
        });
      }
    }
    if (onSquare) this.cells[0].setAttribute('tabindex', 0);
    for (let i = 0; i < 8; i++) {
      el('text', { x: 10 * i + 5, y: 84.3, class: 'label' }, this.svg).textContent = 'abcdefgh'[i];
      el('text', { x: -3.2, y: 76.2 - 10 * i, class: 'label' }, this.svg).textContent = i + 1;
    }
    host.append(this.svg);
  }
  focus(sq) {
    this.cells.forEach((c, i) => c.setAttribute('tabindex', i === sq ? 0 : -1));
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
      g.setAttribute('aria-label', `${name(sq)}, ${WORD[c]}${targets.has(sq) ? t(', possible move', ', coup possible') : ''}`);
    });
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
    if (y.cells[sq] !== BLACK && y.cells[sq] !== WHITE) return;
    selected = sq === selected ? -1 : sq;
    board.draw(y, selected);
  });
  board.draw(y, selected);
}

// A game: against the small player, or two people.
function play(host) {
  let y, selected, busy = false, alone = true, round = 0;
  const board = new Board(host, sq => {
    if (busy || y.over) return;
    if (selected >= 0 && y.reach(selected).includes(sq)) return move(selected, sq);
    selected = y.cells[sq] === y.turn && sq !== selected ? sq : -1;
    refresh();
  });
  const [d, status] = bar(host);
  button(t('New game', 'Nouvelle partie'), d, start);
  const mode = button('', d, () => { alone = !alone; start(); });
  function start() {
    y = new Yolah(); selected = -1; busy = false; round++;
    mode.textContent = alone ? t('Play with a friend', 'Jouer à deux') : t('Play against the page', 'Jouer contre la page');
    refresh();
  }
  function move(from, to) {
    y.play(from, to);
    selected = -1;
    refresh();
    if (alone && !y.over && y.turn === WHITE) {
      busy = true;
      const r = round;
      setTimeout(() => {
        if (r !== round) return;   // a new game has started meanwhile
        busy = false;
        move(...smallPlayer(y));
      }, 450);
    }
  }
  function refresh() {
    board.draw(y, selected);
    const [, b, w] = y.score, black = t('Black', 'Les Noirs'), white = t('White', 'Les Blancs');
    status.textContent = points(b, w) + '. ' + (y.over ? (b === w ? t('A draw.', 'Égalité.') : (b > w ? black : white) + t(' wins.', ' gagnent.'))
      : !alone ? t(`${y.turn === BLACK ? 'Black' : 'White'} to move.`, `Aux ${y.turn === BLACK ? 'Noirs' : 'Blancs'} de jouer.`)
      : y.turn === BLACK ? t('Click a black piece, then a square.', 'Clique sur un pion noir, puis sur une case.') : t('White is thinking…', 'Les Blancs réfléchissent…'));
  }
  start();
}

// The home page without WebGL.
export function flatHero(host) {
  const board = new Board(host, null);
  host.prepend(board.svg);
  const score = host.querySelector('[data-score]');
  const go = host.querySelector('[data-play]'), back = host.querySelector('[data-reset]');
  let y, ply, timer = 0;
  const label = () => {
    const end = ply === BOOK_GAME.length;
    score.textContent = ply ? points(y.score[BLACK], y.score[WHITE]) + (end ? t('. White wins.', '. Les Blancs gagnent.') : '') : t('Initial position', 'Position initiale');
    go.textContent = timer ? 'Pause' : end ? t('Watch again', 'Revoir') : ply ? t('Resume', 'Reprendre') : t('Watch a game', 'Voir une partie');
    back.hidden = !ply;
  };
  const stop = () => { clearInterval(timer); timer = 0; };
  const reset = () => { stop(); y = new Yolah(); ply = 0; board.draw(y); label(); };
  go.onclick = () => {
    if (timer) { stop(); return label(); }
    if (ply === BOOK_GAME.length) reset();
    timer = setInterval(() => {
      const m = BOOK_GAME[ply++];
      y.play(...m);
      if (ply === BOOK_GAME.length) stop();
      board.draw(y);
      label();
    }, 900);
    label();
  };
  back.onclick = reset;
  reset();
}

for (const host of document.querySelectorAll('[data-board]')) (host.dataset.board === 'play' ? play : show)(host);
