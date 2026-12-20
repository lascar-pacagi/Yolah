// The interactive additions to the book. The pages of the book are made by book/web_pages.py;
// an addition is placed here, next to the figure, the table or the listing that has the given id.
import { FREE, BLACK, WHITE, HOLE, name } from './yolah.js';
import { Board } from './boards.js';
import { t } from './lang.js';

const node = (tag, parent, text = '', cls = '') => {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  parent?.append(e);
  return e;
};
const binary = b => b.toString(2).padStart(64, '0');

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

// [id, the block that contains it and after which the addition is placed, the addition]
const ADDITIONS = [
  ['tab-empty_positions_game_example_move21', '.text > ul', bitboards],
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
