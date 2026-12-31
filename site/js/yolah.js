// The rules of Yolah. Squares are numbered as in the book: a1 = 0, b1 = 1, ..., h8 = 63.
export const FREE = 0, BLACK = 1, WHITE = 2, HOLE = 3;
export const other = side => (side === BLACK ? WHITE : BLACK);
export const name = sq => 'abcdefgh'[sq & 7] + ((sq >> 3) + 1);
export const square = s => 'abcdefgh'.indexOf(s[0]) + 8 * (Number(s[1]) - 1);

const DIRECTIONS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];

export class Yolah {
  constructor() {
    this.cells = new Uint8Array(64);
    for (const s of ['a1', 'h8', 'e4', 'd5']) this.cells[square(s)] = BLACK;
    for (const s of ['a8', 'h1', 'd4', 'e5']) this.cells[square(s)] = WHITE;
    this.score = [0, 0, 0];   // by side: score[BLACK], score[WHITE]
    this.turn = BLACK;
  }
  copy() {
    const y = Object.create(Yolah.prototype);
    y.cells = this.cells.slice();
    y.score = this.score.slice();
    y.turn = this.turn;
    return y;
  }
  // The squares the piece on `from` can reach: the lines of a chess queen.
  reach(from) {
    const squares = [];
    for (const [dx, dy] of DIRECTIONS) {
      let x = (from & 7) + dx, y = (from >> 3) + dy;
      while (x >= 0 && x < 8 && y >= 0 && y < 8 && this.cells[8 * y + x] === FREE) {
        squares.push(8 * y + x);
        x += dx; y += dy;
      }
    }
    return squares;
  }
  moves(side = this.turn) {
    const list = [];
    for (let sq = 0; sq < 64; sq++)
      if (this.cells[sq] === side) for (const to of this.reach(sq)) list.push([sq, to]);
    return list;
  }
  // The piece goes to `to`, the square it leaves becomes a hole: one point.
  // A player who cannot move passes.
  play(from, to) {
    const side = this.cells[from];
    this.cells[to] = side;
    this.cells[from] = HOLE;
    this.score[side]++;
    this.turn = other(side);
    if (!this.moves().length) this.turn = side;
  }
  get over() { return !this.moves(BLACK).length && !this.moves(WHITE).length; }
}

// The opponent of the easy level (not one of the application's): it looks at its move and my
// best reply, and prefers the positions where its pieces reach more squares than mine.
export function smallPlayer(y) {
  const me = y.turn;
  const value = p => {
    const cover = side => new Set(p.moves(side).map(m => m[1])).size;
    return cover(me) - cover(other(me)) + p.score[me] - p.score[other(me)];
  };
  let best = -Infinity, choice = null;
  for (const [from, to] of y.moves()) {
    const p = y.copy();
    p.play(from, to);
    const noise = Math.random() * 0.5;   // not always the same game
    let v = p.turn === me ? value(p) : Infinity;   // the opponent passes, or answers
    if (p.turn !== me)
      for (const [f, t] of p.moves()) {
        const q = p.copy();
        q.play(f, t);
        v = Math.min(v, value(q));
        if (v + noise <= best) break;
      }
    if (v + noise > best) { best = v + noise; choice = [from, to]; }
  }
  return choice;
}

// The example game of the book (section 1.1.3), two artificial players: White wins 32 to 24.
export const BOOK_GAME = ('a1a2 h1f3 h8f6 a8c6 d5d6 d4b2 d6e6 e5g5 f6f5 f3g4 f5h7 g5h5 e4f4 h5f7 e6e8 g4g1 e8b8 b2d2 ' +
  'a2a3 g1f2 a3a6 d2d3 f4h2 d3b5 a6a4 b5b3 a4c4 b3c3 h2g2 f2f1 b8c7 c3a5 c4c5 c6d7 g2g3 f7g7 c5b4 a5b6 g3h4 b6b7 ' +
  'h7g8 d7d8 c7c8 f1b1 g8f8 d8e7 h4h3 b1c1 c1e1 e1e3 e3e2 e2d1 d1c2 g7g6 g6h6 b7a7')
  .split(' ').map(m => [square(m), square(m.slice(2))]);
