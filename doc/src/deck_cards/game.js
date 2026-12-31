// The game of the page, on top of engine.cpp: the text of the engine's answers read as objects, and
// `find`, which looks for an action of an example among the ones that the rules allow.
class Game {
  constructor(module) {
    const n = 'number', s = 'string';
    const f = (name, back, args = []) => module.cwrap(name, back, args);
    const json = (name, args = []) => { const g = f(name, s, args); return (...a) => JSON.parse(g(...a)); };
    this.rawSetup = f('setup', null, [s, s, s, n, s, s]);
    this.state = json('state');
    this.playable = json('playable');
    this.answers = json('answers');
    this.actions = json('actions', [n, n]);
    this.effect = json('effect', [n]);
    this.between = json('between');
    this.bySquare = f('by_square', n, [n]);
    this.squaresNeeded = f('squares_needed', n, [n]);
    this.reachable = json('reachable', [n]);
    this.pickStart = f('pick_start', null, [n]);
    this.pick = f('pick', null, [n]);
    this.pickNext = json('pick_next');
    this.pickActions = json('pick_actions');
    this.play = f('play', null, [n]);
    this.undo = f('undo');
  }
  setup(p) { this.rawSetup(p.black, p.white, p.holes, p.side, p.hb, p.hw); }

  // Prepares the action of an example. Returns { index, action, between }: its index for `play`,
  // its fields, and the board between the effect and the slide (null if the slide comes first).
  // Throws if the rules do not allow it.
  find(want) {
    const fail = why => { throw new Error('action not allowed: ' + why + ' ' + JSON.stringify(want)); };
    const same = (x, y) => x.length === y.length && x.every(v => y.includes(v));
    let list, between = null;
    if (want.card && !want.copy && this.bySquare(want.card)) {
      this.pickStart(want.card);
      if (this.squaresNeeded(want.card)) {
        const can = this.reachable(want.card);
        if (want.xs.length !== this.squaresNeeded(want.card) || !want.xs.every(q => can.includes(q))) fail('squares');
        [...want.xs].sort((x, y) => x - y).forEach(q => this.pick(q));
      } else {
        for (const q of want.xs) { if (!this.pickNext().includes(q)) fail('square ' + sqName(q)); this.pick(q); }
        if (this.pickNext().includes(64)) this.pick(64);
      }
      list = this.pickActions();
      const i = list.findIndex(v => v[0] === want.a && v[1] === want.b);
      if (i < 0) fail('slide');
      if (!this.squaresNeeded(want.card)) between = this.between();
      return { index: i, action: list[i], between };
    }
    const squares = v => [v[2], v[3]].filter(q => q >= 0);
    list = this.actions(want.card, want.copy);
    if (list.length && list[0][6]) {
      const e = list.findIndex(v => !want.xs.length && list.length === 1 || same(squares(v), want.xs) || (want.xs.length === 1 && v[2] === want.xs[0] && v[3] < 0));
      if (e < 0) fail('effect');
      list = this.effect(e);
      between = this.between();
      const i = list.findIndex(v => v[0] === want.a && v[1] === want.b);
      if (i < 0) fail('slide after the effect');
      return { index: i, action: list[i], between };
    }
    const i = list.findIndex(v => want.failed ? v[5] : v[0] === want.a && v[1] === want.b && !v[5] && (!want.xs.length ? list.filter(u => u[0] === v[0] && u[1] === v[1]).length === 1 || want.card === 102 : same(squares(v), want.xs)));
    if (i < 0) fail('');
    return { index: i, action: list[i], between };
  }
  // Where the pieces on these squares can slide now, without a card: { from: [to...] }.
  slides() {
    const r = {};
    for (const [a, b] of this.actions(0, 0)) if (a >= 0) (r[a] = r[a] || []).push(b);
    return r;
  }
}
if (typeof module !== 'undefined') module.exports = { Game };
