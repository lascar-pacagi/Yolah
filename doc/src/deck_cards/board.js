// The board: an SVG that moves from one position to the next, and the squares that can be clicked.
const SVGNS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
};
const X = q => (q & 7) * 100 + 50, Y = q => (7 - (q >> 3)) * 100 + 50;     // the centre of a square
const calm = matchMedia('(prefers-reduced-motion: reduce)');

class Board {
  constructor(host) {
    this.svg = el('svg', { viewBox: '-46 -14 860 860', class: 'board', role: 'group', 'aria-label': 'Plateau' }, host);
    this.svg.innerHTML = `<defs>
      <radialGradient id="pb" cx=".38" cy=".32" r=".8"><stop offset="0" stop-color="#4c5263"/><stop offset=".55" stop-color="#1b1f2b"/><stop offset="1" stop-color="#0a0c12"/></radialGradient>
      <radialGradient id="pw" cx=".38" cy=".32" r=".8"><stop offset="0" stop-color="#ffffff"/><stop offset=".6" stop-color="#eceae4"/><stop offset="1" stop-color="#bdb8ab"/></radialGradient>
      <linearGradient id="pit" x2="0" y2="1"><stop offset="0" stop-color="#05070c"/><stop offset="1" stop-color="#1d2433"/></linearGradient>
      <pattern id="hz0" width="22" height="22" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="22" height="22" fill="#10131c" opacity=".28"/><rect width="9" height="22" fill="#10131c" opacity=".8"/></pattern>
      <pattern id="hz1" width="22" height="22" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="22" height="22" fill="#10131c" opacity=".28"/><rect width="9" height="22" fill="#fff" opacity=".85"/></pattern>
      <marker id="tip" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="3.4" markerHeight="3.4" orient="auto"><path d="M0 0L10 5L0 10Z" class="tip"/></marker></defs>
      <rect x="-9" y="-9" width="818" height="818" rx="10" class="frame"/>`;
    const layer = name => el('g', { class: name }, this.svg);
    const squares = layer('squares');
    for (let q = 0; q < 64; q++) el('rect', { x: X(q) - 50, y: Y(q) - 50, width: 100, height: 100, class: ((q & 1) + (q >> 3)) % 2 ? 'light' : 'dark' }, squares);
    for (let i = 0; i < 8; i++) {
      el('text', { x: i * 100 + 50, y: 838, class: 'coord' }, squares).textContent = 'abcdefgh'[i];
      el('text', { x: -28, y: 760 - i * 100, class: 'coord' }, squares).textContent = i + 1;
    }
    this.holes = layer('holes'); this.under = layer('under'); this.trail = layer('trail');
    this.pieces = layer('pieces'); this.over = layer('over'); this.hits = layer('hits');
    this.hole = Array.from({ length: 64 }, (_, q) => {
      const g = el('g', { class: 'hole', style: `transform-origin:${X(q)}px ${Y(q)}px` }, this.holes);
      el('rect', { x: X(q) - 50, y: Y(q) - 50, width: 100, height: 100, fill: 'url(#pit)' }, g);
      el('path', { d: `M${X(q) - 50} ${Y(q) + 50}V${Y(q) - 50}H${X(q) + 50}`, class: 'lip' }, g);
      return g;
    });
    this.piece = [new Map(), new Map()];                                    // by side: square -> element
    this.pc = [[], []];
  }
  put(e, q) { e.setAttribute('transform', `translate(${X(q)} ${Y(q)})`); }
  make(side, q) {
    const g = el('g', { class: 'piece' }, this.pieces);
    el('ellipse', { cx: 3, cy: 9, rx: 37, ry: 35, fill: '#000', opacity: .3 }, g);
    el('circle', { r: 36, fill: side ? 'url(#pw)' : 'url(#pb)', stroke: side ? '#8d8878' : '#000', 'stroke-width': 2 }, g);
    el('circle', { r: 26, fill: 'none', stroke: side ? '#b9b3a3' : '#6d7486', 'stroke-width': 2.5 }, g);
    this.put(g, q);
    return g;
  }
  // Shows a position. `path`: the squares followed by the piece that slides or jumps.
  // Returns when the pieces have arrived.
  async show(view, path = null, animate = true) {
    const moving = [];
    for (let side = 0; side < 2; side++) {
      const now = view.pc[side], map = this.piece[side];
      const gone = [...map.keys()].filter(q => !now.includes(q)), came = now.filter(q => !map.has(q));
      const pair = (from, to, way) => {
        const e = map.get(from);
        map.delete(from); map.set(to, e);
        gone.splice(gone.indexOf(from), 1); came.splice(came.indexOf(to), 1);
        moving.push([e, way || [from, to], to]);
      };
      if (path && gone.includes(path[0]) && came.includes(path[path.length - 1])) pair(path[0], path[path.length - 1], path);
      while (gone.length && came.length) {                                   // the nearest first
        let best = null;
        for (const g of gone) for (const c of came) { const d = Math.hypot(X(g) - X(c), Y(g) - Y(c)); if (!best || d < best[0]) best = [d, g, c]; }
        pair(best[1], best[2]);
      }
      for (const q of gone) { map.get(q).remove(); map.delete(q); }
      for (const q of came) map.set(q, this.make(side, q));
    }
    this.pc = view.pc;
    this.holes.classList.toggle('still', !animate || calm.matches);
    for (let q = 0; q < 64; q++) this.hole[q].classList.toggle('open', view.holes.includes(q));
    if (!animate || calm.matches) { for (const [e, , to] of moving) { e.getAnimations().forEach(a => a.cancel()); this.put(e, to); } return; }
    await Promise.all(moving.map(([e, way, to]) => {
      this.pieces.appendChild(e);
      const frames = way.map(q => ({ transform: `translate(${X(q)}px, ${Y(q)}px)` }));
      let len = 0;
      const at = way.map((q, i) => (i && (len += Math.hypot(X(q) - X(way[i - 1]), Y(q) - Y(way[i - 1]))), len));
      frames.forEach((f, i) => { f.offset = len ? at[i] / len : i / (way.length - 1); });
      this.put(e, to);
      return e.animate(frames, { duration: Math.min(900, 260 + len * .8), easing: way.length > 2 ? 'linear' : 'cubic-bezier(.4,0,.2,1)' }).finished.catch(() => {});
    }));
  }
  drawTrail(path) {
    this.trail.textContent = '';
    if (!path) return;
    const pts = path.map(q => [X(q), Y(q)]), [u, v] = pts.slice(-2), d = Math.hypot(v[0] - u[0], v[1] - u[1]) || 1;
    pts[pts.length - 1] = [v[0] - (v[0] - u[0]) / d * 52, v[1] - (v[1] - u[1]) / d * 52];   // the tip stops at the edge of the piece
    el('polyline', { points: pts.join(' '), 'marker-end': 'url(#tip)' }, this.trail);
  }
  // What the running effects look like on the board.
  decorate(st) {
    this.under.textContent = ''; this.over.textContent = '';
    if (!st) return;
    const cover = (q, attrs) => el('rect', { x: X(q) - 50, y: Y(q) - 50, width: 100, height: 100, ...attrs }, this.under);
    for (let t = 0; t < 2; t++) {
      for (const q of st.off[t]) if (!(t === 1 && st.off[0].includes(q))) cover(q, { class: 'off' });
      for (const q of st.zone[t]) cover(q, { fill: `url(#hz${t})`, class: 'zone' });
      for (const q of st.shield[t]) cover(q, { class: 'shield' });
      for (const q of st.targets[t]) {
        const hit = st.reached[t].includes(q);
        for (const r of [40, 25, 10]) el('circle', { cx: X(q), cy: Y(q), r, class: 'target' + (hit ? ' hit' : '') }, this.under);
      }
      if (st.frozen[t]) for (const q of st.pc[t]) el('circle', { cx: X(q), cy: Y(q), r: 42, class: 'frost' }, this.over);
      const badge = (q, text, cls) => {
        const g = el('g', { transform: `translate(${X(q) + 30} ${Y(q) - 30})`, class: 'badge ' + cls }, this.over);
        el('circle', { r: 21 }, g); el('text', { y: 9 }, g).textContent = text;
      };
      if (st.forced[t] >= 0) badge(st.forced[t], '!', 'must');
      if (st.king[t] >= 0) {
        const q = st.king[t];
        el('path', { d: 'M-24 14L-28 -14L-13 -2L0 -20L13 -2L28 -14L24 14Z', transform: `translate(${X(q)} ${Y(q)})`, class: 'crown' }, this.over);
        badge(q, st.hunt === t ? '✕' : st.kingTurns[t], 'must');
      }
    }
  }
  // Rings on squares already chosen, dots on the squares where a piece can go.
  mark(chosen = [], dots = []) {
    this.over.querySelectorAll('.chosen, .dot').forEach(e => e.remove());
    for (const q of chosen) el('rect', { x: X(q) - 46, y: Y(q) - 46, width: 92, height: 92, rx: 8, class: 'chosen' }, this.over);
    for (const q of dots) el('circle', { cx: X(q), cy: Y(q), r: 14, class: 'dot' }, this.over);
  }
  // The squares that can be clicked: `main` ones are lit, `other` ones (another piece) are not.
  ask(main = [], other = [], then = null) {
    const focused = document.activeElement && document.activeElement.closest && document.activeElement.closest('.hits');
    this.hits.textContent = '';
    for (const q of [...main, ...other.filter(o => !main.includes(o))]) {
      const lit = main.includes(q);
      const r = el('rect', { x: X(q) - 50, y: Y(q) - 50, width: 100, height: 100, class: lit ? 'hit' : 'hit quiet', tabindex: 0, role: 'button', 'aria-label': sqName(q) }, this.hits);
      r.addEventListener('click', () => then(q));
      r.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); then(q); } });
    }
    if (focused && this.hits.firstChild) this.hits.firstChild.focus({ preventScroll: true });
  }
}

// The way of a piece from a to b: straight, by the first step of Double pas, or along the bounces.
function wayOf(card, a, b, x, view) {
  if (card === 6) return [a, x, b];
  if (card !== 20 && card !== 21) return [a, b];
  const taken = new Set([...view.pc[0], ...view.pc[1], ...view.holes]);
  let best = null;
  for (const [u, v] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    let f = a & 7, r = a >> 3, df = u, dr = v, bounces = 0;
    const way = [a];
    for (let i = 0; i < 30; i++) {
      const fo = f + df < 0 || f + df > 7, ro = r + dr < 0 || r + dr > 7;
      if (fo || ro) {
        if ((fo && ro) || bounces === card - 19) break;
        bounces++; way.push(f + 8 * r);
        if (fo) df = -df; else dr = -dr;
      }
      f += df; r += dr;
      const q = f + 8 * r;
      if (f < 0 || f > 7 || r < 0 || r > 7 || taken.has(q)) break;
      if (q === b && bounces && (!best || way.length < best.length)) best = [...way, b];
    }
  }
  return best || [a, b];
}
