
/* 3.4 the search itself, followed step by step (engine.cpp) */
SearchEngine().then(module => {
  const END = 20000, LINES = 13, DEPTH = 7;
  const CARD = { 0: "no card", 10: "Meteors", 11: "Cage", 29: "Zugzwang", 44: "Tempo", 98: "Mason" };
  const call = (name, args = []) => module.cwrap(name, "string", args.map(() => "number"));
  const json = { follow: call("follow"), tree: call("tree", [0, 0, 0, 0]), rows: call("rows", [0]), position: call("position", [0]), best: call("best") };
  const ask = (name, ...args) => JSON.parse(json[name](...args));
  const run = module.cwrap("run", "number", ["number"]), start = module.cwrap("start", null, []);
  const nf = n => String(n).replace(/\B(?=(\d{3})+$)/g, "\u00a0");
  const square = q => "abcdefgh"[q & 7] + ((q >> 3) + 1);
  const value = (kind, v) => kind === "c" ? CARD[v >> 8] : square(v);
  const name = node => node.kind === "r" ? "position" : (node.kind === "c" ? "" : node.kind === "f" ? "from " : node.kind === "t" ? "to " : "on ") + value(node.kind, node.v);
  const slow = matchMedia("(prefers-reduced-motion: reduce)");
  const node = (tag, attrs, parent) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };

  /* the tree */
  const W = 104, H = 28, DX = 119, DY = 36, canvas = $("wt-tree"), drawn = new Map();
  const links = node("g", {}, canvas), nodes = node("g", {}, canvas);
  canvas.setAttribute("width", DEPTH * DX + W + 10); canvas.setAttribute("height", LINES * DY + 16);
  let shown = new Map(), selected = 0;
  /* lit: the nodes of the path to show; fresh: the ones just added */
  function drawTree(withPath, old, lit, fresh = new Set()) {
    const list = ask("tree", LINES, DEPTH, withPath ? 1 : 0, old ? 1 : 0)
      .map(([id, parent, v, n, w, side, kind, more]) => ({ id, parent, v, n, w, side, kind, more, kids: [] }));
    shown = new Map(list.map(x => [x.id, x]));
    for (const x of list) if (x.parent >= 0) shown.get(x.parent).kids.push(x);
    let line = 0;
    (function place(x, column) {
      x.x = 8 + column * DX;
      if (!x.kids.length) { x.y = 8 + DY * line++; return; }
      x.kids.forEach(k => place(k, column + 1));
      x.y = x.kids[0].y;
    })(shown.get(0), 0);
    for (const [id, d] of drawn) if (!shown.has(id)) { d.g.remove(); if (d.link) d.link.remove(); drawn.delete(id); }
    for (const x of list) {
      let d = drawn.get(x.id);
      const up = shown.get(x.parent);
      if (!d) {
        d = { g: node("g", { tabindex: 0, role: "button" }, nodes) };
        node("rect", { class: "box", width: W, height: H, rx: 5 }, d.g);
        d.bar = node("rect", { class: "bar", x: 3, y: H - 6, height: 3.5, rx: 1.5, width: 0 }, d.g);
        node("text", { class: "name", x: 6, y: 15 }, d.g).textContent = name(x);
        d.n = node("text", { class: "n", x: W - 5, y: 15 }, d.g);
        d.more = node("text", { class: "more", x: W - 2, y: H + 8 }, d.g);
        if (up) d.link = node("path", { class: "wt-link" }, links);
        d.g.addEventListener("click", () => pick(x.id));
        d.g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(x.id); } });
        drawn.set(x.id, d);
      }
      const on = lit.has(x.id);
      d.g.setAttribute("class", "wt-node " + (x.kind === "r" ? "r" : x.side ? "w" : "b") + (on ? " on" : "") + (fresh.has(x.id) ? " new" : "") + (x.id === selected ? " sel" : ""));
      d.g.style.transform = `translate(${x.x}px, ${x.y}px)`;
      d.g.setAttribute("aria-label", `${name(x)}, ${x.n} visits`);
      d.n.textContent = x.kind === "r" ? "" : nf(x.n);
      d.bar.setAttribute("width", x.n && x.kind !== "r" ? (W - 6) * x.w / x.n : 0);
      d.more.textContent = x.more && x.kids.length ? `+${x.more}` : "";
      if (d.link) {
        const x1 = up.x + W, y1 = up.y + H / 2, x2 = x.x, y2 = x.y + H / 2, m = x1 + 12;
        d.link.setAttribute("d", `M${x1},${y1} L${m},${y1} L${m},${y2} L${x2},${y2}`);
        d.link.setAttribute("class", "wt-link" + (on ? " on" : ""));
        d.link.style.strokeWidth = on ? 3 : 1.4;
        if (on) links.appendChild(d.link);
      }
    }
  }

  /* the position */
  function drawBoard([black, white, holes], marks = []) {
    const C = 34, at = q => [20 + (q & 7) * C, 4 + (7 - (q >> 3)) * C];
    const now = {};
    for (const [kind, v] of marks) now[kind] = v;
    let s = "";
    for (let q = 0; q < 64; q++) {
      const [x, y] = at(q);
      s += `<rect x="${x}" y="${y}" width="${C}" height="${C}" style="fill:${holes.includes(q) ? "var(--hole)" : now.s === q || now.f === q || now.t === q ? "var(--accent-soft)" : "var(--panel)"};stroke:var(--rule)"/>`;
      if (black.includes(q) || white.includes(q)) {
        const b = black.includes(q);
        s += `<circle cx="${x + C / 2}" cy="${y + C / 2}" r="11" style="fill:${b ? "#1b1f26" : "#ffffff"};stroke:${b ? "#8b94a3" : "#1b1f26"};stroke-width:1.5"/>`;
      }
    }
    for (let i = 0; i < 8; i++) s += T(9, 4 + i * C + 21, String(8 - i), "dg-lbl", "middle") + T(20 + i * C + C / 2, 291, "abcdefgh"[i], "dg-lbl", "middle");
    for (const [kind, v] of marks) if (kind !== "c") { const [x, y] = at(v); s += `<rect x="${x + 2}" y="${y + 2}" width="${C - 4}" height="${C - 4}" rx="3" style="fill:none;stroke:var(--accent);stroke-width:2.5"/>`; }
    $("wt-board").innerHTML = s;
  }

  /* the choices at a node; `chosen`: the value taken */
  const QUESTION = { c: "Which card?", s: "Which square?", f: "Which piece slides?", t: "Where does it go?" };
  function drawRows(c, chosen) {
    if (!c.rows.length) { $("wt-rows").innerHTML = "<p>No score here: there is only one possibility, or the tree stops at this node.</p>"; return; }
    let top = c.rows.slice(0, 7);
    const mine = c.rows.find(r => r[0] === chosen);
    if (mine && !top.includes(mine)) top = [...top.slice(0, 6), mine];
    const left = c.rows.length - top.length;
    $("wt-rows").innerHTML = `<b>${c.side ? "White" : "Black"}: ${QUESTION[c.kind]}</b><table><tr><th>choice</th><th>visits</th><th>Q</th><th>second term</th><th>score</th></tr>`
      + top.map(([v, n, q, b]) => `<tr${v === chosen ? ' class="on"' : ""}><td>${value(c.kind, v)}</td><td>${nf(n)}</td><td>${q.toFixed(3)}</td><td>${b.toFixed(3)}</td><td>${(q + b).toFixed(3)}</td></tr>`).join("") + "</table>"
      + (left ? `<p>and ${left} other${left > 1 ? "s" : ""}, with a lower score</p>` : "")
      + (c.fresh ? `<p>Taken: ${value(c.kind, chosen)}, a new square drawn at random (section 4.2).</p>` : "")
      + (top.some(r => !r[1]) ? "<p>Without a visit, Q is the mean of the node.</p>" : "")
      + (c.guided ? "" : "<p>Here the second term is 0.7 × √(ln N / n), for the squares of an effect (section 4.2).</p>");
  }

  /* one iteration, cut into steps */
  let steps = [], film = 0, playing = 0, lit = new Set();
  const say = t => { $("wt-say").textContent = t; };
  function ready() {                             /* between two iterations */
    const n = run(0);
    $("wt-n").textContent = nf(n);
    lit = new Set(n ? [0, ...ask("best").map(x => x[0])] : [0]);
    $("wt-step").disabled = $("wt-one").disabled = $("wt-run").disabled = n >= END;
  }
  function look(id) {
    selected = id;
    const p = ask("position", id);
    drawBoard(p.board, p.marks);
    drawRows(ask("rows", id));
  }
  function pick(id) {
    if (steps.length) return;                    /* an iteration is being followed: its own choices stay on screen */
    stop();
    clearInterval(film);
    look(id);
    drawTree(false, false, lit);
  }
  const played = () => ask("best").map(([, v, kind]) => name({ v, kind })).join(", ");

  function follow() {
    const t = ask("follow"), fresh = new Set(t.path.filter(id => id >= t.known)), old = t.path.filter(id => id < t.known);
    const parent = id => id === t.path[0] ? 0 : t.path[t.path.indexOf(id) - 1];
    const after = c => t.path[t.path.indexOf(c.node) + 1];      /* the node that this choice leads to */
    const info = new Map(ask("tree", LINES, 99, 1, 1).map(([id, , v, , , side, kind]) => [id, { v, side, kind }]));
    const show = (upTo, isNew, isOld) => drawTree(true, isOld, new Set([0, ...t.path.slice(0, t.path.indexOf(upTo) + 1)]), isNew);
    const hidden = new Set(fresh);
    for (const c of t.choices) {
      const to = after(c), x = info.get(to);
      steps.push(() => {
        const p = ask("position", c.node);
        selected = c.node;
        show(c.node, hidden, true);
        drawBoard(p.board, p.marks.concat(x.kind === "c" ? [] : [[x.kind, x.v]]));
        drawRows({ ...c, kind: x.kind, side: x.side }, c.chosen);
        say(`Go down. ${x.side ? "White" : "Black"}: ${QUESTION[x.kind]} ` + (c.fresh ? `A new square, drawn at random: ${value(x.kind, x.v)}.` : `The best score is that of “${value(x.kind, x.v)}”.`)
          + (fresh.has(to) ? " It is not in the tree yet." : ""));
      });
    }
    if (fresh.size) steps.push(() => {
      const [a, ...rest] = [...fresh].map(id => name(info.get(id)));
      const last = t.path[t.path.length - 1];
      selected = last;
      show(last, fresh, true);
      drawBoard(t.film[0] || ask("position", last).board);
      $("wt-rows").innerHTML = "";
      say(`Add “${a}” to the tree. ` + (rest.length ? `Nothing is known of what follows, so the rest of the turn is drawn at random: ${rest.join(", ")}.` : "Its turn is complete."));
    });
    steps.push(() => {
      let i = 0;
      const end = `${t.result === 1 ? "Black wins" : t.result ? "A draw" : "White wins"}.`;
      say("Finish the game at random, cards included…");
      const over = () => { clearInterval(film); drawBoard(t.film[t.film.length - 1]); say(`Finish the game at random, cards included: ${t.film.length - 1} turns. ${end}`); };
      if (slow.matches || !t.film.length) { over(); return; }
      film = setInterval(() => { if (++i >= t.film.length - 1) over(); else drawBoard(t.film[i]); }, 90);
    });
    steps.push(() => {
      ready();
      selected = 0;
      drawTree(true, false, new Set([0, ...t.path]));
      drawRows(ask("rows", 0));
      const p = ask("position", 0); drawBoard(p.board);
      say(`Go back up: one more visit for each node of the path, and one more win for those of ${t.result === 1 ? "Black" : t.result ? "nobody (half a win each)" : "White"}.`);
    });
  }
  function next() {
    clearInterval(film);
    if (!steps.length) follow();
    steps.shift()();
  }
  function settle() {                            /* the tree between two iterations, with the action it would play */
    clearInterval(film);
    steps = [];
    ready();
    look(0);
    drawTree(false, false, lit);
    const n = run(0);
    say(n ? (n >= END ? "The end. The action played, the most visited at each step: " : "If the search stopped here, it would play: ") + played() + "."
          : "The tree is empty: only the position. Black is to move.");
  }
  function stop() { clearInterval(playing); playing = 0; $("wt-run").textContent = "Run ▶▶"; }
  $("wt-step").addEventListener("click", () => { stop(); next(); });
  $("wt-one").addEventListener("click", () => { stop(); if (!steps.length) run(1); settle(); });
  $("wt-run").addEventListener("click", () => {
    if (playing) { stop(); settle(); return; }
    $("wt-run").textContent = "Pause ❚❚";
    playing = setInterval(() => {                /* faster and faster: the tree changes less and less */
      const n = run(0);
      run(Math.min(END - n, 1 + Math.floor(n / 15)));
      settle();
      if (run(0) >= END) stop();
    }, 160);
  });
  $("wt-again").addEventListener("click", () => { stop(); start(); settle(); });
  start(); settle();
});
