
/* 3.3 Search::by_puct, line by line, on a small node */
(function () {
  const NAME = ["no card", "Meteors", "Cage", "Zugzwang"], CHOICES = [0, 2560, 2816, 7424], PRIOR = [0.85, 0.05, 0.05, 0.05];
  const KIDS = [{ v: 0, n: 20, w: 12, at: 0 }, { v: 2560, n: 3, w: 2, at: 1 }, { v: 7424, n: 1, w: 0, at: 3 }];   // the children, sorted by choice (v); at: their column
  const N = 24, mean = 14 / 24, root = Math.sqrt(N + 1), f = x => x.toFixed(3);

  /* the steps: the lines of the code, what to say, and the variables after them */
  const steps = [];
  const st = { i: -1, x: 0, u: [], best: null, chosen: null };
  const add = (lines, say) => steps.push({ lines, say, ...st, u: [...st.u] });
  add([2], "What the function receives. Top: the possible choices and the share each one gets (prior). Bottom: what the tree already knows. Cage has no child: it has never been tried. The function must return a place in the list, i, from 0 to 3.");
  add([3], `Two numbers used for every choice. rootN = √(24 visits + 1) = ${root}. mean = the share of games won at this node, all choices together: (12 + 2 + 0) wins / 24 games = ${f(mean)}.`);
  add([4, 5], "Nobody is in front yet: best is a huge negative number, so the first choice will beat it. x is the first child of the node.");
  CHOICES.forEach((v, i) => {
    st.i = i;
    const from = st.x;
    while (st.x < KIDS.length && KIDS[st.x].v < v) st.x++;
    const k = KIDS[st.x], known = !!k && k.v === v, n = known ? k.n : 0, Q = known ? k.w / k.n : mean, more = 0.7 * PRIOR[i] * root / (1 + n);
    const moved = from === st.x ? "x does not move. " : `x moves on: ${KIDS[from].v} is smaller than ${v}. `;
    add([6, 7, 8, 9], `i = ${i}, ${NAME[i]}: is there a child with choice = ${v}? ` + moved + (known ? `It has choice = ${k.v}: found, known = true, n = ${n}.` : `Now x has choice = ${k.v}, larger than ${v}: ${NAME[i]} has no child. known = false, n = 0.`));
    st.u[i] = Q + more;
    add([10, 11], (known ? `Q = w / n = ${k.w} / ${n} = ${f(Q)}. ` : `Never tried, so no Q: the mean of the node is used, ${f(Q)}, “neither better nor worse than the rest”. `)
      + `Second term: 0.7 × ${PRIOR[i]} × ${root} / (1 + ${n}) = ${f(more)}. score = ${f(Q)} + ${f(more)} ≈ ${f(st.u[i])}.`);
    if (st.best === null || st.u[i] > st.best) {
      const old = st.best;
      st.best = st.u[i]; st.chosen = i;
      add([12], (old === null ? "The first score is always the best so far" : `${f(st.best)} is larger than best, ${f(old)}`) + `: best = ${f(st.best)}, chosen = ${i} (${NAME[i]}).`);
    } else add([12, 13], `${f(st.u[i])} is smaller than best, ${f(st.best)}: nothing changes, ${NAME[st.chosen]} stays in front.`);
  });
  st.i = -1;
  add([15], `The answer: ${st.chosen}, ${NAME[st.chosen]}. It was never tried, but its second term is not divided yet: the AI goes and looks. This iteration will give it its first visit, and its second term will be halved.`);

  const pre = document.querySelector("#w-puct pre");
  let at = 0;
  function render() {
    const s = steps[at], X = q => 100 + q * 190;
    let g = T(8, 40, "choices", "dg-lbl") + T(8, 57, "and prior", "dg-lbl") + T(8, 128, "the tree", "dg-lbl") + T(8, 206, "score", "dg-lbl");
    NAME.forEach((name, i) => {
      g += `<rect x="${X(i)}" y="18" width="150" height="50" rx="6" style="fill:${s.i === i ? "var(--accent-soft)" : "var(--paper)"};stroke:${s.i === i ? "var(--accent)" : "var(--rule)"};stroke-width:${s.i === i ? 2.5 : 1.2}"/>`
        + T(X(i) + 75, 39, `i = ${i}: ${name}`, "dg-t", "middle") + T(X(i) + 75, 57, `choice ${CHOICES[i]}, prior ${PRIOR[i]}`, "dg-s", "middle");
      if (s.u[i] !== undefined) g += T(X(i) + 75, 206, f(s.u[i]) + (s.chosen === i ? "  best" : ""), s.chosen === i ? "dg-t" : "dg-m", "middle");
    });
    KIDS.forEach((k, i) => {
      g += `<rect x="${X(k.at)}" y="100" width="150" height="50" rx="6" style="fill:var(--white-soft);stroke:var(--white-pc);stroke-width:1.2"/>`
        + T(X(k.at) + 75, 121, `choice = ${k.v}`, "dg-t", "middle") + T(X(k.at) + 75, 139, `n = ${k.n} visits, w = ${k.w} wins`, "dg-s", "middle");
      if (i) g += A(X(KIDS[i - 1].at) + 150, 125, X(k.at), 125);
    });
    if (at > 1 && at < steps.length - 1) g += T(X(KIDS[s.x].at) + 75, 169, "▲ x", "dg-t", "middle");
    $("wp-svg").innerHTML = g;
    $("wp-n").textContent = `${at + 1} of ${steps.length}`;
    $("wp-say").textContent = s.say;
    pre.querySelectorAll("i").forEach(e => e.remove());
    s.lines.forEach(l => { const bar = document.createElement("i"); bar.style.top = `calc(10px + ${l - 1} * 1.55em)`; pre.prepend(bar); });
    $("wp-prev").disabled = at === 0; $("wp-next").disabled = at === steps.length - 1;
  }
  $("wp-prev").addEventListener("click", () => { at--; render(); });
  $("wp-next").addEventListener("click", () => { at++; render(); });
  render();
})();
