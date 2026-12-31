
/* 6.3 a whole draft, turn by turn (DRAFT: draft_example.txt) */
(function () {
  let at = 0;
  const names = { A: "Player A", B: "Player B" };
  function render() {
    const end = at === DRAFT.turns.length, turn = DRAFT.turns[at];
    $("wd-t").textContent = end ? "The two hands" : `Turn ${at + 1} of ${DRAFT.turns.length}`;
    for (const side of ["A", "B"]) {
      const bought = DRAFT.turns.slice(0, at).map(t => t.pick[side]).filter(c => c && c !== "pass");
      let h = `<b>${names[side]}</b>` + (end ? "" : ` · ${turn.credit[side]} points left`) + `<p>${bought.length ? "Hand: " + bought.join(", ") : "No card yet"}</p>`;
      if (!end && turn.rows[side].length) {
        const pick = turn.pick[side], rows = turn.rows[side];
        h += "<table><tr><th>card</th><th>price</th><th>score</th><th>games</th></tr>"
          + rows.map(([c, price, score, games]) => `<tr${c === pick ? ' class="on"' : ""}><td>${c}</td><td>${price}</td><td>${score.toFixed(1)} %</td><td>${games}</td></tr>`).join("") + "</table>"
          + `<p>Buys: <b>${pick}</b>${rows.some(r => r[0] === pick) ? "" : " (not among the five best scores)"}</p>`;
      } else if (!end) h += "<p>Has finished.</p>";
      $("wd-" + side).innerHTML = h;
    }
    $("wd-say").textContent = end ? `The real games between these two hands, with 20 000 iterations a move: A scores ${DRAFT.points} out of ${DRAFT.games}.` : "";
    $("wd-prev").disabled = at === 0; $("wd-next").disabled = end;
  }
  $("wd-prev").addEventListener("click", () => { at--; render(); });
  $("wd-next").addEventListener("click", () => { at++; render(); });
  render();
})();
