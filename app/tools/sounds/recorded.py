"""
recorded.py — a page to choose among recorded sounds (Kenney's CC0 packs: Music Jingles,
Impact Sounds, Casino Audio), the user's choice after the synthesized candidates
(2026-12-04): a role for each jingle (victory, defeat, draw), a sound for the pieces.

    python3 recorded.py KENNEY_DIR     KENNEY_DIR holds the unpacked packs (music-jingles/,
                                       impact-sounds/, casino-audio/); writes recorded/ with
                                       a copy of the sounds and index.html (not kept in git)
"""
import html
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "recorded")

PAGE = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>/*TITLE*/</title>
<style>
:root { --bg:#f4f5f8; --panel:#fff; --ink:#18202b; --ink2:#536072; --rule:#dde2e9; --accent:#2c5fd6; --v:#1f8a4c; --d:#c2412d; --n:#8a6d1f; }
@media (prefers-color-scheme: dark) { :root { --bg:#0f141b; --panel:#171e28; --ink:#e3e8ef; --ink2:#9aa6b6; --rule:#2a3442; --accent:#86a6ff; --v:#5bd08c; --d:#ef6f5a; --n:#e0b84f; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,"Segoe UI",sans-serif; padding:0 16px 90px; }
main { max-width: 1000px; margin: 0 auto; }
h1 { font-size: 28px; margin: 28px 0 4px; }
.lede { color: var(--ink2); max-width: 72ch; }
section { background:var(--panel); border:1px solid var(--rule); border-radius:12px; padding:14px 16px; margin:16px 0; }
h2 { font-size:18px; margin:0 0 4px; } .sub { color:var(--ink2); font-size:13.5px; margin:0 0 10px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:8px; }
.item { border:1.5px solid var(--rule); border-radius:10px; padding:8px 10px; display:flex; flex-direction:column; gap:6px; }
.item.has { border-color: var(--accent); }
.row { display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
.name { font-weight:600; font-size:13.5px; flex:1; }
button { font:inherit; font-size:13px; border-radius:8px; border:1px solid var(--rule); background:var(--bg); color:var(--ink); padding:4px 10px; cursor:pointer; }
button.play.on { background:var(--accent); color:#fff; border-color:var(--accent); }
button.role { min-width: 30px; }
button.role.v.sel { background:var(--v); color:#fff; border-color:var(--v); }
button.role.d.sel { background:var(--d); color:#fff; border-color:var(--d); }
button.role.n.sel { background:var(--n); color:#fff; border-color:var(--n); }
button.role.m.sel { background:var(--accent); color:#fff; border-color:var(--accent); }
textarea { width:100%; font:inherit; font-size:14px; border:1px solid var(--rule); border-radius:8px; background:var(--bg); color:var(--ink); padding:8px 10px; min-height:44px; }
.bar { position:sticky; bottom:0; background:var(--bg); padding:10px 0; border-top:1px solid var(--rule); display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
.bar .primary { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:650; padding:8px 18px; }
#state { color: var(--ink2); font-size: 13.5px; } #done { color: var(--v); font-weight: 600; }
#summary { display:none; min-height:140px; font-family: ui-monospace, Consolas, monospace; font-size:13px; }
</style></head><body><main>
<h1>/*TITLE*/</h1>
<p class="lede">/*LEDE*/</p>
<div id="cats"></div>
<section><h2>Remarques</h2><textarea id="general" placeholder="Ce qui te plaît, ce qui manque…"></textarea></section>
<div class="bar"><button class="primary" id="copy">Copier mes choix</button><span id="state"></span><span id="done"></span></div>
<textarea id="summary" readonly></textarea>
</main><script>
const DATA = /*DATA*/null;
const KEY = "/*KEY*/";
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const ROLES = /*ROLES*/null;
let cur = null, curBtn = null;
function play(file, btn) {
  if (cur) { cur.pause(); cur.currentTime = 0; } if (curBtn) curBtn.classList.remove("on");
  cur = new Audio(file); curBtn = btn; btn.classList.add("on");
  cur.onended = () => btn.classList.remove("on"); cur.play().catch(() => btn.classList.remove("on"));
}
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x) e.textContent = x; return e; };
function render() {
  const root = document.getElementById("cats"); root.innerHTML = "";
  DATA.forEach(cat => {
    const sec = el("section"); sec.appendChild(el("h2", null, cat.title)); if (cat.sub) sec.appendChild(el("p", "sub", cat.sub));
    const grid = el("div", "grid");
    cat.items.forEach(it => {
      const card = el("div", "item" + (Object.values(st).includes(it.id) ? " has" : ""));
      const r1 = el("div", "row"); const pb = el("button", "play", "▶"); pb.onclick = () => play(it.file, pb);
      r1.appendChild(pb); r1.appendChild(el("span", "name", it.label)); card.appendChild(r1);
      const r2 = el("div", "row");
      cat.roles.forEach(k => {
        const b = el("button", "role " + k + (st[k] === it.id ? " sel" : ""), k === "m" ? "Pièce" : k.toUpperCase());
        b.title = ROLES[k];
        b.onclick = () => { st[k] = st[k] === it.id ? undefined : it.id; save(); render(); };
        r2.appendChild(b);
      });
      card.appendChild(r2); grid.appendChild(card);
    });
    sec.appendChild(grid); root.appendChild(sec);
  });
  const lab = id => { for (const c of DATA) for (const i of c.items) if (i.id === id) return `${i.label} (${c.title})`; return "—"; };
  document.getElementById("state").textContent = Object.keys(ROLES).map(k => `${ROLES[k]} : ${st[k] ? lab(st[k]) : "—"}`).join(" · ");
  const g = document.getElementById("general"); g.value = st._general || ""; g.oninput = () => { st._general = g.value; save(); };
}
document.getElementById("copy").onclick = async () => {
  const lab = id => { for (const c of DATA) for (const i of c.items) if (i.id === id) return `${i.label} — ${c.title} (${i.id})`; return "pas choisi"; };
  const text = ["Mes choix de sons enregistrés :"].concat(Object.keys(ROLES).map(k => `- ${ROLES[k]} : ${st[k] ? lab(st[k]) : "pas choisi"}`))
    .concat(st._general ? [`- Remarques : ${st._general.trim()}`] : []).join("\n");
  const out = document.getElementById("summary"), done = document.getElementById("done");
  out.value = text; out.style.display = "block";
  try { await navigator.clipboard.writeText(text); done.textContent = "Copié : colle-le à Claude."; } catch (e) { out.select(); done.textContent = "Copie le texte ci-dessous (Ctrl+C)."; }
};
render();
</script></body></html>
"""

STYLES = [("8-Bit jingles", "Jingles 8 bits"), ("Hit jingles", "Jingles « hit » (orchestre, percussions)"), ("Pizzicato jingles", "Jingles pizzicato (cordes pincées)"),
          ("Sax jingles", "Jingles saxophone"), ("Steel jingles", "Jingles steel drum")]
MOVES = [("impact-sounds", ["impactWood_light", "impactWood_medium", "impactWood_heavy", "impactPlank_medium", "impactSoft_medium", "impactGeneric_light",
                            "impactPlate_light", "footstep_wood"]),
         ("casino-audio", ["chip-lay", "chips-stack", "card-place", "card-slide", "die-throw"])]
MOVE_NAMES = {"impactWood_light": "bois, léger", "impactWood_medium": "bois, moyen", "impactWood_heavy": "bois, lourd", "impactPlank_medium": "planche",
              "impactSoft_medium": "choc doux", "impactGeneric_light": "choc léger", "impactPlate_light": "assiette, léger", "footstep_wood": "pas sur du bois",
              "chip-lay": "jeton posé", "chips-stack": "jetons empilés", "card-place": "carte posée", "card-slide": "carte qui glisse", "die-throw": "dé lancé"}


def write_page(path, data, title, key, lede):
    """The page: sections of sounds, each with its role buttons (data: [{title, sub, roles, items}])."""
    roles = {k: v for k, v in {"v": "Victoire", "d": "Défaite", "n": "Match nul", "m": "Déplacement des pièces"}.items()
             if any(k in c["roles"] for c in data)}
    page = PAGE.replace("/*ROLES*/null", json.dumps(roles, ensure_ascii=False)).replace("/*TITLE*/", title).replace("/*LEDE*/", lede).replace("/*KEY*/", key)
    with open(path, "w", encoding="utf-8") as fo:
        fo.write(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))


def main():
    src = sys.argv[1]
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    data = []
    for folder, title in STYLES:
        d = os.path.join(src, "music-jingles", "Audio", folder)
        items = []
        for f in sorted(os.listdir(d)):
            shutil.copy(os.path.join(d, f), os.path.join(OUT, f))
            items.append({"id": f[:-4], "label": f[:-4].replace("jingles_", "").replace("STEEL", "Steel ").replace("SAX", "Sax ").replace("PIZZI", "Pizzicato ").replace("HIT", "Hit ").replace("NES", "8 bits "), "file": f})
        data.append({"title": title, "sub": "", "roles": ["v", "d", "n"], "items": items})
    items = []
    for pack, prefixes in MOVES:
        d = os.path.join(src, pack, "Audio")
        for p in prefixes:
            for f in sorted(x for x in os.listdir(d) if x.startswith(p))[:3]:
                shutil.copy(os.path.join(d, f), os.path.join(OUT, f))
                num = f[len(p):-4].strip("_-")
                items.append({"id": f[:-4], "label": f"{MOVE_NAMES[p]} {int(num) + (0 if pack == 'impact-sounds' else 0) if num.isdigit() else num}", "file": f})
    data.append({"title": "Déplacement des pièces", "sub": "Pour comparer avec le son actuel (« grave et plus net »), qui reste si rien ne te plaît ici.", "roles": ["m"], "items": items})
    write_page(os.path.join(OUT, "index.html"), data, "Sons enregistrés", "yolah-recorded-v1",
               "Des sons enregistrés, libres de droits (Kenney, CC0). Pour chaque jingle, clique <b>V</b> (victoire), <b>D</b> (défaite) ou <b>N</b> (nul) "
               "s'il te va pour ce moment : un seul jingle par moment, cliquer ailleurs déplace le choix. Pour les pièces, clique <b>Pièce</b> sur le son "
               "qui te plaît. Puis « Copier mes choix » et colle le texte à Claude.")
    print(os.path.join(OUT, "index.html"), sum(len(c["items"]) for c in data), "sounds")


if __name__ == "__main__":
    main()
