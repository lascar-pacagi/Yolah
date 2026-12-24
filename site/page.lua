-- The top and the bottom of every page, in its language: the name of the site, the links
-- between the pages, and the link to the same page in the other language.
local TEXT = {
  en = { subtitle = "A new board game and its artificial players, by Pascal Garcia", sponsor = "Buy me a coffee", other = "Français", dark = "Dark mode", light = "Light mode",
    links = { {"Rules", "rules.qmd"}, {"Application", "features.qmd"}, {"Download", "download.qmd"}, {"Book", "book.qmd"}, {"Contribute", "contribute.qmd"} },
    app = { {"Overview", "features.qmd"}, {"Puzzles", "puzzles.qmd"}, {"Campaign", "campaign.qmd"}, {"The Exploit", "score.qmd"} },
    foot = { {"News", "index.qmd#news"}, {"Report a bug", "contribute.qmd#report-a-bug"}, {"Send a puzzle", "contribute.qmd#send-a-puzzle"}, {"Credits", "credits.qmd"} }, source = "Source code" },
  fr = { subtitle = "Un nouveau jeu de plateau et ses joueurs artificiels, par Pascal Garcia", sponsor = "Petit café", other = "English", dark = "Mode sombre", light = "Mode clair",
    links = { {"Règles", "rules.qmd"}, {"Application", "features.qmd"}, {"Télécharger", "download.qmd"}, {"Livre", "book.qmd"}, {"Contribuer", "contribute.qmd"} },
    app = { {"Présentation", "features.qmd"}, {"Puzzles", "puzzles.qmd"}, {"Campagne", "campaign.qmd"}, {"L'Exploit", "score.qmd"} },
    foot = { {"Nouvelles", "index.qmd#nouvelles"}, {"Signaler un bug", "contribute.qmd#signaler-un-bug"}, {"Envoyer un puzzle", "contribute.qmd#envoyer-un-puzzle"}, {"Crédits", "credits.qmd"} }, source = "Code source" },
}

-- Light or dark: as the system, unless the reader has chosen. Read in the head, before the page is drawn.
local THEME = [[<script>
(() => {
  const root = document.documentElement, system = matchMedia('(prefers-color-scheme: dark)');
  const now = () => root.dataset.theme || (system.matches ? 'dark' : 'light');
  const label = () => document.querySelectorAll('.theme').forEach(b => {
    b.textContent = now() === 'dark' ? '☀' : '☾';
    b.title = b.dataset[now()];
    b.setAttribute('aria-label', b.title);
  });
  try { const t = localStorage.getItem('theme'); if (t === 'dark' || t === 'light') root.dataset.theme = t; } catch { }
  document.addEventListener('DOMContentLoaded', label);
  system.addEventListener('change', label);
  document.addEventListener('click', e => {
    if (!e.target.closest('.theme')) return;
    const t = now() === 'dark' ? 'light' : 'dark', same = t === (system.matches ? 'dark' : 'light');
    if (same) delete root.dataset.theme; else root.dataset.theme = t;
    try { if (same) localStorage.removeItem('theme'); else localStorage.setItem('theme', t); } catch { }
    label();
  });
})();
</script>]]

function Pandoc(doc)
  quarto.doc.include_text("in-header", THEME)
  local path = quarto.doc.input_file:gsub("\\", "/")
  local file = path:match("([^/]+)$")
  local folder = path:match("/site/(.*)[^/]*$"):match("^(.*/)") or ""   -- "", "fr/", "book/" or "fr/book/"
  local lang = folder:match("^fr/") and "fr" or "en"
  local book = folder:match("book/$") and "book/" or ""
  local t, dir = TEXT[lang], lang == "fr" and "/fr/" or "/"
  local function row(links)
    local out = pandoc.Inlines{}
    for i, l in ipairs(links) do
      if i > 1 then out:extend{ pandoc.Str("\u{a0}·"), pandoc.Space() } end
      out:insert(l[2] == file and book == "" and pandoc.Strong(l[1]) or pandoc.Link(l[1], l[2]:match("^http") and l[2] or dir .. l[2]))
    end
    return out
  end
  local home = file == "index.qmd" and book == ""
  local name = home and pandoc.Header(1, "Yolah") or pandoc.Para{ pandoc.Link("Yolah", dir .. "index.qmd") }
  local other = pandoc.Link(t.other, (lang == "fr" and "/" or "/fr/") .. book .. file)
  -- the heart of GitHub Sponsors (Octicons "heart-fill", MIT licence)
  local heart = pandoc.RawInline("html", '<svg class="heart" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M7.655 14.916v-.001h-.002l-.006-.003-.018-.01a22.066 22.066 0 0 1-3.744-2.584C2.045 10.731 0 8.35 0 5.5 0 2.836 2.086 1 4.25 1 5.797 1 7.153 1.802 8 3.02 8.847 1.802 10.203 1 11.75 1 13.914 1 16 2.836 16 5.5c0 2.85-2.044 5.231-3.886 6.818a22.094 22.094 0 0 1-3.433 2.414 7.152 7.152 0 0 1-.31.17l-.018.01-.008.004a.75.75 0 0 1-.69 0Z"/></svg>')
  local sponsor = pandoc.Link({ heart, pandoc.Str(t.sponsor) }, "https://github.com/sponsors/lascar-pacagi", "", { class = "sponsor" })
  local theme = pandoc.RawInline("html", '<button type="button" class="theme" data-light="' .. t.dark .. '" data-dark="' .. t.light .. '"></button>')
  local top = pandoc.Div({ pandoc.Div({ name }, { class = "site-name" }), pandoc.Div({ pandoc.Plain{ theme, other, sponsor } }, { class = "corner" }), pandoc.Para{ pandoc.Emph(t.subtitle) },
    pandoc.Div({ pandoc.Plain(row(t.links)) }, { class = "links", role = "navigation" }) }, { class = "masthead" })
  local foot = pandoc.List(t.foot)
  foot:insert{ t.source, "https://github.com/lascar-pacagi/Yolah" }
  doc.blocks:insert(1, top)
  if not home then doc.blocks:insert(2, pandoc.Header(1, doc.meta.title)) end
  for _, l in ipairs(t.app) do   -- the pages about the application are linked together
    if l[2] == file and book == "" then doc.blocks:insert(3, pandoc.Div({ pandoc.Plain(row(t.app)) }, { class = "links", role = "navigation" })) end
  end
  doc.blocks:insert(pandoc.Div({ pandoc.Plain(row(foot)) }, { class = "links foot" }))
  -- the boards and the calculator, loaded only by the pages that have one
  local root = folder == "" and "./" or folder:gsub("[^/]+/", "../")
  local html = pandoc.utils.stringify(pandoc.Pandoc(doc.blocks):walk{ RawBlock = function(b) return pandoc.Para(b.text) end })
  if book ~= "" then   -- the interactive additions to the book
    doc.blocks:insert(pandoc.RawBlock("html", '<script type="module" src="' .. root .. 'js/book.js"></script>'))
  end
  for mark, script in pairs{ ["data-board"] = "boards", ["data-exploit"] = "exploit" } do
    if html:find(mark, 1, true) then
      doc.blocks:insert(pandoc.RawBlock("html", '<script type="module" src="' .. root .. "js/" .. script .. '.js"></script>'))
    end
  end
  return doc
end
