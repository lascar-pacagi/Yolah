-- The top and the bottom of every page, in its language: the name of the site, the links
-- between the pages, and the link to the same page in the other language.
local TEXT = {
  en = { subtitle = "A new board game and its artificial players, by Pascal Garcia", sponsor = "Sponsor", other = "Français",
    links = { {"Rules", "rules.qmd"}, {"Application", "features.qmd"}, {"Download", "download.qmd"}, {"Book", "book.qmd"}, {"Contribute", "contribute.qmd"} },
    app = { {"Overview", "features.qmd"}, {"Puzzles", "puzzles.qmd"}, {"Campaign", "campaign.qmd"}, {"The Exploit", "score.qmd"} },
    foot = { {"News", "index.qmd#news"}, {"Report a bug", "contribute.qmd#report-a-bug"}, {"Send a puzzle", "contribute.qmd#send-a-puzzle"}, {"Credits", "credits.qmd"} }, source = "Source code" },
  fr = { subtitle = "Un nouveau jeu de plateau et ses joueurs artificiels, par Pascal Garcia", sponsor = "Soutenir", other = "English",
    links = { {"Règles", "rules.qmd"}, {"Application", "features.qmd"}, {"Télécharger", "download.qmd"}, {"Livre", "book.qmd"}, {"Contribuer", "contribute.qmd"} },
    app = { {"Présentation", "features.qmd"}, {"Puzzles", "puzzles.qmd"}, {"Campagne", "campaign.qmd"}, {"L'Exploit", "score.qmd"} },
    foot = { {"Nouvelles", "index.qmd#nouvelles"}, {"Signaler un bug", "contribute.qmd#signaler-un-bug"}, {"Envoyer un puzzle", "contribute.qmd#envoyer-un-puzzle"}, {"Crédits", "credits.qmd"} }, source = "Code source" },
}

function Pandoc(doc)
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
  local sponsor = pandoc.Link("♥ " .. t.sponsor, dir .. "support.qmd", "", { class = "sponsor" })
  local top = pandoc.Div({ pandoc.Div({ name }, { class = "site-name" }), pandoc.Div({ pandoc.Plain{ other, sponsor } }, { class = "corner" }), pandoc.Para{ pandoc.Emph(t.subtitle) },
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
