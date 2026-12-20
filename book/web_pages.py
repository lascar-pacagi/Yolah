#!/usr/bin/env python3
"""Makes the pages of the book for the site, in English and in French.

    book.tex     ->  site/book/*.qmd
    book-fr.tex  ->  site/fr/book/*.qmd      (book-fr.tex: french.py)

The text, the numbers and the colours of the code are those of the PDF: book.tex
stays the only source, and these pages are never edited by hand. The numbers are
compared with those that LaTeX wrote in the .aux file (make pdf, make pdf-fr).
Only the LaTeX that the book uses is known: an unknown command is an error.

Every figure, table and listing has its label as id (tab:bitboard_indices ->
#tab-bitboard_indices), where a script of the site can add something interactive.
"""
import html
import re
import subprocess
import sys
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

HERE = Path(__file__).resolve().parent
SITE = HERE.parent / "site"

# A page starts at each of these headings: (number, name of the page).
PAGES = [("1", "introduction"), ("2", "engine"), ("2.2", "game-over"), ("2.3", "magic-hashing"), ("2.3.2", "magic-bitboards"),
         ("2.3.3", "moves"), ("2.4", "tests"), ("2.4.3", "performance"), ("2.5", "code"), ("3", "players")]
WORDS = {
    "en": dict(figure="Figure", table="Table", listing="Listing", sep=": ", toc="Contents", acronyms="Acronyms", bibliography="Bibliography",
               references="References", important="Important", next="Next", prev="Previous", to_come="to come",
               title="Yolah Board Game", subtitle="Building a Two-Player Perfect-Information Game and Artificial Players",
               source="The PDF", pdf="yolah-book.pdf"),
    "fr": dict(figure="Figure", table="Table", listing="Listing", sep=" – ", toc="Table des matières", acronyms="Acronymes", bibliography="Bibliographie",
               references="Références", important="Important", next="Suite", prev="Précédent", to_come="à venir",
               title="Le jeu Yolah", subtitle="Construire un jeu à deux joueurs à information parfaite et des joueurs artificiels",
               source="Le PDF", pdf="yolah-livre.pdf"),
}
SYMBOLS = {"cdot": "·", "ast": "∗", "blacksquare": "■", "bullet": "●", "circ": "○", "times": "×", "approx": "≈", "ldots": "…", "quad": " ",
           "smiley": "☺", "textasciitilde": "~", "copyright": "©"}
COLORS = {"gray": (128, 128, 128), "lightgray": (191, 191, 191), "yellow": (255, 255, 0), "red": (255, 0, 0), "orange": (255, 128, 0),
          "blue": (0, 0, 255), "black": (0, 0, 0), "white": (255, 255, 255)}
IGNORED = {"centering", "hfill", "small", "footnotesize", "noindent", "clearpage", "appendix", "hline", "backmatter", "mainmatter", "arraybackslash"}
IGNORED_1 = {"vspace", "vspace*", "cline", "hspace"}


def color(spec):
    """xcolor's mixes: gray!10 is 10 % of gray in white, blue!70!black 70 % of blue in black."""
    name, *rest = spec.split("!")
    c = COLORS[name]
    if rest:
        p, other = int(rest[0]) / 100, COLORS[rest[1] if len(rest) > 1 else "white"]
        c = tuple(round(p * a + (1 - p) * b) for a, b in zip(c, other))
    return "#%02x%02x%02x" % c


def group(s, i, a="{", b="}"):
    """The group that starts at s[i], and the index after it."""
    assert s[i] == a, s[i - 40:i + 40]
    depth, j = 0, i
    while True:
        if s[j] == "\\":
            j += 2
            continue
        depth += (s[j] == a) - (s[j] == b)
        j += 1
        if not depth:
            return s[i + 1:j - 1], j


def split_top(s, what):
    """Splits at `what`, outside the groups and the environments."""
    out, start, depth, i = [], 0, 0, 0
    while i < len(s):
        if depth == 0 and s.startswith(what, i) and not (what == "\\item" and s[i + 5:i + 6].isalpha()):
            out.append(s[start:i])
            i += len(what)
            start = i
            continue
        if s.startswith("\\begin{", i): depth += 1
        elif s.startswith("\\end{", i): depth -= 1
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "{": depth += 1
        elif s[i] == "}": depth -= 1
        i += 1
    return out + [s[start:]]


def without_comments(s):
    """LaTeX's comments go; the % of the code stays."""
    out, inside = [], None
    for l in s.split("\n"):
        if not inside:
            if l.lstrip().startswith("%"):
                continue
            l = re.sub(r"(?<!\\)%.*", "", l) if "\\mintinline" not in l else l
            if m := re.search(r"\\begin\{(minted|verbatim)\}", l):
                inside = m[1]
        if inside and f"\\end{{{inside}}}" in l:
            inside = None
        out.append(l)
    return "\n".join(out)


class Book:
    def __init__(self, tex, lang, pages):
        self.lang, self.w, self.pages = lang, WORDS[lang], pages   # pages: label -> page, found by a first pass
        self.labels, self.where, self.toc, self.empty = {}, {}, [], []
        self.n = dict(chapter=0, section=0, subsection=0, figure=0, table=0, listing=0, sub=0, note=0)
        self.notes, self.cites, self.used, self.current = [], [], [], ""
        self.page, self.out, self.tt, self.depth = None, {}, False, 0
        self.acronyms = {k: (a, b) for k, a, b in re.findall(r"\\newacronym\{(\w+)\}\{(\w+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", tex)}
        body = tex[tex.index(r"\mainmatter"):tex.index(r"\printglossary")]
        self.kept = []
        body = re.sub(r"\\begin\{minted\}(?:\[([^]]*)\])?\{([^}]*)\}\n(.*?)\n[ \t]*\\end\{minted\}", lambda m: self.keep(self.code(m[3], m[2], m[1] or ""), True), body, flags=re.S)
        body = re.sub(r"\\begin\{verbatim\}(?:[ \t]*\n)?(.*?)\n?\\end\{verbatim\}", lambda m: self.keep(f"<pre class=\"out\"><code>{html.escape(m[1])}</code></pre>", True), body, flags=re.S)
        body = self.inline_code(body)
        self.body = body

    # ── code ──
    def keep(self, h, block=False):
        self.kept.append(h)
        return ("\x02%d\x03" if block else "\x04%d\x05") % (len(self.kept) - 1)

    def tokens(self, code, lang):
        return highlight(code, get_lexer_by_name(lang, stripnl=False, ensurenl=False, stripall=False), HtmlFormatter(nowrap=True))

    def code(self, code, lang, options):
        tab = re.search(r"tabsize=(\d+)", options)
        code = code.expandtabs(int(tab[1]) if tab else 4)
        lines = self.tokens(code, lang).rstrip("\n").split("\n") if lang != "text" else html.escape(code, False).split("\n")
        if "linenos" in options:
            first = re.search(r"firstnumber=(\d+)", options)
            start = f' style="counter-reset: line {int(first[1]) - 1}"' if first else ""
            return f'<pre class="code num"{start}><code>' + "".join(f"<span class=\"l\">{l}\n</span>" for l in lines) + "</code></pre>"
        return f'<pre class="{"out" if lang == "text" else "code"}"><code>' + "\n".join(lines) + "</code></pre>"

    def inline_code(self, s):
        out, i = [], 0
        for m in iter(lambda: re.compile(r"\\mintinline(?:\[[^]]*\])?\{([^}]*)\}").search(s, i), None):
            code, j = group(s, m.end())
            out += [s[i:m.start()], self.keep(f"<code>{self.tokens(code, m[1]).rstrip(chr(10))}</code>")]
            i = j
        return "".join(out) + s[i:]

    # ── text ──
    def typography(self, t, before):
        if self.tt:
            return html.escape(t, False).replace("~", "\u00a0")
        t = t.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”").replace("'", "’").replace("`", "‘").replace("~", "\u00a0")
        if self.lang == "fr":   # the spaces that babel adds
            t = re.sub(r"(?<=[^\s\u00a0(\[])[ \u00a0]*([;!?])(?![\w=])", "\u202f\\1", (before[-1:] or " ") + t)[1:]
            t = re.sub(r"(?<=[^\s\u00a0(\[])[ \u00a0]*:(?=[\s\u00a0]|$)", "\u00a0:", (before[-1:] or " ") + t)[1:]
            t = re.sub(r"«[ \u00a0]*", "«\u00a0", t)
            t = re.sub(r"[ \u00a0]*»", "\u00a0»", t)
        return html.escape(t, False)

    def math(self, s):
        out, i = [], 0
        while i < len(s):
            c = s[i]
            if c in "_^":
                a, j = group(s, i + 1) if s[i + 1] == "{" else (s[i + 1], i + 2)
                tag = "sub" if c == "_" else "sup"
                out.append(f"<{tag}>{self.math(a)}</{tag}>")
                i = j
            elif c == "\\":
                m = re.match(r"\\([a-zA-Z]+|.)\s*", s[i:])
                i += m.end()
                if m[1] == "frac":
                    a, i = group(s, i)
                    b, i = group(s, i)
                    out.append(f'<span class="frac"><span>{self.math(a)}</span><span>{self.math(b)}</span></span>')
                elif m[1] in ("texttt", "text"):
                    a, i = group(s, i) if s[i] == "{" else (s[i], i + 1)
                    out.append(f"<code>{self.text(a)}</code>" if m[1] == "texttt" else self.text(a))
                elif m[1] in "%,":
                    out.append("%" if m[1] == "%" else "\u202f")
                elif m[1] in SYMBOLS:
                    out.append(f" {SYMBOLS[m[1]]} " if m[1] in ("times", "approx") else SYMBOLS[m[1]])
                else:
                    raise ValueError("math: " + s)
            elif c in "{}":
                i += 1
            else:
                out.append(f"<i>{c}</i>" if c.isalpha() else {"-": "−", "=": " = ", "+": " + "}.get(c, c if c != " " else ""))
                i += 1
        return re.sub(r"  +", " ", "".join(out)).strip()

    def name(self, label):
        return label.replace(":", "-")

    def href(self, label):
        page = self.pages.get(label, "")
        if page in self.empty:
            return f"index.html#{page}"
        return f'{"" if page == self.page or not page else page + ".html"}#{self.name(label)}'

    def label(self, l):
        self.labels[l], self.where[l] = self.current, self.page

    def cite(self, key):
        if key not in self.cites:
            self.cites.append(key)
        return f'<a href="references.html#ref-{key}">{self.cites.index(key) + 1}</a>'

    def gls(self, key):
        short, full = self.acronyms[key]
        first = key not in self.used
        if first:
            self.used.append(key)
        link = f'<a href="references.html#ac-{key}">{short}</a>'
        return f"{self.text(full)} ({link})" if first else link

    def footnote(self, s):
        self.n["note"] += 1
        n = self.n["note"]
        place = len(self.notes)
        self.notes.append(None)
        self.notes[place] = (n, self.blocks(s))
        return f'<sup class="fn"><a id="fnref-{n}" href="#fn-{n}">{n}</a></sup>'

    def text(self, s):
        """Inline LaTeX. The blocks it contains stay as \\x02…\\x03."""
        out, i, close = [], 0, []
        while i < len(s):
            c = s[i]
            if c == "\\":
                m = re.match(r"\\([a-zA-Z]+\*?|.)", s[i:], re.S)
                cmd, i = m[1], i + m.end()
                if cmd[0].isalpha():
                    i += re.match(r"[ \t]*\n?", s[i:]).end() if not s[i:i + 1] in ("{", "[") else 0
                arg = lambda: group(s, i)
                if cmd == "begin":
                    env, i = group(s, i)
                    depth, j = 1, i
                    for e in re.compile(r"\\(begin|end)\{" + re.escape(env) + r"\}").finditer(s, i):
                        depth += 1 if e[1] == "begin" else -1
                        if not depth:
                            break
                    assert not depth, env
                    out.append(self.env(env, s[i:e.start()]))
                    i = e.end()
                elif cmd in ("ref", "pageref"):
                    l, i = arg()
                    n = self.labels.get(l) or self.numbers.get(l, "?")
                    if cmd == "pageref":   # a page number means nothing here
                        out = ["".join(out).rstrip()]
                        out[0] = re.sub(r"\s*(on page|à la page|page)$", "", out[0])
                    else:
                        out.append(f'<a href="{self.href(l)}">{n}</a>')
                elif cmd == "label":
                    l, i = arg()
                    self.label(l)
                    out.append(f'<span id="{self.name(l)}"></span>' if not self.depth else "")   # a figure has its labels as ids
                elif cmd == "cite":
                    a, i = arg()
                    out.append("[" + ", ".join(self.cite(k.strip()) for k in a.split(",")) + "]")
                elif cmd == "gls":
                    a, i = arg()
                    out.append(self.gls(a))
                elif cmd == "footnote":
                    a, i = arg()
                    out.append(self.footnote(a))
                elif cmd == "url":
                    a, i = arg()
                    out.append(f'<a href="{html.escape(a)}">{html.escape(a)}</a>')
                elif cmd in ("emph", "textit", "textbf", "texttt"):
                    a, i = arg()
                    tag = {"textbf": "b", "texttt": "code"}.get(cmd, "em")
                    if cmd == "texttt":
                        old, self.tt = self.tt, True
                    out.append(f"<{tag}>{self.text(a)}</{tag}>")
                    if cmd == "texttt":
                        self.tt = old
                elif cmd == "textcolor":
                    a, i = arg()
                    b, i = group(s, i)
                    out.append(f'<span style="color:{color(a)}">{self.text(b)}</span>')
                elif cmd == "makebox":
                    i = re.compile(r"(\[[^]]*\])*").match(s, i).end()
                    a, i = group(s, i)
                    out.append(self.text(a))
                elif cmd == "raisebox":
                    _, i = arg()
                    a, i = group(s, i)
                    out.append(self.text(a))
                elif cmd == "includegraphics":
                    opt, i = group(s, i, "[", "]")
                    a, i = group(s, i)
                    w = re.search(r"width=([\d.]*)\\textwidth", opt)
                    out.append(self.block(f'<img src="{self.root}img/book/{Path(a).stem}.{"svg" if a.endswith(".pdf") else "webp"}" style="width:{round(100 * float(w[1] or 1))}%" alt="\x06">'))
                elif cmd in ("caption", "captionof"):
                    kind = self.kind
                    if cmd == "captionof":
                        kind, i = arg()
                    a, i = group(s, i)
                    out.append(self.block(self.caption(kind, a)))
                elif cmd in ("chapter", "section", "subsection"):
                    a, i = arg()
                    out.append(self.heading(cmd, a))
                elif cmd in ("ttfamily", "bfseries", "tiny", "scriptsize"):
                    tag = {"ttfamily": "code", "bfseries": "b"}.get(cmd, "small")
                    out.append(f"<{tag}>")
                    close.append(f"</{tag}>")
                    if cmd == "ttfamily":
                        self.tt = True
                elif cmd in IGNORED:
                    pass
                elif cmd in IGNORED_1:
                    _, i = arg()
                elif cmd in SYMBOLS:
                    out.append(SYMBOLS[cmd])
                elif cmd == "[":
                    j = s.index("\\]", i)
                    out.append(self.block(f'<p class="math">{self.math(s[i:j].strip())}</p>'))
                    i = j + 2
                elif cmd == "\\":
                    i += (re.match(r"\[[^]]*\]", s[i:]) or re.match("", "")).end()
                    out.append("<br>")
                elif cmd in "%&#_{}$":
                    out.append(html.escape(cmd, False))
                elif cmd in ", ":
                    out.append("\u202f" if cmd == "," else " ")
                elif cmd == "-":
                    pass
                else:
                    raise ValueError(f"unknown command \\{cmd}: …{s[max(0, i - 60):i + 60]}")
            elif c == "$":
                j = i + 1
                while s[j] != "$":
                    j += 2 if s[j] == "\\" else 1
                out.append(f'<span class="math">{self.math(s[i + 1:j])}</span>')
                i = j + 1
            elif c == "{":
                a, i = group(s, i)
                old = self.tt
                out.append(self.text(a))
                self.tt = old
            elif c in "\x02\x04":
                j = s.index("\x03" if c == "\x02" else "\x05", i)
                out.append(s[i:j + 1])
                i = j + 1
            else:
                m = re.compile(r"[^\\${}\x02\x04]+").match(s, i)
                if not m:
                    raise ValueError("stray brace: " + s[i - 60:i + 20])
                before = re.sub(r"<[^>]*>", "", "".join(out)[-200:])
                out.append(self.typography(m[0], before))
                i = m.end()
        if close and any("\x02" in x for x in out):   # a font for a block: its style has it
            out, close = [x for x in out if "</" + x[1:] not in close], []
        return "".join(out) + "".join(reversed(close))

    # ── blocks ──
    def block(self, h):
        return self.keep(h, True)

    def blocks(self, s):
        """LaTeX -> paragraphs and blocks, in HTML."""
        out = []
        for part in re.split(r"(\x02\d+\x03)", self.text(s)):
            if part.startswith("\x02"):
                out.append(part)
                continue
            for p in re.split(r"\n\s*\n", part):
                p = re.sub(r"^(\s|<br>)+|(\s|<br>)+$", "", p)
                p = re.sub(r"\s*<br>\s*", "<br>", p)
                if re.fullmatch(r'(<span id="[^"]*"></span>)+', p):   # a label alone: on the next paragraph
                    out.append(p)
                elif p:
                    out.append(f"<p>{p}</p>")
        return "\n".join(out)

    def heading(self, kind, title):
        levels = ["chapter", "section", "subsection"]
        k = levels.index(kind)
        self.n[kind] += 1
        for l in levels[k + 1:]:
            self.n[l] = 0
        if not k:
            self.n.update(figure=0, table=0, note=0)
        num = self.current = ".".join(str(self.n[l]) for l in levels[:k + 1])
        page = dict(PAGES).get(num)
        h = self.text(title)
        if page:
            self.page = page
        self.toc.append((k, num, h, self.page))
        return self.block(f'<h{k + 1} id="s-{num}"><span class="n">{num}</span> {h}</h{k + 1}>')

    def caption(self, kind, s):
        if kind == "sub":
            self.n["sub"] += 1
            letter = chr(96 + self.n["sub"])
            self.current = f'{self.n["chapter"]}.{self.n["figure"] + 1}{letter}'
            return f"<figcaption>({letter}) {self.text(s)}</figcaption>"
        self.n[kind] += 1
        self.current = str(self.n[kind]) if kind == "listing" else f'{self.n["chapter"]}.{self.n[kind]}'
        return f'<figcaption><span class="n">{self.w[kind]} {self.current}{self.w["sep"]}</span>{self.text(s)}</figcaption>'

    def env(self, env, s):
        """An environment; the labels after it have the number of the section again, as in LaTeX."""
        before, figure = self.current, env not in ("itemize", "center", "importantbox")
        self.depth += figure
        h = self.environment(env, s)
        self.depth -= figure
        self.current = before
        return h

    def environment(self, env, s):
        s = re.sub(r"^\s*(\[[^]]*\])", "", s) if env != "tabular" else s
        labels = lambda: "".join(f'<span id="{self.name(l)}"></span>' for l in re.findall(r"\\label\{([^}]*)\}", re.sub(r"\\begin\{(subfigure|minipage)\}.*?\\end\{\1\}", "", s, flags=re.S)))
        if env in ("figure", "table"):
            self.kind = env
            self.n["sub"] = 0
            ids = labels()
            return self.block(f'<figure class="{env}">{ids}{self.blocks(s)}</figure>')
        if env in ("subfigure", "minipage"):
            width, j = group(s, re.match(r"\s*(\[[^]]*\])?", s).end())
            s = s[j:]
            old = self.kind
            if env == "subfigure":
                self.kind = "sub"
            ids = labels()
            h = f'<figure class="sub" style="width:{round(100 * float(re.match(r"[\d.]+", width)[0]))}%">{ids}{self.blocks(s)}</figure>'
            self.kind = old
            return self.block(h)
        if env == "mdframed":
            return self.block(f'<figure class="listing">{labels()}{self.blocks(s)}</figure>')
        if env == "itemize":
            items = split_top(s, "\\item")[1:]
            return self.block("<ul>\n" + "\n".join(f"<li>{re.sub('^<p>(.*?)</p>', lambda m: m[1], self.blocks(x), count=1, flags=re.S)}</li>" for x in items) + "\n</ul>")
        if env == "importantbox":
            return self.block(f'<aside class="box"><p class="t">{self.w["important"]}</p>{self.blocks(s)}</aside>')
        if env == "center":
            return self.block(f'<div class="center">{self.blocks(s)}</div>')
        if env == "tabular":
            return self.table(s)
        raise ValueError("unknown environment " + env)

    def table(self, s):
        spec, j = group(s, s.index("{"))
        rows = []
        for r in split_top(s[j:], "\\\\"):
            r = re.sub(r"^\s*\[[^]]*\]", "", r)
            r = re.sub(r"\\hline|\\cline\{[^}]*\}", "", r).strip()
            if r:
                rows.append(r)
        if spec == "@{}c@{}":   # a bit and its index
            return "<br>".join(self.text(r) for r in rows)
        bits, out = spec.startswith("|c|"), []
        for r in rows:
            row = cell = ""
            if m := re.match(r"\\rowcolor\{([^}]*)\}\s*", r):
                row, r = f' style="background:{color(m[1])}"', r[m.end():]
            h = []
            for c in split_top(r, "&"):
                c, cell = c.strip(), ""
                if m := re.match(r"\\multicolumn\{(\d+)\}", c):
                    _, j = group(c, m.end())
                    c, _ = group(c, j)
                    cell = f' colspan="{m[1]}"' if m[1] != "1" else ""
                if m := re.match(r"\\cellcolor\{([^}]*)\}", c):
                    cell, c = f' style="background:{color(m[1])}"', c[m.end():]
                h.append(f"<td{cell}>{self.text(c).strip()}</td>")
            out.append(f"<tr{row}>" + "".join(h) + "</tr>")
        small = " small" if "& \\tiny 0" in s else ""
        return self.block(f'<table data-quarto-disable-processing="true" class="{"bb" + small if bits else "perf"}"><tbody>' + "\n".join(out) + "</tbody></table>")

    # ── all ──
    def run(self, numbers):
        self.numbers, self.kind = numbers, "figure"
        self.root = "../" if self.lang == "en" else "../../"
        return self.blocks_by_page(self.body)

    def blocks_by_page(self, body):
        # The footnotes are gathered page by page: a page is converted before the next one starts.
        starts, seen = [], [0, 0, 0]
        for m in re.finditer(r"\\(chapter|section|subsection)\{", body):
            k = ["chapter", "section", "subsection"].index(m[1])
            seen = seen[:k] + [seen[k] + 1] + [0] * (2 - k)
            num = ".".join(map(str, seen[:k + 1]))
            if num in dict(PAGES):
                starts.append((m.start(), dict(PAGES)[num]))
        for (a, page), (b, _) in zip(starts, starts[1:] + [(len(body), "")]):
            self.page, self.notes = page, []
            h = self.blocks(body[a:b])
            if self.notes:
                h += '\n<ol class="notes">' + "".join(f'<li id="fn-{n}" value="{n}">{t} <a href="#fnref-{n}" aria-label="↩">↩</a></li>' for n, t in self.notes) + "</ol>"
            self.out[page] = self.restore(h)
        return self.out

    def restore(self, h):
        while re.search(r"[\x02\x04]\d+[\x03\x05]", h):
            h = re.sub(r"[\x02\x04](\d+)[\x03\x05]", lambda m: self.kept[int(m[1])], h)
        # a listing and its caption are two frames in LaTeX, one figure here; its label is its id
        h = re.sub(r'<figure class="listing">((?:(?!</?figure).)*)</figure>\s*<figure class="listing">((?:<span id="[^"]*"></span>)*)(<figcaption>(?:(?!</figure>).)*)</figure>',
                   r'<figure class="listing">\2\1\3</figure>', h, flags=re.S)
        h = re.sub(r'<figure class="(\w+)"([^>]*)><span id="([^"]*)"></span>', r'<figure class="\1" id="\3"\2>', h)
        # the description of a figure is its caption
        def alts(m):
            cap = re.search(r"<figcaption>(.*?)</figcaption>", m[0], re.S)
            t = html.escape(html.unescape(re.sub(r"<[^>]*>", "", cap[1])), True) if cap else ""
            return m[0].replace("\x06", t)
        h = re.sub(r'<figure class="sub".*?</figure>', alts, h, flags=re.S)
        return re.sub(r'<figure class="figure">.*?</figure>', alts, h, flags=re.S)


# ── the bibliography ──
def bibliography(keys, lang):
    """The entries in the order of their first citation, as biblatex writes them."""
    t = (HERE / "references.bib").read_text()
    def clean(s):
        s = re.sub(r"\\url\{([^}]*)\}", r'<a href="\1">\1</a>', s)
        s = s.replace("\\textregistered", "®").replace("\\&", "&amp;").replace("{\\o}", "ø").replace("\\o{}", "ø")
        s = re.sub(r"\{?\\'\{?(\w)\}?\}?", lambda m: {"e": "é", "a": "á", "o": "ó"}[m[1]], s)
        s = re.sub(r'\{?\\"\{?(\w)\}?\}?', lambda m: {"o": "ö", "u": "ü", "a": "ä"}[m[1]], s)
        s = re.sub(r"[{}]", "", s).replace("--", "–").replace("'", "’")
        assert "\\" not in s, s
        return re.sub(r"\s+", " ", s)
    def people(s):
        n = []
        for p in re.split(r"\s+and\s+", s):
            if not p.startswith("{") and "," in p:
                p = " ".join(reversed([x.strip() for x in p.split(",", 1)]))
            n.append(clean(p))
        a = "et" if lang == "fr" else "and"
        return n[0] if len(n) == 1 else f"{n[0]} {a} {n[1]}" if len(n) == 2 else ", ".join(n[:-1]) + (f" {a} " if lang == "fr" else f", {a} ") + n[-1]
    out = []
    for key in keys:
        m = re.search(r"@(\w+)\{" + re.escape(key) + r",", t)
        body, _ = group(t, t.index("{", m.start()))
        f = {}
        for x in re.finditer(r"(\w+)\s*=\s*\{", body):
            f[x[1].lower()] = group(body, x.end() - 1)[0]
        title = clean(f["title"])
        inner = m[1] in ("article", "inproceedings", "incollection")
        parts = [people(f["author"]) if "author" in f else people(f["editor"]) + ", eds" if "editor" in f else "", f"“{title}”" if inner else f"<em>{title}</em>"]
        if inner:
            parts.append("In: <em>" + clean(f.get("journal") or f["booktitle"]) + "</em>")
        for k, how in (("edition", "{}"), ("volume", "Vol. {}"), ("number", "{}"), ("series", "{}"), ("howpublished", "{}"), ("organization", "{}"), ("institution", "{}"), ("publisher", "{}"), ("note", "{}")):
            if k in f:
                parts.append(how.format(clean(f[k])))
        parts.append(clean(f["year"]) + (", pp. " + clean(f["pages"]) if "pages" in f else ""))
        if "isbn" in f: parts.append("ISBN: " + clean(f["isbn"]))
        if "url" in f: parts.append(f'<a href="{f["url"]}">{f["url"]}</a>')
        out.append(f'<li id="ref-{key}">' + ". ".join(p.rstrip(".") for p in parts if p) + ".</li>")
    return "\n".join(out)


def is_empty(page):
    return not re.sub(r"<h1.*?</h1>|<[^>]*>|\s", "", page, flags=re.S)


def aux_numbers(name):
    t = (HERE / f"{name}.aux").read_text()
    return {l: n for l, n in re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", t) if not l.startswith("sub@")}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def page(title, body, description=None):
    q = lambda s: '"' + html.unescape(re.sub(r"<[^>]*>", "", s)).replace('"', '\\"') + '"'
    return f"---\ntitle: {q(title)}\n" + (f"description: {q(description)}\n" if description else "") + "---\n\n````{=html}\n" + body.replace("{{", "&#123;&#123;") + "\n````\n"   # {{< is a command of Quarto


def pictures(tex):
    from PIL import Image
    out = SITE / "img" / "book"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", tex[tex.index(r"\mainmatter"):])) | {"logo.png"}):
        src = next((p for p in (HERE / "figures" / f, HERE / f) if p.exists()), None)
        if not src:
            print("picture not found:", f)
            continue
        dst = out / (src.stem + (".svg" if f.endswith(".pdf") else ".webp"))
        if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
            continue
        if f.endswith(".pdf"):
            subprocess.run(["pdftocairo", "-svg", str(src), str(dst)], check=True)
        else:
            im = Image.open(src)
            im = im.convert("RGBA" if "A" in im.mode else "RGB")
            im.thumbnail((800, 800), Image.LANCZOS)
            im.save(dst, quality=82, method=6)


def build(lang):
    name = "book" if lang == "en" else "book-fr"
    tex = without_comments((HERE / f"{name}.tex").read_text())
    if lang == "en":
        pictures(tex)
    aux = aux_numbers(name)
    first = Book(tex, lang, {})
    first.run(aux)
    b = Book(tex, lang, first.where)
    b.empty = [p for p, h in first.out.items() if is_empty(h)]   # the chapters without a text yet
    pages = b.run(aux)
    wrong = [(l, n, b.labels.get(l)) for l, n in aux.items() if b.labels.get(l) != n]
    for w in wrong:
        print(f"{name}: label %s is %s in the PDF, %s here" % w)
    w = b.w
    out = SITE / ("book" if lang == "en" else "fr/book")
    toc = []
    for k, num, h, p in b.toc:
        link = f"{p}.html" + ("" if dict(PAGES).get(num) else f"#s-{num}")
        empty = p in b.empty
        toc.append(f'<li class="l{k}"{" id=" + chr(34) + p + chr(34) if empty else ""}><span class="n">{num}</span> ' + (f"{h} ({w['to_come']})" if empty else f'<a href="{link}">{h}</a>') + "</li>")
    names = [p for _, p in PAGES if p not in b.empty] + ["references"]
    titles = {p: next(f"{n} {h}" for k, n, h, q in b.toc if q == p) for p in names[:-1]}
    titles["references"] = w["references"]
    def nav(p):
        i = names.index(p)
        a = f'<a rel="prev" href="{names[i - 1]}.html">← {titles[names[i - 1]]}</a>' if i else f'<a rel="prev" href="index.html">← {w["toc"]}</a>'
        c = f'<a rel="next" href="{names[i + 1]}.html">{titles[names[i + 1]]} →</a>' if i + 1 < len(names) else ""
        return f'<nav class="pages">{a}{c}</nav>'
    pages["references"] = (f"<h2>{w['acronyms']}</h2>\n<dl class=\"ac\">" + "".join(
        f'<dt id="ac-{k}">{b.acronyms[k][0]}</dt><dd>{b.restore(b.text(b.acronyms[k][1]))}</dd>' for k in sorted(b.used, key=lambda k: b.acronyms[k][0]))
        + f"</dl>\n<h2>{w['bibliography']}</h2>\n<ol class=\"bib\">{bibliography(b.cites, lang)}</ol>")
    for p in names:
        # the title of the page is its first heading
        body = re.sub(r"^\s*<h\d id=\"(s-[\d.]+)\">.*?</h\d>", r'<span id="\1"></span>', pages[p], count=1, flags=re.S)
        top = f'<p class="book"><a href="index.html">{w["title"]}</a></p>'
        write(out / f"{p}.qmd", page(titles[p], f'{top}\n<div class="text">\n{body}\n</div>\n{nav(p)}'))
    front = (f'<p class="sub-title">{w["subtitle"]}</p>\n<p>Pascal Garcia · <a href="{"../" if lang == "en" else "../../"}files/{w["pdf"]}">{w["source"]}</a></p>\n'
             f'<p class="motto">C’est en forgeant qu’on devient forgeron</p>\n<p class="motto"><em>À Sarah, Hugo et Célya</em> <span style="color:red">♥</span></p>\n'
             f'<h2>{w["toc"]}</h2>\n<ul class="toc">' + "\n".join(toc) + f'\n<li class="l0"><a href="references.html">{w["acronyms"]}, {w["bibliography"].lower()}</a></li></ul>')
    write(out / "index.qmd", page(w["title"], front, w["subtitle"]))
    print(f"{name}: {len(names) + 1} pages, {len(aux)} labels compared with the PDF, {len(wrong)} different")
    return not wrong


if __name__ == "__main__":
    ok = [build(l) for l in ("en", "fr")]
    sys.exit(0 if all(ok) else 1)
