#!/usr/bin/env python3
"""Makes book-fr.tex, the French version of the book, from book.tex.

book.tex is the only source. The French is in its comments, just before the
English it stands for:

    % Le plateau est dans la figure \\ref{fig:board}.
    % \\caption{Le plateau}
    The board is in Figure \\ref{fig:board}.

  - n consecutive French comment lines stand for the next n lines of text (a
    blank line may come between), except that the comment of a \\caption may
    also come just after it.
  - The French must be LaTeX ready to compile (references, code, footnotes).
  - "%%" starts a comment which is not part of the French version.

Says which text stays in English, and which references, citations or code
differ between the two languages (--quiet: only the errors).
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The preamble and the front matter: English -> French, each found exactly once.
PREAMBLE = [
    (r"\usepackage[english]{babel}", "\\usepackage[french]{babel}\n\\frenchsetup{StandardLists=true,SmallCapsFigTabCaptions=false}"),
    (r"{\fontsize{40}{60}\selectfont\textbf{Yolah Board Game}}", r"{\fontsize{40}{60}\selectfont\textbf{Le jeu Yolah}}"),
    (r"Building a Two-Player Perfect-Information Game and Artificial Players",
     "Construire un jeu à deux joueurs à information parfaite et des joueurs artificiels"),
    ("title=Algorithm,", "title=Algorithme,"),
    ("title=Key Result,", "title=Résultat clé,"),
    ("{Satisfiability Modulo Theories}", "{satisfiabilité modulo des théories}"),
    ("{ai}{AI}{Artificial Intelligence}", "{ai}{IA}{intelligence artificielle}"),
    ("{Central Processing Unit}", "{processeur, \\emph{Central Processing Unit}}"),
    ("{Graphics Processing Unit}", "{processeur graphique, \\emph{Graphics Processing Unit}}"),
    ("{Z3 Theorem Prover}", "{démonstrateur de théorèmes Z3}"),
    ("{Instructions Per Cycle}", "{instructions par cycle}"),
    ("{Instruction Level Parallelism}", "{parallélisme au niveau des instructions}"),
    ("{Performance Monitoring Unit}", "{unité de mesure des performances}"),
    ("{Memory Level Parallelism}", "{parallélisme au niveau de la mémoire}"),
    ("{Last Level Cache}", "{cache de dernier niveau}"),
    ("{Bit Manipulation Instruction Set 2}", "{instructions de manipulation de bits, version 2}"),
    ("A data structure using bit arrays to represent game board positions, where each bit corresponds to a square on the board",
     "Structure de données qui représente les positions d'un plateau de jeu par un tableau de bits, où chaque bit correspond à une case du plateau"),
    ("A technique using specially chosen multiplication constants (magic numbers) and bit shifting to create a minimal perfect hash for efficiently mapping occupied squares to move lookup tables",
     "Technique qui utilise des constantes de multiplication bien choisies (les nombres magiques) et un décalage de bits pour obtenir un hachage parfait, qui associe efficacement les cases occupées aux tables des coups possibles"),
]

# The same for what has no French comment after the front matter: titles and formulas.
BODY = [
    (r"title=Acronyms]", r"title=Acronymes]"),
    (r"title=Glossary]", r"title=Glossaire]"),
    (r"{2\,202\,499\,896} \approx 1.10", r"{2\,202\,499\,896} \approx 1{,}10"),
]

FR = re.compile(r"\b(le|la|les|des|une?|est|nous|pour|dans|du|et|que|qui|sur|ce|cette|avec|sont|ou|aux?|si|chaque|il|de|on|par)\b|[éèêàùçôîœ]|[ldnsjcq]'|~[:;?!]", re.I)
EN = re.compile(r"\b(the|of|and|is|are|we|to|in|for|this|that|with|on|it|by|from|each|if|has|be|you)\b", re.I)
CODE = re.compile(r"\\mintinline(?:\[[^]]*\])?\{[^}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}")
MARKS = re.compile(r"\\(?:eqref|ref|cite|gls|footnote)\b\{?(?:[\w:.+-]*\})?")


def plain(s):
    """The words of a line, without its code, its formulas and its commands."""
    s = CODE.sub(" ", s)
    return re.sub(r"\\(?:label|ref|cite|includegraphics|code|url|begin|end)(?:\[[^]]*\])?\{[^}]*\}|\$[^$]*\$|\\[a-zA-Z]+", " ", s)


def french(s):
    s = plain(s)
    return len(FR.findall(s)) > len(EN.findall(s))


def command(s):
    m = re.match(r"\s*\\(item|captionof|caption|chapter|(?:sub)*section)\b", s)
    return m[1] if m else ""


def main():
    quiet = "--quiet" in sys.argv
    text = (HERE / "book.tex").read_text(encoding="utf-8")
    head, begin, body = text.partition("\\begin{document}")
    for en, fr in PREAMBLE:
        if head.count(en) != 1:
            sys.exit(f"french.py: {head.count(en)} times in the preamble: {en}")
        head = head.replace(en, fr)
    first = head.count("\n") + 1 - "".join(fr for _, fr in PREAMBLE).count("\n")

    for en, fr in BODY:
        if body.count(en) != 1:
            sys.exit(f"french.py: {body.count(en)} times in the text: {en}")
        body = body.replace(en, fr)

    lines = body.split("\n")
    kind, env = [], None   # V verbatim, % comment, "" blank, T text
    for l in lines:
        m = re.match(r"\s*\\begin\{(minted|verbatim)\}", l)
        if env or m:
            env = env or m[1]
            kind.append("V")
            if f"\\end{{{env}}}" in l:
                env = None
        else:
            kind.append("%" if l.lstrip().startswith("%") else "T" if l.strip() else "")

    def comment(i):
        l = lines[i].lstrip()
        return None if l.startswith("%%") else l[1:].strip()

    out, done, errors, notes = list(lines), set(), [], []

    def put(c, t):
        fr = comment(c)
        a, b = command(fr), command(lines[t])
        if a != b or not french(fr) and french(lines[t]):
            errors.append(f"line {first + c}: this French does not match line {first + t}: {fr[:70]}")
        marks = [sorted(re.sub(r"\W", "", x) for x in MARKS.findall(s)) for s in (fr, lines[t])]
        code = [sorted(set(re.sub(r"\s", "", x) for x in CODE.findall(s))) for s in (fr, lines[t])]
        if marks[0] != marks[1]:
            notes.append(f"line {first + c}: references {marks[0]} / {marks[1]}")
        elif code[0] != code[1] and "}\\\\\\mintinline" not in lines[t]:
            notes.append(f"line {first + c}: code {code[0]} / {code[1]}")
        out[t] = re.match(r"\s*", lines[t])[0] + fr
        done.add(t)

    i = 0
    while i < len(lines):
        if kind[i] != "%":
            i += 1
            continue
        j = i
        while j < len(lines) and kind[j] == "%":
            j += 1
        block = [k for k in range(i, j) if comment(k)]
        nxt = next((k for k in range(j, len(lines)) if kind[k]), len(lines) - 1)
        if block and (french(" ".join(map(comment, block))) or
                      command(comment(block[-1])) and kind[nxt] == "T" and command(comment(block[-1])) == command(lines[nxt])
                      or command(comment(block[-1])) == "caption" == command(lines[i - 1])):
            caption = command(comment(block[-1])) == "caption"
            if caption and command(lines[nxt]) != "caption" and command(lines[i - 1]) == "caption":
                targets = [i - 1]
            else:
                targets, k = [], j
                while k < len(lines) and len(targets) < len(block) and kind[k] in ("T", ""):
                    if kind[k] == "T":
                        targets.append(k)
                    k += 1
            if len(targets) != len(block):
                errors.append(f"line {first + i}: {len(block)} lines of French, {len(targets)} of English after them")
            for c, t in zip(block, targets):
                put(c, t)
        i = j

    # The text still in English
    for t, l in enumerate(lines):
        if kind[t] == "T" and t not in done and not l.lstrip().startswith("&"):
            w = plain(re.sub(r"\\(?:textcolor|definecolor|textbf|makebox|cellcolor)(?:\[[^]]*\])*(?:\{[^}]*\})?", " ", l))
            if command(l) or len(EN.findall(w)) >= 2 and not french(l):
                errors.append(f"line {first + t}: no French: {l.strip()[:90]}")

    for e in errors:
        print(e, file=sys.stderr)
    if not quiet:
        print("\n".join(notes))
    banner = "%% Made by french.py from book.tex: do not change this file.\n"
    keep = [l for l, k in zip(out, kind) if k != "%"]
    (HERE / "book-fr.tex").write_text(banner + head + begin + "\n".join(keep), encoding="utf-8")
    print(f"book-fr.tex: {len(done)} French lines, {len(errors)} errors")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
