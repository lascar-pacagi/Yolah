# The site

Made with [Quarto](https://quarto.org), in English (`site/*.qmd`, the default) and in French (`site/fr/*.qmd`, the same names). Not published yet.

- See it while editing: `quarto preview site` (from the repository), then save a file: the page reloads.
- Build it: `quarto render site`, the result is in `site/_site` (not in git).
- A news: one more line in the list at the top of the section News of `index.qmd`, and of `fr/index.qmd`.
- `prepare.py` copies the two PDFs of the book (`book/book.pdf`, `book/book-fr.pdf`) into `files/` before each build.
- `page.lua` writes the top and the bottom of every page, in the page's language, and loads the scripts the page needs. `css/yolah.css` is the whole style.
- `js/`: the rules (`yolah.js`), the 3D board of the home page (`hero.js`), the flat boards (`boards.js`), the calculator of the score (`exploit.js`, the formula of `exploit_score` in `app/yolah_app.cpp`: change both together), the two languages (`lang.js`).
- `js/vendor/three.min.js`: the parts of three.js 0.187.0 that `hero.js` uses, bundled with esbuild.
- `img/` and `img/fr/`: screenshots of the application (`yolah_app --screenshot FILE.bmp --lang en|fr --size 1600x1000 …`), reduced to 1280 × 800.
- The forms for bugs and puzzles: `.github/ISSUE_TEMPLATE/`.
