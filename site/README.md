# The site

Made with [Quarto](https://quarto.org), in English (`site/*.qmd`, the default) and in French (`site/fr/*.qmd`, the same names). Not published yet.

- See it while editing: `quarto preview site` (from the repository), then save a file: the page reloads.
- Build it: `quarto render site`, the result is in `site/_site` (not in git).
- A news: one more line in the list at the top of the section News of `index.qmd`, and of `fr/index.qmd`.
- The book in HTML: `book/*.qmd` and `fr/book/*.qmd` are made from `book/book.tex` by `book/web_pages.py`, never edited by hand. After a change in `book.tex`: `make pdf pdf-fr web` in `book/` (the numbers of the figures, tables and listings are compared with those of the PDFs). Only the interactive additions are written here, in `js/book.js` (the list `ADDITIONS`): every figure, table and listing has its LaTeX label as id (`#tab-bitboard_indices`).
- `prepare.py` copies the two PDFs of the book (`book/book.pdf`, `book/book-fr.pdf`) into `files/` before each build.
- `page.lua` writes the top and the bottom of every page, in the page's language, and loads the scripts the page needs. `css/yolah.css` is the style of the site, `css/book.css` that of the book; every colour is written twice, `light-dark(light, dark)`.
- `js/`: the rules (`yolah.js`), the boards (`boards.js`), the calculator of the score (`exploit.js`, the formula of `exploit_score` in `app/yolah_app.cpp`: change both together), the two languages (`lang.js`), and the opponent of the medium and hard levels (`micro.mjs`, `micro.wasm`, run by `micro-worker.js`).
- `micro/`: makes that opponent from `player/micro_player.cpp`. After a change there: `bash site/micro/build.sh`, then `cd site/micro && node test.mjs` (the same moves as the program of the PC, at equal depth).
- `img/` and `img/fr/`: screenshots of the application (`yolah_app --screenshot FILE.bmp --lang en|fr --size 1600x1000 …`), reduced to 1280 × 800.
- The forms for bugs and puzzles: `.github/ISSUE_TEMPLATE/`.
