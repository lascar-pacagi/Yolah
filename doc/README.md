# doc/

`alphazero_mcts.qmd` — the write-up of the network and the search: encoding,
architecture, training, export, the PUCT formulas, graph search, the root
refinements, the self-play learning loop (self-play driver, trainer, replay
window, symmetries, evaluation matches, cluster sizing, KataGo's auxiliary
heads), a code map, a parameter reference, the measurements, and an
appendix with the complete annotated source of every file involved.

`minmax_nnue_dev_player.html` — the minimax NNUE dev player, current version
(`config/search_study/dev_u9_spsa.cfg` = `dev_final.cfg` + the six gains of the
search campaigns U1–U10 + the coverage of U19–U22, constants tuned by SPSA in U23), self-contained HTML with diagrams and interactive
widgets: the search (iterative deepening, aspiration windows, negamax and its
pruning, the sealed pockets as tempo reserves, move ordering with the
coverage of our group, the continuation history, the killers as a bonus and the intercept, the Yolah
table, lazy SMP), the evaluation cache, lazy accumulators and the correction
history, the NNUE network and its SIMD forward pass, its training
(distillation, quantization-aware training, export), and what campaigns
U1–U10 tried (about 200 variants, the tools used).
Written by hand, not rendered by Quarto.

`alphazero_mcts_player.html` — the MCTS player with the value/policy ResNet,
in the same style: the network and its backends, one simulation (PUCT in
KataGo's form, the utility-stdev factor, first play urgency, backup), the
search graph (one node per position, Q from the node and N from the edge, the
node key, tree reuse), the batching of leaves and of threads, the network
cache, the root refinements (noise, forced playouts, policy target pruning,
LCB) and the measured strength.

`final_mcts.html` — the MCTS ResNet player as it is built now, the companion of
`final_mcts.{h,cpp}`: the dev player's games it learns from (targets, the four
symmetries that keep the start, the cache and the loader), the from-to ResNet
(the from-to policy head, the soft cap, sizes), the training (loss with z-loss,
AdamW recipe, the stability defences and the checkpoint repair, the size
ladder, the export), why it no longer learns by self-play, the search, and the
application's settings. Written by hand. Its network explorer (section 3, a real
position through the real resnet_ft, stage by stage) gets its data from
`build_resnet_explorer.py` (`--ft models/resnet_ft.pt`), which writes it into the page
(six positions of one game, every layer's 256 maps); while `resnet_explorer_server.py`
runs (127.0.0.1:8765, the same network), the explorer's board can be edited.

`puzzle_gen.html` — how to use `test/puzzle_gen_main.cpp`, the generator of
candidate puzzles for the editor: the goals, building and running, every option,
the ranking, the block-then-race filter (`--block`), bringing the files into the
editor. Written by hand.

`yolah_app.html` — the graphical application of `app/` (SDL3), and a
beginner's tutorial of SDL3 through it: build, architecture and threads, the
SDL callbacks, one frame, vector drawing with `SDL_RenderGeometry`, text with
stb_truetype, immediate-mode widgets, the board, the AI roster and the
analysis engine, the theme and sprite files, effects, the screenshot mode.
Screenshots in `figs/app_*.png` (made with `yolah_app --screenshot`). The source is
`src/yolah_app/*.html`; `build_app_doc.py` puts the parts together and copies the code
excerpts from `app/yolah_app.cpp`: run it again after any change of either. The code
itself, section by section with a detailed commentary in French: `final_app/`
(start with `final_app/LISEZMOI.md`).

`solving.html` — solving Yolah: what a proof is, the exact solvers, the growth of
their cost, the 8×8 board's opening, and Baby Yolah (6×6) solved on the cluster: the
304 tasks, their combination, the policy. Written by hand; the code commented in
French is `final_baby.{h,cpp}`.

`distillation_loop.html` — the distillation loop of `nnue/distill_loop.sh`, in
the same style: the games of the dev player (node limit, openings, the 40-byte
records, the tree nodes, the exact results), the training cache (the tree
nodes on the game's path, `zmask`, the window of rounds), the ResNet's
targets and training, the NNUE's teacher and distillation, the evaluation
matches and the SLURM jobs of a round. Stopped after round 0.

`az_gen_loop.html` — the generations loop of `nnue/az_gen_loop.sh`, which
replaced it for the ResNet: MCTS self-play by the current network (every move
recorded, fast searches flagged, exact results from the solver near the end),
the pool of 200 M positions (old cache, then generations) and the draw of a
training, the targets and the optimisation, the matches, the SLURM jobs, the
commands and files; the results of the distillation loop.

`endgame_ybwc.html` — the exact endgame solver of the application's puzzles
(“Vérifier”, the “Indice”, “Solveur exact”). How it is made parallel: why the moves cannot simply be shared out, the
“young brothers wait” split points, the cutoff chain, the master and its
helpers, the transposition table shared without a lock, the measurements (root
split, Lazy SMP, YBWC, YBWC + ETC + short searches). Then the five goals (points,
targets with their walls, kings), the solver for points on a reduced state (private
regions as a credit of moves, a key for 16 symmetric positions), the verdict, the
key moves and the difficulty of a puzzle, and the checks. Generated by `build_ybwc_doc.py`
(its code excerpts are cut from the current sources).

`retrograde.html` — the retrograde analysis of private regions: why regions
(measured on real games), clusters and reserves, the exact value of a cluster
(canonical form up to the 8 symmetries, early exit), the table built backwards
layer by layer on the CPU (`test/solo_retro_main.cpp`) and on the GPU
(`test/solo_retro_gpu.cu`: CUDA kernels, thrust), and their use in the exact
solver, the dev minimax (campaign U29) and the MCTS (`nnue/az_regions_match.sh`).
Generated by `build_retro_doc.py`.

`deck_ai.html` — the AI of the deck builder (`mctsgemini2` in `tmp/deck/`) and how it
measures the cards: one move followed from the first iteration to the last (the tree, the
visits, with a slider, then the AI itself running in the page: its tree grows step by
step), an action decided in steps (square by square for Targets, Forbidden
zone and Abnegation), the share of the search given to the
cards, the guide of the slides, the random games, then the 200 000 games between random
hands, the strength of each card and its first price, then the draft, turn by turn, the
campaigns, the limits and the checks.
Generated by `build_deck_doc.py`, which stops if an extract is no longer the code of
`final_deck_mcts.cpp` or `final_deck_draft.cpp` (needs Emscripten in `~/emsdk`; `test/deck_ai_tree_check.mjs`
compares the search of the page with the same code compiled for the computer).

`deck_cards.html` — the 115 cards of the deck builder, in French: the illustrations, the
rules, the prices, and for each card a board where an example is followed step by step,
then played by the reader. The rules are `final_deck_cards.cpp`, compiled into the page.
Generated by `build_deck_cards.py` from `src/deck_cards/`; `test/deck_cards_check.mjs`
plays the 115 examples.

These reuse the CSS and the script framework of `minmax_nnue_dev_player.html`
(code blocks, contents, diagram helpers).

`final_*.{h,cpp}` — the code of the final players and tools, cleaned and
commented line by line in French, each checked against the real code by
`test/final_*_check.sh`: `final_dev` (the minimax dev player), `final_nnue`
(its quantized NNUE), `final_mcts` (the MCTS ResNet player), `final_solver`
(the editor's exact solver, sequential: the simplest to read first) and
`final_ybwc` (the same solver, parallel, with the target goals), `final_goals`
(the walls of the targets, the goal "all the targets", the kings), `final_points`
(the solver of the puzzles for points, on a reduced state), `final_retro`
(the private regions and their table), `final_retro_gpu.cu` (the same table on
the GPU, with an introduction to CUDA) and `final_baby` (solving Baby Yolah, the
6×6 board: the "blocked first" solver, the 304 cluster tasks and their combination;
doc/solving.html sections 2 and 11).
`final_deck_mcts` (with `final_deck_cards.cpp`) is the AI of the deck builder, the MCTS
which measures the strength of the cards (`mctsgemini2` in `tmp/deck/`), and the rules of
the 115 cards: read `final_deck_mcts.h` first (the game, a search followed with its
numbers, the glossary). The measure itself is in `final_deck_games.cpp` (the games between
random hands), `final_deck_strength.py` (from their results to the strength and the price
of each card; `exemple` finds again three known strengths) and `final_deck_guide.py`
(where the weights of the guide come from), checked by `test/final_deck_measure_check.sh`.
`final_deck_draft.cpp` is the draft: how the AI buys its cards, by rounds of whole games of
this same AI, without any learned strength of a card (`tmp/deck/draft.inc`), checked by
`test/final_deck_draft_check.sh` (`exemple`: the draft followed in its header, a few minutes).

## Rendering

Needs [Quarto](https://quarto.org) and a LaTeX install (TeX Live with
`scrartcl` and `fvextra`; the figures need `pdflatex`, `tikz`, `standalone` and
`pdftocairo`; the PDF listings need the `DejaVu Sans Mono` font for the
box-drawing and Greek characters in the sources).

```bash
figs/build.sh                  # TikZ sources -> 300 dpi PNGs (skips up-to-date ones)
./make_appendix.py             # sources -> appendix.qmd  (re-run after editing any of them)
quarto render alphazero_mcts.qmd
# -> alphazero_mcts.html (self-contained) and alphazero_mcts.pdf
```

## Files

| file | role |
|------|------|
| `alphazero_mcts.qmd` | the document |
| `learning.qmd` | the "Learning by self-play" chapter, included by the above |
| `solving.qmd` | the "Solving Yolah" chapter (retrograde analysis, exact endgames, solvability) |
| `appendix.qmd` | **generated** — the annotated source appendix, included by the above |
| `make_appendix.py` | generates it: the file list, the orientation notes and the symbol tables live here |
| `styles.css` | HTML-only layout: widens the code column for the appendix, holds prose to a readable measure |
| `figs/*.tex` | the TikZ diagram sources; `figs/preamble.tex` holds the shared styles |
| `figs/*.png` | committed, so the document renders without a LaTeX run |

The appendix is generated rather than pasted so the listings cannot drift from
the code. `make_appendix.py` prints a warning if a listed source has
uncommitted changes, which usually means the rendered output is ahead of what
was committed. Per-symbol prose belongs in `make_appendix.py`; line-by-line
commentary belongs in the sources themselves.
