#!/usr/bin/env python3
"""build_ybwc_doc.py: doc/endgame_ybwc.html, the exact endgame solver.

    python3 doc/build_ybwc_doc.py      (from the repository root)

The page reuses the CSS and the scripts of doc/az_gen_loop.html; its code
excerpts are cut from the current sources (player/endgame_solver.{h,cpp},
player/points_solver.{h,cpp}, player/solver_player.cpp, app/yolah_app.cpp), so re-running it after a change keeps them exact.
"""
import re, html
T = open('doc/az_gen_loop.html').read().split('\n')
css_end = T.index('</style>')
head = '\n'.join(T[:css_end]).replace('<title>Yolah Generations Loop</title>', '<title>Yolah Exact Solver</title>')
style_end = T[css_end]
tail_start = next(i for i, l in enumerate(T) if l.startswith('<svg width="0" height="0"'))
diag_start = next(i for i, l in enumerate(T) if l.startswith('/* 1.2 one generation */'))
rer = next(i for i, l in enumerate(T) if l.startswith('const rerender'))
tail_a = '\n'.join(T[tail_start:diag_start])
tail_b = '\n'.join(T[rer:])

src = open('player/endgame_solver.cpp').read()
hdr = open('player/endgame_solver.h').read()
app = open('app/yolah_app.cpp').read()
pts = open('player/points_solver.cpp').read()
ptsh = open('player/points_solver.h').read()
player = open('player/solver_player.cpp').read()
def func(text, start):
    i = text.index(start)
    j = text.index('\n}\n', i)
    return text[i:j + 2]
def between(text, a, b):
    i = text.index(a); j = text.index(b, i)
    return text[i:j]
def code(path, title, body, lang='cpp'):
    return f'<script type="text/x-code" data-lang="{lang}" data-title="{html.escape(path)} · {html.escape(title)}">\n{body.rstrip()}\n</script>'

c_split_cond = between(src, '    for (size_t i = 0; i < moves.size(); i++) {\n        if (i == 1 && sorted_from == 1) sort_moves(yolah, moves, 1, &w);', '        if (v > best) {')
c_split = func(src, 'void EndgameSolver::split(')
c_work = func(src, 'void EndgameSolver::work_on(')
c_help = func(src, 'bool EndgameSolver::help(')
c_loop = func(src, 'void EndgameSolver::helper_loop(')
c_store = func(src, 'void EndgameSolver::store(')
c_sp = between(hdr, '    struct SplitPoint {', "    // lone_wins' memory:") + between(hdr, '    // One thread of a solve:', '    std::vector<std::unique_ptr<LoneMemo>> lones;')
c_entry = between(hdr, '    struct Entry {', '    // The bounds of the position `hash`')
c_probe = between(hdr, '    bool probe(uint64_t hash', '    // A node whose remaining moves')
c_stopped = between(hdr, '    bool stopped(const Worker& w) const {', '    int  search(Worker& w')
c_gain = between(hdr, '    int move_gain(Move m) const {', '    // The search must stop')
c_targets = between(src, '    } else if (options.goal != EndgameGoal::Points) {', '    } else if (!pass_rule_now) {')
c_keys = between(app, '    std::unique_ptr<EndgameSolver> own;\n', '    if (gave_up) *gave_up')
c_lead = func(app, 'int puzzle_lead(')
c_lone = between(src, '        // Both move. A side that wins never sees', '        if (stopped(w)) return 0;\n    }')
c_last = func(src, 'int EndgameSolver::keys_last_plies(')
c_state = between(ptsh, '    struct State {', '    // A table entry, without a lock')
c_reduce = func(pts, 'bool PointsSolver::reduce(')
c_key = func(pts, 'uint64_t PointsSolver::make_key(')
c_eval = func(pts, 'int PointsSolver::eval_move(')
c_psearch = between(pts, '    if (!reduce(*w.solo, s)) {', '    Move moves[Yolah::MAX_NB_MOVES];')
c_hard = func(player, 'Move SolverPlayer::hardest(')

body = f'''<div class="page">
<nav class="toc" aria-label="Contents">
  <div class="toc-title">Contents</div>
  <ol id="toc-list"></ol>
</nav>
<main>
<header class="hero">
  <div class="eyebrow">Yolah · exact endgame solver · player/endgame_solver.{{h,cpp}} · player/points_solver.{{h,cpp}} · the puzzles of the application</div>
  <h1>Yolah Exact Endgame Solver</h1>
  <p class="lede">The solver that proves the puzzles of the application, to the end of the game: “Vérifier” in the editor, the “Indice”, and the opponent “Solveur exact”. First how it shares its search between the cores (the “young brothers wait” scheme of the parallel chess and Othello solvers, a transposition table without a lock), then the five goals of the puzzles, the reduced state that solves the puzzles for points, up to hundreds of times faster, and what “Vérifier” does with all this. Five commented copies in French, to read in this order: <code>doc/final_solver.{{h,cpp}}</code> (the sequential solver), <code>doc/final_ybwc.{{h,cpp}}</code> (the threads, the targets), <code>doc/final_goals.{{h,cpp}}</code> (the walls, all the targets, the kings), <code>doc/final_points.{{h,cpp}}</code> (the reduced state), <code>doc/final_solver_player.{{h,cpp}}</code> (the opponent that plays with them).</p>
  <div class="stat-row">
    <div class="stat"><b>0.9 s</b><span>the verdict of a puzzle of 32 free squares (470 to 600 s before the reduced state)</span></div>
    <div class="stat"><b>5</b><span>goals: points, targets (three ways), kings</span></div>
    <div class="stat"><b>8</b><span>threads at most for a proof</span></div>
    <div class="stat"><b>0</b><span>mismatches in the checks (values, moves, nodes)</span></div>
  </div>
</header>
<details class="mobile-toc"><summary>Contents</summary><ol id="toc-list-m"></ol></details>

<section id="s1">
<h2><span class="num">1</span>What the solver proves</h2>
<div class="col">
<p>Every move fills a free square and frees none (its origin becomes a hole), so a position with k free squares ends in at most k moves: when k is small enough, the game can be searched to its very end, and the result is a proof. The solver computes the <strong>remaining</strong> value of a position, what the side to move will still gain minus what the opponent will, with perfect play. It depends on the board and the side to move only, not on the scores so far, so the transposition table can share it between positions reached with different scores.</p>
<p>The search is a fail-soft alpha-beta. For a puzzle, the exact value is not needed, only whether the goal is reached: one question with two answers, asked with a null window (section 10), far cheaper; “win by N” is “win” with N − 1 more points for the opponent. Sections 2 to 5 are what makes the search parallel; the solver for points of section 9 shares its work in the same way.</p>
<p><strong>Exact solver and YBWC are not two solvers.</strong> “Exact solver” says <em>what</em> the program does: it searches to the end of the game, so its answer is a proof. “YBWC” (young brothers wait) says <em>how</em> several cores share that search. The same class, <code>EndgameSolver</code>, does both:</p>
</div>
<div class="tbl"><table>
<thead><tr><th></th><th><code>threads = 1</code></th><th><code>threads = 8</code></th></tr></thead>
<tbody>
<tr><td>How it searches</td><td>one core takes the moves one after the other</td><td>YBWC: the first move of a node alone, the next ones shared between the cores</td></tr>
<tr><td>The answer</td><td>the exact value</td><td>the same exact value</td></tr>
<tr><td>12 positions of 24 to 26 free squares (section 7.1)</td><td>18.6 s, 203 M nodes</td><td>5.3 s, 440 M nodes</td></tr>
<tr><td>The commented copy</td><td><code>doc/final_solver</code>, to read first</td><td><code>doc/final_ybwc</code>, the same search plus the sharing</td></tr>
</tbody></table></div>
<div class="col">
<p>With 8 cores the search visits more nodes, some of them for nothing, and still ends 3.5 times sooner.</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Where</th><th>What</th></tr></thead>
<tbody>
<tr><td><code>player/endgame_solver.{{h,cpp}}</code></td><td><code>EndgameSolver</code>: the solver, sequential with <code>threads = 1</code>, parallel above; the five goals</td></tr>
<tr><td><code>player/points_solver.{{h,cpp}}</code></td><td><code>PointsSolver</code>: the goal in points without the pass rule, on a reduced state (section 9). <code>EndgameSolver</code> hands it the whole solve</td></tr>
<tr><td><code>game/target_rules.h</code>, <code>game/key_rules.h</code></td><td>the rules of the puzzles that the game does not have: the walls of the targets, the kings (section 6)</td></tr>
<tr><td><code>app/yolah_app.cpp</code></td><td><code>PuzzleCheck</code>, <code>puzzle_check_start</code>, <code>puzzle_lead</code>: the verdict in a thread of its own, without a time limit (“Arrêter” stops it); the key moves; the difficulty (section 10)</td></tr>
<tr><td><code>player/solver_player.{{h,cpp}}</code></td><td>“Solveur exact”, the puzzles' opponent (section 10.3)</td></tr>
<tr><td><code>doc/final_{{solver,ybwc,goals,points,solver_player}}.{{h,cpp}}</code></td><td>the commented copies (French), checked against the real code by <code>test/final_*_check.sh</code></td></tr>
<tr><td><code>player/endgame_solver_{{lazy,pro}}.{{h,cpp}}</code></td><td>the variants measured and not kept (section 7)</td></tr>
</tbody></table></div>
</section>

<section id="s2">
<h2><span class="num">2</span>Why the moves cannot simply be shared out</h2>
<div class="col">
<p>In an alpha-beta search, the first move of a node narrows the window of the next ones, and often it is enough on its own: the node is cut and the other moves are never searched. A good move order makes this the common case. Searching all the moves at once throws that away: the threads search moves that the sequential search would have skipped. Measured on 12 positions of 24 to 26 free squares: sharing out the root's moves between 8 threads is <strong>twice slower</strong> than one thread (38.1 s against 18.6 s, 2 061 M nodes against 203 M).</p>
</div>
<h3 id="s2-ybwc"><span class="num">2.1</span>Young brothers wait</h3>
<div class="col">
<p>The rule of the parallel chess and Othello solvers (YBWC): the <strong>eldest brother</strong>, the first move of a node in the move order, is always searched alone, by the thread that is at the node. Only if it has not cut, the <strong>young brothers</strong>, the other moves, may be shared: the node becomes a <em>split point</em>, and the idle threads come and take its moves one by one. A node is shared only when it has at least 12 free squares (below, its subtree costs less than organising the sharing) and when some thread is idle.</p>
</div>
{code('player/endgame_solver.cpp', 'search: the move loop', c_split_cond)}
<div class="diagram wide" id="d-split"></div>
<div class="col">
<p>Each thread searches its move on its own copy of the position and reports the value under the split point's lock: the best value, alpha raised, and, when a value reaches beta, the cutoff. A value obtained with an older, lower alpha is still correct: below that alpha it is an upper bound that changes nothing, above it is exact.</p>
</div>
{code('player/endgame_solver.h', 'SplitPoint and Worker', c_sp)}
{code('player/endgame_solver.cpp', 'work_on', c_work)}
</section>

<section id="s3">
<h2><span class="num">3</span>Cutoffs and the chain of split points</h2>
<div class="col">
<p>When one move of a split point reaches beta, the others are useless. The split point raises its <code>cutoff</code> flag, and every thread working <em>below</em> that node, however deep, must stop. A thread may work under several split points at once (it helps at one, then splits a node of its own subtree), so each split point knows its parent, and <code>stopped()</code>, called at every node, walks the chain.</p>
</div>
<div class="diagram wide" id="d-chain"></div>
{code('player/endgame_solver.h', 'stopped', c_stopped)}
<div class="col">
<p>A thread stopped this way returns a meaningless value. The search tests <code>stopped()</code> after every move: such a value is never compared, and the node is never stored in the table.</p>
</div>
</section>

<section id="s4">
<h2><span class="num">4</span>The master, its helpers, and the end of a split point</h2>
<div class="col">
<p>The split point lives on the stack of the thread that created it, its <em>master</em>: the node cannot be left while a thread still searches one of its moves (<code>workers</code> &gt; 0). The master takes moves like the others; when none is left, it does not wait idle: it helps at the split points opened <em>below</em> its own, by its helpers, the only ones whose end it waits for.</p>
<p>Two orders matter. A helper joins under the global lock and increments <code>workers</code> before releasing it: the master cannot leave without it. And the master <strong>closes</strong> the split point (no more moves handed out) before it waits: <code>work_on</code> also returns when the search above is stopped while moves remain, and a thread joining at that moment would work on a split point about to disappear. A helper's last access is the decrement itself, without the split point's lock: once the count is 0 the master may return.</p>
</div>
{code('player/endgame_solver.cpp', 'split', c_split)}
{code('player/endgame_solver.cpp', 'help', c_help)}
{code('player/endgame_solver.cpp', 'helper_loop', c_loop)}
</section>

<section id="s5">
<h2><span class="num">5</span>The table shared without a lock</h2>
<div class="col">
<p>All the threads read and write the same table at every node; a lock would cost too much. An entry is two 64-bit words written one after the other: the data (bounds, move, a “valid” bit) and a check word, the key XOR the data. A reader accepts an entry only if check XOR data gives back the key. When two threads write the same slot at once, a reader may get the data of one and the check of the other: the test fails and the entry is ignored. A torn entry can never pass for a true bound, so the proofs stay exact (the technique of Hyatt and Mann). The valid bit tells an empty slot (two zeros) from an entry: without it, a position whose key is 0 would read the bounds [0, 0].</p>
</div>
<div class="diagram wide" id="d-entry"></div>
{code('player/endgame_solver.h', 'Entry, pack', c_entry)}
{code('player/endgame_solver.h', 'probe', c_probe)}
{code('player/endgame_solver.cpp', 'store', c_store)}
</section>

<section id="s6">
<h2><span class="num">6</span>The five goals</h2>
<div class="col">
<p>A puzzle can be played for something else than points. It can mark <strong>target</strong> squares, each taken once by the piece that lands on it, or make some pieces <strong>kings</strong>.</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Goal</th><th>Who wins</th><th>What the solver counts</th></tr></thead>
<tbody>
<tr><td><code>Points</code></td><td>more moves than the opponent, or N more</td><td>+1 for each move</td></tr>
<tr><td><code>Collect</code></td><td>more targets than the opponent, or N more</td><td>+1 for each target taken</td></tr>
<tr><td><code>First</code></td><td>the first to land on a target</td><td>the game ends there: +1 or −1; nobody: 0</td></tr>
<tr><td><code>All</code></td><td>the first to take all its own targets</td><td>+1 or −1; nobody: 0</td></tr>
<tr><td><code>Keys</code></td><td>the one that shuts in a king of the opponent; with a limit of plies, the side whose kings are still free at the limit</td><td>+1 or −1 (0 at the limit when both sides have kings)</td></tr>
</tbody></table></div>
{code('player/endgame_solver.h', 'move_gain', c_gain)}
<h3 id="s6-walls"><span class="num">6.1</span>Targets, owners and order</h3>
<div class="col">
<p>A target may belong to one side: it is then a <strong>wall</strong> for the other, which can neither land on it nor slide through it. Targets may also be numbered: a side takes them in order, and those it may not take yet are walls for it. Everything can be read on the board (a target still free has not been taken), so the walls depend on the position alone and the table works as it is. One property of the game is lost: a blocked side may be freed later, when a wall opens, so the bounds for a side blocked for good no longer hold when there are walls.</p>
<p>The bounds come from what each side can still reach. No target within reach of anyone: nothing more to win, exactly 0. <code>Collect</code>: each side takes at most the targets it reaches. <code>First</code>: a side that reaches no target through squares open to it cannot win.</p>
</div>
{code('player/endgame_solver.cpp', 'search: the bounds of the target goals', c_targets)}
<h3 id="s6-lone"><span class="num">6.2</span>All its targets: could it do it alone?</h3>
<div class="col">
<p><code>All</code> has something the board does not tell: who took a target of nobody. A side whose opponent took one can no longer take them all; this flag (<code>dead</code>) is part of the search's state and of the table's key.</p>
<p>The gain comes from forgetting the opponent. A side that cannot take all its targets <em>alone</em>, the opponent passing every turn, cannot take them against an opponent that fills squares: it cannot win. And alone, it is no longer a game but a search for a path (<code>lone_wins</code>), with its own memory. When a single piece can still move, the search goes from target to target (<code>solo_wins</code>), keeping only the ways that no other beats, those that fill the fewest squares. The question is asked with a limit of 2 000 nodes; without an answer, the search goes on as usual.</p>
</div>
{code('player/endgame_solver.cpp', 'search: a side that cannot win alone cannot win', c_lone)}
<div class="col">
<p>Measured on two puzzles: <code>france</code>, where a side is soon blocked, from more than 300 s to 0.7 s; <code>pascal_17</code>, where both move, from 11.4 s to 0.6 s.</p>
</div>
<h3 id="s6-kings"><span class="num">6.3</span>Kings, and the last plies before the limit</h3>
<div class="col">
<p>The board does not tell the kings from the other pieces, nor the plies left: they too are part of the state and of the key (<code>KeyState</code>). When only one side has kings, the last one or two plies before the limit are settled without a search: a king is shut in when its last free neighbour fills, and only a move landing there fills it. Together with the key moves proved by the verdict's own solver (section 10.2), it brought “Vérifier” on <code>tiens_bon</code> from 50.7 s to 3.9 s.</p>
</div>
{code('player/endgame_solver.cpp', 'keys_last_plies', c_last)}
</section>

<section id="s7">
<h2><span class="num">7</span>Measurements</h2>
<h3 id="s7-variants"><span class="num">7.1</span>Four ways to use the cores</h3>
<div class="col">
<p>12 random positions of 24 to 26 free squares, win/draw/loss, one bench run (i7-12700K, 20 hardware threads). All give the same values.</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Solver</th><th class="num-r">Time</th><th class="num-r">Nodes</th><th class="num-r">Speed-up</th></tr></thead>
<tbody>
<tr><td>sequential</td><td class="num-r">18.6 s</td><td class="num-r">203 M</td><td class="num-r">1</td></tr>
<tr><td>root moves shared out, 8 threads (<code>EndgameSolverLazy</code>, <code>root_split</code>)</td><td class="num-r">38.1 s</td><td class="num-r">2 061 M</td><td class="num-r">0.5</td></tr>
<tr><td>Lazy SMP, 4 / 8 threads (<code>EndgameSolverLazy</code>): every thread searches the whole root, only the table is shared</td><td class="num-r">12.0 / 14.7 s</td><td class="num-r">616 / 1 375 M</td><td class="num-r">1.6 / 1.3</td></tr>
<tr><td><strong>YBWC, 4 / 8 threads (<code>EndgameSolver</code>)</strong></td><td class="num-r"><strong>5.9 / 5.3 s</strong></td><td class="num-r">286 / 440 M</td><td class="num-r"><strong>3.2 / 3.5</strong></td></tr>
<tr><td>YBWC + ETC + ordering by short searches, 1 / 4 / 8 (<code>EndgameSolverPro</code>)</td><td class="num-r">17.7 / 7.5 / 7.0 s</td><td class="num-r">208 / 313 / 502 M</td><td class="num-r">1.05 / 2.5 / 2.7</td></tr>
</tbody></table></div>
<div class="col">
<p>Lazy SMP is the simple scheme of the dev minimax player; here its threads search the same subtrees, and more threads hardly help. ETC (a child the table already proves bad enough for the opponent cuts the node before any search) and the ordering by short searches (each move first gets a small node budget; a move proven to reach beta cuts, the moves proven to fail go last) are techniques of the Othello solver Edax: 5 % faster alone, slower with threads, since the short searches are wasted work too.</p>
</div>
<h3 id="s7-threads"><span class="num">7.2</span>Threads, and the false sharing</h3>
<div class="col">
<p>The extra nodes of the parallel search are the moves already started when another one wins: 203 M at one thread, 286 M at 4, 440 M at 8, 676 M at 16. Beyond 8 threads this wasted work grows faster than the cores it uses (16 threads: 7.5 s against 4.9 s at 8, in an earlier run), so the editor stops at 8.</p>
<p>The first version reached only 1.9 times at 8 threads. A core reads memory by lines of 64 bytes: the threads' node counters, written at every node, were neighbours in memory, and the cutoff flag, read at every node by every thread, shared its line with the split point's lock. Each write evicted the line from all the other cores' caches. Giving each its own line (<code>alignas(64)</code>) brought 3.3.</p>
</div>
<h3 id="s7-puzzles"><span class="num">7.3</span>“Vérifier” on puzzles, November 2026</h3>
<div class="col"><p>The gain of the threads alone, before the changes of December (section 9.4 for today's times).</p></div>
<div class="tbl wide"><table>
<thead><tr><th>Puzzle (random positions)</th><th class="num-r">All cores</th><th class="num-r">One core</th><th class="num-r">Speed-up</th></tr></thead>
<tbody>
<tr><td>28 free squares, impossible</td><td class="num-r">2.85 s</td><td class="num-r">15.87 s</td><td class="num-r">5.6</td></tr>
<tr><td>28 free squares, impossible (draw)</td><td class="num-r">1.43 s</td><td class="num-r">7.19 s</td><td class="num-r">5.0</td></tr>
<tr><td>28 free squares, feasible, 8 key moves out of 19</td><td class="num-r">3.19 s</td><td class="num-r">14.58 s</td><td class="num-r">4.6</td></tr>
<tr><td>28 free squares, feasible, 19 key moves out of 23</td><td class="num-r">11.69 s</td><td class="num-r">58.07 s</td><td class="num-r">5.0</td></tr>
<tr><td>26 free squares, feasible, 14 key moves out of 18</td><td class="num-r">1.1 – 1.4 s</td><td class="num-r">5.4 – 6.1 s</td><td class="num-r">≈ 4.5</td></tr>
</tbody></table></div>
</section>

<section id="s9">
<h2><span class="num">8</span>Private regions as exact reserves</h2>
<div class="col">
<p>Option <code>regions</code> of <code>EndgameSolver</code> (Points goal), the first step towards the reduced state of the next section, which replaced it in the application. A region of free squares only one side can reach is private for good, and its value, the largest number of moves that side can still make in it, is known exactly by the cluster solver of <code>player/solo_region.{{h,cpp}}</code> (regions linked by a piece touching several, solved with memory, canonical up to translation and the 8 symmetries; built by retrograde analysis for every region of up to 9 squares with 1 or 2 pieces by <code>test/solo_retro_main.cpp</code>). Two exact shortcuts follow: a position with no contested region left is a leaf (remaining = reserve of the side to move − the opponent's), and in each private cluster of the side to move one move is searched, one that keeps the largest reserve: the other moves lead to equivalent positions or to smaller reserves. A cheap test first (the squares each side can reach: no private region, nothing to do), and a direct-mapped cache of the clusters as they stand.</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>100 positions of 22 to 26 free squares from real games</th><th class="num-r">regions off</th><th class="num-r">on</th><th class="num-r">speed-up</th></tr></thead>
<tbody>
<tr><td>1 thread</td><td class="num-r">150 s, 2 599 M nodes</td><td class="num-r">61 s, 336 M nodes</td><td class="num-r">2.5</td></tr>
<tr><td>8 threads</td><td class="num-r">67 s, 10 115 M nodes</td><td class="num-r">15 s, 501 M nodes</td><td class="num-r">4.4</td></tr>
</tbody></table></div>
<div class="col"><p>Checked: 2 983 positions of 9 to 12 free squares against a plain negamax (0 wrong), 500 positions of 22 to 26 free squares against the solver without the option (0 sign difference); the cluster values against the exact solver on 7 744 all-private positions (0 wrong).</p></div>
</section>

<section id="s10">
<h2><span class="num">9</span>Points: the reduced state</h2>
<div class="col">
<p><code>PointsSolver</code> goes further than one move per region: the private regions <strong>leave the board</strong>. It searches the same tree of ideas (alpha-beta, a table, the threads of sections 2 to 4) on a smaller state, where many positions become one.</p>
</div>
{code('player/points_solver.h', 'State', c_state)}
<h3 id="s10-credit"><span class="num">9.1</span>A credit of moves</h3>
<div class="col">
<p>A private region is a reserve: its owner will make a known number of moves in it, whenever it likes. Only the <strong>difference</strong> of the reserves matters. If I play a move of my reserve (+1), the opponent can answer with one of its own (+1): the contested part, the side to move and the difference are what they were. Equal reserves cancel. What stays is one number, the credit: the reserve of the side to move minus the opponent's.</p>
<p>A side whose credit is positive has one more move than those of the board, the <strong>tempo</strong>: one point, the board unchanged, the opponent to move. It is a way of waiting, precious when moving in the contested part would spoil one's position. With nothing contested left, the value is the credit, without any search. Nobody passes any more: a contested region touches a piece of each side, so both have a move.</p>
</div>
<div class="diagram wide" id="d-credit"></div>
{code('player/points_solver.cpp', 'reduce', c_reduce)}
{code('player/points_solver.cpp', 'eval_move: a move of the board, or the tempo', c_eval)}
<h3 id="s10-key"><span class="num">9.2</span>A key for 16 positions</h3>
<div class="col">
<p>The key of the table leaves out what no longer matters, the pieces that cannot move and the free squares nobody reaches. It is the smallest of the keys of the 8 images of the board under its symmetries, and it does not say who is Black: the state holds “the side to move” and “the other”, and a position with the colours swapped has the same remaining value. Up to 16 positions share an entry. The table's move is written in the frame of the image chosen, and turned back when it is read.</p>
</div>
{code('player/points_solver.cpp', 'make_key', c_key)}
<div class="col">
<p>The table is made of pairs: the first entry keeps the position that cost the most nodes, the second the latest one, so a cheap leaf no longer evicts a costly proof.</p>
</div>
<h3 id="s10-search"><span class="num">9.3</span>Tighter bounds, and an order that looks at both sides</h3>
<div class="col">
<p>With n contested squares, the value is within n of the credit. It is a wide bound; it is tightened by the <strong>guaranteed moves</strong>: free squares next to a side's pieces are reserved, different ones for each piece. Moving to a neighbouring square crosses nothing, so the opponent can only prevent it by taking the square itself, one per turn. A piece with two reserved squares has a sure move; of the single ones, one in two. With g sure moves for the opponent, we make at most n − g moves, and the value is at most credit + n − 2g. It is computed only near the window.</p>
</div>
{code('player/points_solver.cpp', 'search: from the reduction to the bounds', c_psearch)}
<div class="col">
<p>The moves are sorted by twice the opponent's replies after the move minus our own moves after it, fewest first: hinder the opponent, keep some room. Then by the history, the moves that cut most often elsewhere.</p>
</div>
<h3 id="s10-measures"><span class="num">9.4</span>Measurements</h3>
<div class="tbl wide"><table>
<thead><tr><th>i7-12700K, 8 threads</th><th class="num-r">before</th><th class="num-r">after</th></tr></thead>
<tbody>
<tr><td><code>pascal_15</code> (32 free squares), the verdict alone</td><td class="num-r">470 – 600 s</td><td class="num-r">0.9 s</td></tr>
<tr><td><code>pascal_15</code>, the whole “Vérifier” (key moves and difficulty)</td><td class="num-r">575 s, key moves unfinished</td><td class="num-r">about 3 s</td></tr>
<tr><td>the 29 puzzles of 12 December, “Vérifier” on each</td><td class="num-r">817 s</td><td class="num-r">190 s</td></tr>
<tr><td>the same, with section 6.3 and one solver for the kings</td><td class="num-r">190 s</td><td class="num-r">83 s</td></tr>
</tbody></table></div>
</section>

<section id="s11">
<h2><span class="num">10</span>What the application asks</h2>
<h3 id="s11-lead"><span class="num">10.1</span>The verdict: a question with two answers</h3>
<div class="col">
<p>“Is the goal reached, whatever the opponent plays?” is a null window: no whole number lies inside, so every value found answers yes or no and cuts. Win, draw or loss needs two such questions; the second is asked only when a puzzle “win” is impossible, to tell whether the best defence wins or draws. The proof runs in a thread of its own, on the cores of the machine but two, 8 at most, up to 44 free squares, and without a time limit: how long it takes tells how hard the puzzle is, and “Arrêter” stops it.</p>
</div>
{code('app/yolah_app.cpp', 'puzzle_lead', c_lead)}
<h3 id="s6-keys"><span class="num">10.2</span>The key moves and the difficulty</h3>
<div class="col">
<p>When the puzzle is feasible, the editor counts the <strong>key moves</strong>, the player's moves after which the goal is still reached: one proof per move. For the targets they are spread over the cores, each thread with its own solver and table. For the points and the kings they are proved one after the other, with the solver of the verdict on all its threads: its table already holds most of the work. When the opponent moves first, they are counted after its most demanding defence, the reply that leaves the player the fewest key moves. When the puzzle is impossible there is no key move, and none is searched.</p>
</div>
{code('app/yolah_app.cpp', 'prove_moves', c_keys)}
<div class="col">
<p>The <strong>difficulty</strong> repeats this along one line of play: the player takes the first good move, the opponent the most demanding defence, until every move wins. “5 coups forcés sur 13 : 4/6 · 2/8 · 3/11 · 1/11…” gives, at each turn, the good moves among the possible ones; a turn with a single good one is forced. The “Indice” of the game is the first step alone, the moves that still reach the goal from the position on the board, within 10 minutes.</p>
</div>
<h3 id="s11-player"><span class="num">10.3</span>The opponent “Solveur exact”</h3>
<div class="col">
<p><code>SolverPlayer</code> computes the exact value and plays a move that keeps it: the best defence against every goal of the form “win by N”. In a lost position every move is worth the same against perfect play, so it chooses the hardest one for the player: the largest share of mistakes among the replies, then a target taken, then the most room. A share, and not the number of good replies: a forced reply is the only good one, yet it is no trap. With kings, first the move that delays the end the longest. Above 36 free squares, or when the proof does not end in time (three times the time per move), another player answers, the dev minimax (with targets, a move that takes one comes first); for the kings, a look at the room left around them, two plies deep.</p>
<p>An example from the commented copy: White, the solver, is to move and loses by 3 against perfect play. Four of its five moves keep −3. After two of them every reply of Black is good, so Black cannot go wrong. After the two others, <strong>three replies out of four</strong> are mistakes, which leave Black +1 instead of +3: White plays one of these.</p>
</div>
{code('player/solver_player.cpp', 'hardest', c_hard)}
</section>

<section id="s8">
<h2><span class="num">11</span>Checks</h2>
<div class="col">
<ul>
<li><code>test/final_solver_check.sh</code>: the solver with one thread, against its commented sequential copy and a plain negamax: same values, same moves, <strong>same node counts</strong> (1 000 positions, no mismatch).</li>
<li><code>test/final_ybwc_check.sh</code>: the commented parallel copy, with one thread against <code>EndgameSolver</code> (same nodes), with 8 threads against a plain negamax (values, signs, and the move reaches the value), its verdict and key moves against the negamax, the goals <code>Points</code>, <code>Collect</code> and <code>First</code> without walls; and 1 thread against 8 on bigger positions (1 000 + 50 positions, no mismatch).</li>
<li><code>test/final_points_check.sh</code>: the commented copy of <code>PointsSolver</code>, against the real one (same values, same moves, <strong>same node counts</strong>, the tables kept from question to question) and a plain negamax, its verdict and key moves included (1 000 + 200 positions, no mismatch).</li>
<li><code>test/final_goals_check.sh</code>: the commented copy of the goals with targets and kings, against <code>EndgameSolver</code> with one thread (same values, same moves, <strong>same node counts</strong>), a plain negamax and the rules of the application; bigger positions and labyrinths for the two solvers alone (12 000 + 2 400 positions, no mismatch).</li>
<li><code>test/final_solver_player_check.sh</code>: the commented copy of <code>SolverPlayer</code>, against the real one with one thread (the same move and the same message, with and without a proof, with and without a fallback) and a plain negamax: the move reaches the best value, no equal move has a better note, and for lost kings none holds longer (2 000 positions, no mismatch).</li>
<li><code>test/lone_check.cpp</code>: the goal <code>All</code> with and without the searches of a side alone (10 000 positions, no difference).</li>
<li>December 2026, on a Mac with an Apple processor: about 90 000 random positions against a plain negamax, the five goals, walls and order, kings and limits, bonuses, 1 and 4 threads; the exact value, win / draw / loss, the null window, the moves, and 22 000 moves of “Solveur exact”: no error.</li>
<li>During the development: 8 threads against 1 on positions of 16 to 22 free squares, the three goals (300 checks), under AddressSanitizer; 30 solves stopped in the middle (as “Arrêter” does), then the same solver reused, under AddressSanitizer. The two bugs found that way: a copied <code>Yolah::MoveList</code> keeps its end pointer into the original list (a split point now copies its moves into a plain array), and a thread could join a split point while its master was leaving it (it is now closed first).</li>
<li>An outside review (Gemini) found five more defects, all fixed and checked: with a node budget and several threads, a helper reaching its budget dropped its move without a word and its master could conclude without it (now one shared flag stops all: 300 limited solves at 4 threads, 54 incomplete, 0 wrong); with the target goals the value so far defaulted to the score difference instead of 0 (the moves were right, the values shown by “Solveur exact” were not); the pass rule gave a false bound with the scores of a puzzle (it now turns itself off unless the scores are those of a normal game: 1 433 positions, 0 wrong); <code>EndgameSolverPro</code> crashed without a table and ran its short searches without a budget when <code>probe_nodes</code> was 0. A sixth point, a helper falling asleep just after a split, cost up to 200 µs of delay: the split points are now counted (<code>split_gen</code>) and a helper does not sleep when one appeared.</li>
</ul>
</div>
</section>
<footer class="col" style="margin-top:56px; padding-top:14px; border-top:1px solid var(--rule); font-family:var(--font-display); font-size:13px; color:var(--ink-3)">
Repository state: 27 December 2026. Measures on an i7-12700K (WSL2).
</footer>
</main>
</div>'''

diagrams = r'''
/* 2.1 a split point */
(function () {
  let s = "";
  s += B(10, 20, 170, 56, "node N", ["4 moves: a b c d"], "k-acc");
  s += A(180, 48, 230, 48, "", "T0 searches a alone", 186, 40);
  s += B(370, 20, 200, 56, "a has not cut", ["N becomes a split point"], "");
  s += A(470, 76, 470, 106);
  s += B(250, 106, 440, 60, "split point of N (on T0's stack)", ["next →  b   c   d      alpha, best, cutoff (under its lock)"], "k-b");
  [["T0 (master)", 290], ["T1 (was idle)", 440], ["T2 (was idle)", 590]].forEach(([t, x], i) => {
    s += A(x, 166, x, 206);
    s += B(x - 70, 206, 140, 52, t, ["searches " + "bcd"[i] + " on its copy"], i ? "k-w" : "k-acc");
  });
  s += T(250, 290, "each reports its value: best, alpha raised; ≥ beta → cutoff, the others stop", "dg-lbl");
  svg("d-split", 720, 300, s, "a split point");
})();

/* 3 the chain */
(function () {
  let s = "";
  const xs = [10, 150, 330, 510];
  s += B(xs[0], 30, 110, 44, "root", "", "");
  s += B(xs[1], 30, 150, 44, "split point N", "cutoff?", "k-b");
  s += B(xs[2], 30, 150, 44, "split point M", "cutoff?", "k-b");
  s += B(xs[3], 30, 160, 44, "current node", "of thread T", "k-acc");
  s += A(120, 52, 150, 52); s += A(300, 52, 330, 52); s += A(480, 52, 510, 52);
  s += P("M590,74 L590,104 L405,104 L405,75", "acc");
  s += P("M405,104 L225,104 L225,75", "acc");
  s += T(240, 124, "stopped(): from T's split point up through its parents, at every node", "dg-lbl");
  svg("d-chain", 700, 140, s, "the chain of split points");
})();

/* 9.1 the credit */
(function () {
  let s = "";
  s += B(10, 30, 200, 60, "my reserve", ["5 moves in private regions"], "k-acc");
  s += B(260, 30, 200, 60, "contested", ["9 free squares, both sides"], "");
  s += B(510, 30, 200, 60, "the opponent's reserve", ["3 moves in private regions"], "k-w");
  s += A(360, 90, 360, 130);
  s += B(160, 130, 400, 60, "the state searched", ["9 contested squares, credit +2 for the side to move"], "k-b");
  s += T(160, 214, "value: between 2 − 9 and 2 + 9; with nothing contested left, the credit", "dg-lbl");
  svg("d-credit", 720, 230, s, "the reserves become a credit");
})();

/* 5 an entry */
(function () {
  let s = "";
  const fields = [["valid", 1, "k-acc"], ["…", 3, ""], ["move", 4, "k-w"], ["upper", 2, "k-b"], ["lower", 2, "k-b"]];
  let x = 20; const u = 46;
  s += T(20, 22, "data (64 bits)", "dg-lbl");
  fields.forEach(([n, w, k]) => { s += B(x, 30, w * u - 4, 40, n, "", k); x += w * u; });
  s += T(20, 100, "check (64 bits) = key ⊕ data", "dg-lbl");
  s += B(20, 108, 12 * u - 4, 40, "key XOR data", "", "k-dim");
  s += T(20, 176, "read: accept only if valid and check ⊕ data = key — a torn entry (halves of two writes) fails the test", "dg-lbl");
  svg("d-entry", 600, 190, s, "a table entry");
})();
'''
out = head + '\n' + style_end + '\n' + body + '\n' + tail_a + '\n' + diagrams + '\n' + tail_b + '\n'
open('doc/endgame_ybwc.html', 'w').write(out)
print(len(out))
