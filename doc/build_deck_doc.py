#!/usr/bin/env python3
"""build_deck_doc.py: doc/deck_ai.html, the AI of the deck builder and its use to gauge the cards.

    python3 doc/build_deck_doc.py      (from the repository root)

The page reuses the CSS and the scripts of doc/az_gen_loop.html; its code excerpts are
cut from the current sources (tmp/deck/deck.cpp, tmp/deck/cluster/plan.py and run.sh), so
re-running it after a change keeps them exact. The same code, commented line by line in
French: doc/final_deck.cpp (checked by test/final_deck_check.sh).
"""
import html
T = open('doc/az_gen_loop.html').read().split('\n')
head = '\n'.join(T[:142]).replace('<title>Yolah Generations Loop</title>', '<title>Yolah Deck Builder AI</title>')
style_end = T[142]  # </style>
tail_start = next(i for i, l in enumerate(T) if l.startswith('<svg width="0" height="0"'))
diag_start = next(i for i, l in enumerate(T) if l.startswith('/* 1.2 one generation */'))
rer = next(i for i, l in enumerate(T) if l.startswith('const rerender'))
tail_a = '\n'.join(T[tail_start:diag_start])
tail_b = '\n'.join(T[rer:])

src = open('tmp/deck/deck.cpp').read()
plan = open('tmp/deck/cluster/plan.py').read()
run = open('tmp/deck/cluster/run.sh').read()


def func(text, start, end='\n}\n'):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j + len(end) - 1]


def between(text, a, b):
    i = text.index(a)
    j = text.index(b, i)
    return text[i:j]


def code(path, title, body, lang='cpp'):
    return f'<script type="text/x-code" data-lang="{lang}" data-title="{html.escape(path)} · {html.escape(title)}">\n{body.rstrip()}\n</script>'


D = 'tmp/deck/deck.cpp'
c_rules = func(src, 'struct Rules {', '\n};\n')
c_eval = between(src, 'int position_value(const Yolah& y, int side) {', 'struct Gen {')
c_keep = between(src, '    // The children of a card, the best KC kept', '    // A slide followed by an effect')
c_children = between(src, '// Every action of the side to move.', 'bool terminal(')
c_value = between(src, '    int value(const St& s, int d, int alpha, int beta, int ply) {', '    // Hidden hands: the search')
c_choose = between(src, '    // Hidden hands: the search', '    Child search(')
c_search = between(src, '    Child search(const St& s, const Hist& game, std::mt19937_64& rng) {', '};\n\n// ─── games')
c_game = between(src, '// ev: the evaluation of each side', '// ─── measures')
c_duel = between(src, '// Hand a against hand b over n openings', 'Hand parse_hand(')
c_progress = between(src, '// How far `side` is from its objectives not reached', '// Bookkeeping after an action')
c_profiles = between(plan, '# Timing profiles (phase tp)', 'def timed_cards():')
c_chosen = func(plan, 'def chosen_profiles():', '\n\n\n')
c_gains = func(plan, 'def gains():', '\n\n\n')
c_worker = between(run, '    out="$HERE/results/$phase/$id.txt"', '*)')

body = f'''<div class="page">
<nav class="toc" aria-label="Contents">
  <div class="toc-title">Contents</div>
  <ol id="toc-list"></ol>
</nav>
<main>
<header class="hero">
  <div class="eyebrow">Yolah · deck builder · tmp/deck/deck.cpp · tmp/deck/cluster/</div>
  <h1>Yolah Deck Builder AI</h1>
  <p class="lede">The cards of the deck builder are chosen before the game and played once, at any turn. To give each a price, an alpha-beta AI plays thousands of games with them, and what a card brings is measured against an empty hand on the same openings. This page explains that AI, built from the engine's players, which were never designed for cards; how it decides when to play a card; how a card's strength is measured on the cluster; and the limits of the measure. The same code, commented line by line in French: <code>doc/final_deck.cpp</code>.</p>
  <div class="stat-row">
    <div class="stat"><b>115</b><span>cards in the prototype</span></div>
    <div class="stat"><b>1000 × 2</b><span>openings × colours for the gain of one card</span></div>
    <div class="stat"><b>± 0.1</b><span>point: the 95 % interval of such a gain</span></div>
    <div class="stat"><b>3 – 4</b><span>plies of search, the network of dev as evaluation</span></div>
  </div>
</header>
<details class="mobile-toc"><summary>Contents</summary><ol id="toc-list-m"></ol></details>

<section id="s1">
<h2><span class="num">1</span>What is measured</h2>
<div class="col">
<p>A deck is a hand of cards bought with a budget: a card's <strong>price</strong> should match what it brings. What it brings is measured, not guessed: the AI plays a game with the card against the same AI with no card, from a random opening of 4 plies, then the same opening with the colours swapped. The <strong>gain</strong> is the card's side score minus the other's, averaged over the two games, then over the openings; the <strong>wins</strong> count a draw as half a win. Playing both colours cancels the advantage of the first player and of the opening, and the same seed gives the same opening to every card, so two cards (or two settings of one card) can be compared opening by opening.</p>
<p>The gain is in points, the unit of the score: a card that gains +1 is worth one point of a normal game, the slide of one piece. A price of about twice the gain at depth 4 is the first rule (section 6).</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Where</th><th>What</th></tr></thead>
<tbody>
<tr><td><code>tmp/deck/deck.cpp</code></td><td>the prototype: the rules of the cards, the AI, the games and the measures (one file, built against the engine's sources, which it does not modify)</td></tr>
<tr><td><code>tmp/deck/README.md</code></td><td>the commands, the rules of the new cards, the campaign</td></tr>
<tr><td><code>tmp/deck/cluster/plan.py</code></td><td>the tasks of each phase (manifests), the profile chosen for each card, the gains and the prices</td></tr>
<tr><td><code>tmp/deck/cluster/run.sh</code>, <code>bilan.py</code></td><td>the SLURM arrays (submit, status, resubmit) and the tables of the results</td></tr>
<tr><td><code>app/assets/cards/cartes.json</code></td><td>the cards as the player sees them (names, texts, art)</td></tr>
<tr><td><code>doc/final_deck.cpp</code></td><td>the prototype commented in French, checked by <code>test/final_deck_check.sh</code></td></tr>
</tbody></table></div>
</section>

<section id="s2">
<h2><span class="num">2</span>A game with cards</h2>
<div class="col">
<p>The engine knows only slides. The prototype keeps its position (<code>Yolah</code>) and adds, in a state <code>St</code>, everything the cards bring: the hands, the cards already played (a Joker copies them), the effects under way (Givre, Bouclier, Embargo, restrictions of movement, Zone interdite, Cadrans, the hunt of the Roi), the objectives and their targets. A card's effect is computed on the raw bitboards (<code>Raw</code>: pieces, holes, scores, ply), then put back into the engine's position. The state is copied whole at each action: the search keeps every child as it is, there is no move to undo.</p>
<p>A card is played at the place of the slide (Saut libre, Percée), before it (Météores, Puits: an effect, then a slide), or after it (Sillage, Rempart: the slide, then an effect). It is spent; after a card, the side's next turn is an ordinary one. The permanent objectives (Alignement, Géôlier, Fraternité…) leave the hand at the deal and are active from the start: they are never “played”.</p>
</div>
<h3 id="s2-gen"><span class="num">2.1</span>Too many actions: KE and KC</h3>
<div class="col">
<p><code>Gen</code> generates the children: the ordinary slides, then for each card of the hand its actions. Some cards have more than a thousand: Météores closes any two free squares, each pair followed by every slide. Searching them all would drown the search, and would favour the cards rich in actions. Two cuts, both by the static value of the side that plays:</p>
<ul>
<li><strong>KE = 8</strong>: of the effects played before the move, the 8 best are kept, each followed by every slide;</li>
<li><strong>KC = 10</strong>: of all the actions of one card, the 10 best are kept.</li>
</ul>
<p>The search thus sees the best ways to play each card. Measured: KE = 24 and KC = 30 give the same gains.</p>
</div>
{code(D, 'Gen::keep_best, Gen::before_move', c_keep)}
<div class="col">
<p><code>children</code> puts it together. A card is offered unless the side played one at its previous turn, is under an Embargo “no card”, has more free squares than the AI's threshold (section 4), or is the side whose hand the searcher does not see. A side with no slide passes, even with cards in hand: they are optional.</p>
</div>
{code(D, 'children', c_children)}
</section>

<section id="s3">
<h2><span class="num">3</span>The AI</h2>
<h3 id="s3-eval"><span class="num">3.1</span>The static value</h3>
<div class="col">
<p>The AI comes from the engine's players, which ignore the cards. Its static value of a state, for the side <em>s</em>, in thousandths of a point, is a sum:</p>
</div>
<div class="diagram wide" id="d-stat"></div>
<div class="col">
<p>The <strong>position</strong> is the network of the dev player (<code>--eval nnue</code>, its value in [−1, 1] counted 4 points) or the minimax heuristic. With a card, a side can have more moves than the engine's move list holds (75, pieces moved early to the open centre); the heuristic, which lists them, is then replaced by the mobility. The network does not list moves.</p>
<p>The <strong>progress</strong> guides the search towards the objectives it would only see a few plies away: an enemy piece one liberty from being enclosed (Géôlier), a group one piece short (Fraternité), a region almost big enough (Territoire), the targets in reach (Cibles), and, for the Roi, 4 points divided by the free neighbours of the hunted piece.</p>
<p>The <strong>reserve</strong>, the value of the cards still in hand, decides when a card is played: section 4.</p>
</div>
{code(D, 'position_value, stat, hand_value', c_eval)}
<details><summary>progress: the objectives not reached yet</summary>
{code(D, 'progress', c_progress)}
</details>
<h3 id="s3-search"><span class="num">3.2</span>The search</h3>
<div class="col">
<p>A negamax alpha-beta at a fixed depth of 3 or 4 plies, with no table and no iterative deepening: simple, deterministic for a given seed, and fast enough to play hundreds of thousands of games. The cards are searched in the first <code>card_plies</code> plies only (the whole depth in the campaign: the search sees the opponent's answer to a card), the slides below. The children of a node of depth 2 or more are sorted by static value. A finished game is worth its score difference plus 200 points for the winner: a short win is preferred to a big lost score.</p>
</div>
{code(D, 'AI::value', c_value)}
<div class="col">
<p>At the root, every action is searched with a window that keeps the ties, and one of the best is drawn with the game's seed: two games of the same opening do not always repeat each other.</p>
</div>
{code(D, 'AI::search', c_search)}
<h3 id="s3-hidden"><span class="num">3.3</span>Hidden hands</h3>
<div class="col">
<p>The decks are built without seeing the opponent's; a card is revealed when it is played. With <code>--hidden 1</code>, each side searches a copy of the state where the opponent's hand is “blind”: there the opponent plays no card, its Blindages and its permanent objectives are unknown (no points for them in the search, and Sabotage cannot aim at them). The action chosen is then played in the real game, where a counter may meet a Blindage and fail. Without it, a side never plays a counter into a Blindage, and Blindage is never triggered: the phases about counters and Blindages (b3, c, d) are played with hidden hands.</p>
</div>
{code(D, 'AI::choose', c_choose)}
</section>

<section id="s4">
<h2><span class="num">4</span>When to play a card</h2>
<div class="col">
<p>The rules let a card be played at any turn; choosing the moment is the player's skill. The price of a card should be its value <em>played at a good moment</em>. An AI of 3 plies does not see the end of the game: it plays a card as soon as the card brings more, within its horizon, than keeping it. Two settings of the AI, never of the rules, shape that choice.</p>
</div>
{code(D, 'Rules', c_rules)}
<h3 id="s4-threshold"><span class="num">4.1</span>The threshold</h3>
<div class="col">
<p>The AI plays cards only when at most <code>threshold</code> squares are free. Phases a to b3 used 28, the middle of the game. Against an empty hand, allowing a card earlier can only help a perfect player (it can still wait), so a gain that falls when the threshold rises is a mistake of the AI's timing, not a property of the card. Measured (300 openings, depth 3): Cage gains +5.4 allowed at 56 free squares; Pont, Puits, Saut libre, Abnégation and Roi lose, spent at once. And 28 undervalues the cards of the opening: Sillage +0.43 at 28, +0.99 at 40. The default is now 64: the AI may play from the first move, and its timing is set per card by the reserve.</p>
</div>
<h3 id="s4-reserve"><span class="num">4.2</span>The reserve and the timing profiles</h3>
<div class="col">
<p>A card still in hand is worth <code>reserve</code> points to the AI (0.5 by default). With 0, any small gain plays the card; with 1, it waits for an action worth a point more than the ordinary move. The best value differs from card to card (500 openings, depth 3):</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Card</th><th class="num-r">reserve 0</th><th class="num-r">0.5</th><th class="num-r">1</th></tr></thead>
<tbody>
<tr><td>Météores</td><td class="num-r"><strong>+4.01</strong></td><td class="num-r">+3.58</td><td class="num-r">+3.32</td></tr>
<tr><td>Percée</td><td class="num-r">+2.78</td><td class="num-r">+3.50</td><td class="num-r"><strong>+3.62</strong></td></tr>
<tr><td>Sillage</td><td class="num-r"><strong>+0.46</strong></td><td class="num-r">+0.39</td><td class="num-r">+0.39</td></tr>
</tbody></table></div>
<div class="col">
<p>A constant value does not tell the AI that a card kept for the end must not be kept forever: a card left in hand at the end is lost. A <strong>timing profile</strong> makes the value of a card in hand fall as the board fills: max(0, r0 + slope × (free − 20) / 36) points, free being the free squares (56 at the deal, about 20 in the middle game, 0 at the end). With a slope, the card is precious early and cheap late, so the AI keeps it for the right action and spends it before the end.</p>
</div>
<div class="widget" id="w-prof">
  <div class="widget-head">
    <div class="widget-title">The value of a card in hand during the game</div>
    <div class="controls">
      <label for="pf-r">r0 <input id="pf-r" type="range" min="0" max="2" step="0.25" value="0.5"> <span id="pf-rv"></span></label>
      <label for="pf-s">slope <input id="pf-s" type="range" min="0" max="10" step="0.5" value="5"> <span id="pf-sv"></span></label>
    </div>
  </div>
  <div style="overflow-x:auto"><svg id="pf-svg" width="760" height="250" viewBox="0 0 760 250" role="img" aria-label="value of a card in hand against the free squares"></svg></div>
  <div class="readout" id="pf-out"></div>
</div>
<div class="col">
<p>In grey, the six profiles of phase tp: (r0, slope) = (0, 0), (0.5, 0), (1, 0), (0.5, 2.5), (0.5, 5), (0.5, 10). Measured with cards allowed from the first move (200 openings, depth 3):</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Card</th><th class="num-r">0.5 : 0</th><th class="num-r">0.5 : 2.5</th><th class="num-r">0.5 : 5</th></tr></thead>
<tbody>
<tr><td>Pont</td><td class="num-r">+1.36</td><td class="num-r">+1.97</td><td class="num-r"><strong>+3.06</strong></td></tr>
<tr><td>Puits</td><td class="num-r">+1.54</td><td class="num-r">+1.71</td><td class="num-r"><strong>+2.23</strong></td></tr>
<tr><td>Saut libre</td><td class="num-r">+2.73</td><td class="num-r">+3.83</td><td class="num-r"><strong>+3.92</strong></td></tr>
</tbody></table></div>
<div class="col">
<p>A profile is a setting of the AI for one card (<code>--profile c:r0:slope</code>); the opponent's hidden cards count the common reserve. The counters, Jokers and Blindages are not timed (their moment is the opponent's card), nor the permanent objectives (never in hand).</p>
</div>
</section>

<section id="s5">
<h2><span class="num">5</span>Measuring a card</h2>
<div class="col">
<p><code>duel</code> plays hand a against hand b on n openings, both colours, in parallel (OpenMP, one game per thread). <code>solo</code> is a duel of each card against the empty hand. Besides the gain and the wins, it counts how often the card was played (<em>jouée</em>; a permanent objective: reached). With <code>--dump</code>, each opening's result is written, “seed gain win played”: two runs with the same seed can then be compared opening by opening, which removes the variance of the openings.</p>
</div>
{code(D, 'duel', c_duel)}
<div class="col">
<p>The 95 % interval is 1.96 standard deviations of the mean. At 1000 openings, the gain of a card is known to about ± 0.1 to 0.2 point, its wins to ± 0.5 to 1.5 %. A paired difference (the same openings) is tighter still, since most of the variance comes from the opening. Depth 4 is the reference (about 30 to 60 minutes per card for 1000 openings on 8 cores, 4 to 8 at depth 3): depth 3 can be off by half a point (Saut libre +4.34 at depth 3, +3.76 at depth 4).</p>
</div>
{code(D, 'play_game', c_game)}
</section>

<section id="s6">
<h2><span class="num">6</span>The campaign on the cluster</h2>
<div class="col">
<p>Each phase is a list of tasks (<code>cluster/manifests/&lt;phase&gt;.tsv</code>, written by <code>plan.py</code>), submitted as a SLURM array by <code>run.sh</code>. A task compiles the prototype for its node, runs one command on 8 cores and writes its output, ending with <code>STATUS=OK</code>, and the result of each opening.</p>
</div>
{code('tmp/deck/cluster/run.sh', 'a task', c_worker, 'bash')}
<div class="tbl wide"><table>
<thead><tr><th>Phase</th><th>What</th><th>Settings</th></tr></thead>
<tbody>
<tr><td>a</td><td>each card alone against the empty hand (not the Blindages)</td><td>depths 3 and 4, 1000 openings, threshold 28</td></tr>
<tr><td>ar</td><td>the same with a reserve of 0 and of 1</td><td>depth 3</td></tr>
<tr><td><strong>tp</strong></td><td>each card kept in hand with the six timing profiles</td><td>cards from the first move, depth 3, 200 openings (seed 101)</td></tr>
<tr><td><strong>tpb</strong></td><td>the profile chosen for each card in tp</td><td>depth 4, 500 other openings (seed 5001)</td></tr>
<tr><td>b, b2</td><td>the counters and Jokers against 6 big cards; each counter by category against its category</td><td>depth 3</td></tr>
<tr><td>b3</td><td>a card with and without its Blindage against the counter of its category</td><td>hidden hands</td></tr>
<tr><td>c</td><td>pairs (interactions); small cards against a big one at equal price</td><td>hidden hands</td></tr>
<tr><td>d</td><td>tournaments of 12 decks at budgets 4, 8 and 12</td><td>hidden hands</td></tr>
</tbody></table></div>
<h3 id="s6-choice"><span class="num">6.1</span>Choosing a profile without inflating the gain</h3>
<div class="col">
<p>Picking the best of six measures and reporting its value overestimates it: the winner is partly the luckiest (the winner's curse). So the choice and the measure are split. In tp, the six profiles of a card are played on the same 200 openings; the one with the best wins replaces the common one (0.5, 0) only if their paired difference, opening by opening, is significant. Then tpb measures the chosen profile at depth 4 on 500 other openings: that gain sets the price.</p>
</div>
{code('tmp/deck/cluster/plan.py', 'the profiles', c_profiles, 'python')}
{code('tmp/deck/cluster/plan.py', 'chosen_profiles', c_chosen, 'python')}
{code('tmp/deck/cluster/plan.py', 'gains', c_gains, 'python')}
<h3 id="s6-prices"><span class="num">6.2</span>From gains to prices</h3>
<div class="col">
<p>The first prices (<code>plan.py prices</code>): twice the gain at depth 4, rounded, at least 1. A counter is worth what it gains against the cards it answers (phases b and b2), halved: it is worth something only against a deck with big cards. A Blindage: a quarter of what it saves against the counter (an eighth for one category). Phase a gave gains from −0.3 to +5.3 points; a third of the cards gain less than 0.4 point. Those are to be reworked (their effect, or the points they give), not dropped: a card can be weak alone and strong in a deck.</p>
</div>
</section>

<section id="s7">
<h2><span class="num">7</span>Using it</h2>
<div class="col">
<p>Locally, in <code>tmp/deck</code> (<code>sh build.sh</code> builds <code>./deck</code>); keep runs short, the cluster is for the campaign:</p>
</div>
<script type="text/x-code" data-lang="bash" data-title="tmp/deck · a few commands">
./deck list                                            # the cards and their numbers
./deck game --black 10,48 --white 15 --seed 5          # one game, move by move
./deck solo --cards 7,15 --n 100 --eval nnue           # each card against the empty hand
./deck solo --cards 15 --n 100 --eval nnue --profile 15:0.5:5 --dump pont.tsv
./deck duel --a 1,10 --b 28,103 --n 100 --hidden 1     # a hand against another
./deck tournament --decks "A:1,2,3;B:4,5,6;C:7,8,9" --n 50
./deck check --n 3000                                  # random games: the rules keep the invariants
</script>
<script type="text/x-code" data-lang="bash" data-title="on the cluster, in tmp/deck">
bash cluster/run.sh submit tp                          # 498 tasks
bash cluster/run.sh status tp
python3 cluster/plan.py tpb && bash cluster/run.sh submit tpb
python3 cluster/bilan.py > cluster/bilan.md            # the tables
python3 cluster/plan.py prices                         # the prices
</script>
<div class="tbl wide"><table>
<thead><tr><th>Option</th><th>Meaning</th></tr></thead>
<tbody>
<tr><td><code>--n</code>, <code>--seed</code>, <code>--opening</code></td><td>openings (each played with both colours), the first seed, random plies before the deal (4)</td></tr>
<tr><td><code>--depth</code>, <code>--card-plies</code></td><td>plies of search (3); plies where cards are searched (2; 3 in the campaign)</td></tr>
<tr><td><code>--eval nnue</code>, <code>--net</code></td><td>the network of dev as the position's value (else the heuristic); its file</td></tr>
<tr><td><code>--threshold</code>, <code>--reserve</code>, <code>--profile</code></td><td>the AI's timing: free squares at most to play a card (64), value of a card in hand (0.5), per-card profiles</td></tr>
<tr><td><code>--bonus</code>, <code>--hidden</code></td><td>points of an objective (2); hands hidden from the opponent's search</td></tr>
<tr><td><code>--threads</code>, <code>--dump</code></td><td>games in parallel (8); the file of the result of each opening</td></tr>
</tbody></table></div>
<h3 id="s7-limits"><span class="num">7.1</span>What the measure does not say</h3>
<div class="col">
<ul>
<li><strong>The AI's skill, not the card's.</strong> A 3-ply AI built for games without cards may miss a card's best use, or its timing. A low gain is first a question: is it the card, or the AI? The profiles answer part of it; looking at games (<code>game</code>) the rest.</li>
<li><strong>Alone, not in a deck.</strong> The gain is against an empty hand. Cards combine (a hole made by one is used by another), and counters are worth something only against cards. The pairs (phase c) and tournaments (phase d) measure that, at a much higher cost.</li>
<li><strong>Open hands.</strong> Without <code>--hidden 1</code>, each side sees the other's hand; the counters and Blindages are measured with hidden hands.</li>
<li><strong>Depth.</strong> Depth 4 is the reference; deeper AIs would value the cards of the end of the game differently.</li>
</ul>
</div>
</section>

<section id="s8">
<h2><span class="num">8</span>Checks</h2>
<div class="col">
<ul>
<li><code>./deck check --n 3000</code>: random games with random hands of 4 cards, every action of every card: 4 pieces a side, disjoint bitboards, an end within 300 actions (170 347 actions, at most 79 per game).</li>
<li>AddressSanitizer and UndefinedBehaviorSanitizer on <code>check</code>: they found the overflow of the engine's move list when a card is played early (75 moves at most), now avoided by the mobility (section 3.1).</li>
<li>The changes that should not move the measures are checked on a known result: Bélier +0.62, played 42.5 %, before and after the optional pass and the hidden permanent objectives.</li>
<li><code>test/final_deck_check.sh</code>: the commented copy <code>doc/final_deck.cpp</code> is the same code as the prototype (the two files without comments), and the two programs give the same output on random games, games, solos and duels, with both evaluations, hidden hands and profiles.</li>
</ul>
</div>
</section>
<footer class="col" style="margin-top:56px; padding-top:14px; border-top:1px solid var(--rule); font-family:var(--font-display); font-size:13px; color:var(--ink-3)">
Repository state: December 2026, the deck builder prototype and its calibration campaign (phases a to b3 done, tp and tpb prepared).
</footer>
</main>
</div>'''

diagrams = r'''
/* 3.1 the static value */
(function () {
  let s = "";
  const parts = [["position", ["network × 4 pts", "or heuristic"], "k-b"], ["score", ["1000 per point"], ""],
                 ["reserve", ["cards in hand", "hand_value"], "k-acc"], ["progress", ["objectives", "Roi"], "k-w"]];
  parts.forEach(([t, sub, k], i) => {
    const x = 10 + i * 175;
    s += B(x, 20, 150, 56, t, sub, k);
    if (i < 3) s += T(x + 157, 54, "+", "dg-t");
  });
  s += T(10, 104, "each term for s minus the same for the opponent; with --eval nnue the position is the dev player's network", "dg-lbl");
  svg("d-stat", 720, 116, s, "the static value");
})();

/* 4.2 the profile widget */
(function () {
  if (!$("pf-svg")) return;
  const PROF = [[0, 0], [0.5, 0], [1, 0], [0.5, 2.5], [0.5, 5], [0.5, 10]];
  const v = (r, s, f) => Math.max(0, r + s * (f - 20) / 36);
  const X0 = 50, Y0 = 210, W = 680, H = 190, VMAX = 10;
  const px = f => X0 + W * (56 - f) / 56, py = y => Y0 - H * Math.min(y, VMAX) / VMAX;
  function curve(r, s, style) {
    let d = "";
    for (let f = 56; f >= 0; f--) d += (d ? " L" : "M") + px(f).toFixed(1) + "," + py(v(r, s, f)).toFixed(1);
    return `<path d="${d}" style="fill:none;${style}"/>`;
  }
  function render() {
    const r = parseFloat($("pf-r").value), sl = parseFloat($("pf-s").value);
    $("pf-rv").textContent = r.toFixed(2); $("pf-sv").textContent = sl.toFixed(1);
    let g = "";
    for (let y = 0; y <= VMAX; y += 2) {
      g += `<line x1="${X0}" y1="${py(y)}" x2="${X0 + W}" y2="${py(y)}" style="stroke:var(--rule)"/>`;
      g += `<text x="${X0 - 8}" y="${py(y) + 4}" text-anchor="end" style="font-family:var(--font-display);font-size:11px;fill:var(--ink-3)">${y}</text>`;
    }
    for (let f = 56; f >= 0; f -= 8)
      g += `<text x="${px(f)}" y="${Y0 + 16}" text-anchor="middle" style="font-family:var(--font-display);font-size:11px;fill:var(--ink-3)">${f}</text>`;
    g += `<text x="${X0 + W}" y="${Y0 + 32}" text-anchor="end" style="font-family:var(--font-display);font-size:11.5px;fill:var(--ink-2)">free squares (the game goes this way →)</text>`;
    g += `<text x="${X0 - 40}" y="14" style="font-family:var(--font-display);font-size:11.5px;fill:var(--ink-2)">points</text>`;
    PROF.forEach(([a, b]) => { g += curve(a, b, "stroke:var(--ink-3);stroke-width:1;stroke-dasharray:4 3;opacity:.7"); });
    g += curve(r, sl, "stroke:var(--accent);stroke-width:2.5");
    $("pf-svg").innerHTML = g;
    const at = f => v(r, sl, f).toFixed(2);
    $("pf-out").textContent =
      `--profile c:${r}:${sl}   value in hand: ${at(56)} pt at the deal (56 free), ${at(40)} at 40, ${at(20)} at 20, ${at(10)} at 10, ${at(0)} at the end\n` +
      (sl > 0 ? `the AI keeps the card early (it is worth ${at(56)} points in hand) and spends it more easily as the board fills` :
                `a constant reserve: the AI plays the card whenever an action is worth ${r} point more than the best slide`);
  }
  $("pf-r").addEventListener("input", render);
  $("pf-s").addEventListener("input", render);
  render();
})();
'''
out = head + '\n' + style_end + '\n' + body + '\n' + tail_a + '\n' + diagrams + '\n' + tail_b + '\n'
open('doc/deck_ai.html', 'w').write(out)
print(len(out))
