#!/usr/bin/env python3
"""build_deck_doc.py: doc/deck_ai.html, the AI of the deck builder and how it measures the cards.

    python3 doc/build_deck_doc.py      (from the repository root)

The page reuses the CSS and the scripts of doc/az_gen_loop.html. The code of the player is written
here with English comments; `checked` stops the build if it is no longer the code of
doc/final_deck_mcts.cpp (itself checked against tmp/deck by test/final_deck_mcts_check.sh).
The numbers of the example (SEARCH, below) are
printed by `test/final_deck_mcts_check.sh exemple`.
The tree of section 3.5 is the player itself, compiled to WebAssembly (doc/src/deck_ai, Emscripten in
~/emsdk); `node test/deck_ai_tree_check.mjs` compares it with the same code compiled for this computer.
"""
import html
import json
import re

from wasm import compiled

T = open('doc/az_gen_loop.html').read().split('\n')
head = '\n'.join(T[:T.index('</style>') + 1]).replace('<title>Yolah Generations Loop</title>', '<title>Yolah Deck Builder AI</title>')
tail_start = next(i for i, l in enumerate(T) if l.startswith('<svg width="0" height="0"'))
diag_start = next(i for i, l in enumerate(T) if l.startswith('/* 1.2 one generation */'))
rer = next(i for i, l in enumerate(T) if l.startswith('const rerender'))
tail_a = '\n'.join(T[tail_start:diag_start])
tail_b = '\n'.join(T[rer:])


def bare(text):
    """The code without its comments and spaces."""
    return re.sub(r'\s+', '', re.sub(r'//[^\n]*', '', text))


PLAYER = bare(open('doc/final_deck_mcts.cpp').read())


def block(title, body, lang='cpp'):
    return f'<script type="text/x-code" data-lang="{lang}" data-title="{html.escape(title)}">\n{body.strip()}\n</script>'


def checked(title, body, file='doc/final_deck_mcts.cpp'):
    """Code of the player; a line "..." marks what is left out."""
    for part in re.split(r'^\s*\.\.\.\s*$', body, flags=re.M):
        if bare(part) not in (PLAYER if file == 'doc/final_deck_mcts.cpp' else bare(open(file).read())):
            raise SystemExit(f'{title}: not the code of {file} any more:\n{part}')
    return block(file + ' · ' + title, body)


def traced_player():
    """doc/final_deck_mcts.cpp with the calls that let the page see the search (doc/src/deck_ai/engine.cpp)."""
    code = open('doc/final_deck_mcts.cpp').read()
    def add(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise SystemExit('traced_player: not once in doc/final_deck_mcts.cpp:\n' + old)
        code = code.replace(old, new)
    add('k < 200; k++) {\n', 'k < 200; k++) {\n        see_film(s);\n')
    add('    const double black = result_black(s);\n', '    see_film(s);\n    const double black = result_black(s);\n')
    head, guided, rest = re.split(r'(?=^int Search::by_puct)|(?=^int Search::by_ucb)', code, flags=re.M)
    guided = guided.replace('    return chosen;\n', '    return see_choice(*this, node, side, chosen, true, false);\n', 1)
    rest = rest.replace('return fresh;\n', 'return see_choice(*this, node, 0, fresh, false, true);\n', 1)
    rest = rest.replace('    return chosen;\n', '    return see_choice(*this, node, 0, chosen, false, false);\n', 1)
    code = head + guided + rest
    assert code.count('see_choice') == 3
    add('        cur = step(cur, key, side, added);\n', '        cur = step(cur, key, side, added);\n        see_kind(cur, \'c\');\n')
    add('            cur = step(cur, branches[size_t(pick)].choice, side, added);\n', '            cur = step(cur, branches[size_t(pick)].choice, side, added);\n            see_kind(cur, e->slide_lv && lv >= e->slide_lv ? "ft"[lv - e->slide_lv] : \'s\');\n')
    add('        if (squares.n && !is_abnegation(id)) set_squares(s, side, id, squares);\n', '        if (squares.n && !is_abnegation(id)) set_squares(s, side, id, squares);\n        see_state(cur, s);\n')
    add('    T[0].n++;\n', '    T[0].n++;\n    see_path(path, r);\n')
    return code


def draft_example():
    """The turns of the draft printed by `test/final_deck_draft_check.sh exemple`, kept in doc/src/deck_ai/draft_example.txt."""
    # the program prints French names: CARD_NAME gives their numbers, cartes.json the English names
    cards = open('doc/final_deck_cards.cpp').read()
    cards = cards[cards.index('CARD_NAME[NB_CARDS] = {'):]
    numbers = {french: i for i, french in enumerate(re.findall(r'"([^"]*)"', cards[:cards.index('};')]))}
    names = {c['id']: c['en']['nom'] for c in json.load(open('app/assets/cards/cartes.json')).values()}
    several = [n for n in names.values() if list(names.values()).count(n) > 1]
    english = {f: names[i] + (f' (no. {i})' if names[i] in several else '') for f, i in numbers.items() if i}
    english['passer'] = 'pass'
    turns = []
    for line in open('doc/src/deck_ai/draft_example.txt'):
        if m := re.match(r'Tour (\d+) \(crédits : A (\d+), B (\d+)\)', line):
            turns.append({'credit': {'A': int(m[2]), 'B': int(m[3])}, 'pick': {}, 'rows': {'A': [], 'B': []}})
        elif m := re.match(r'  ([AB]) choisit : (.*)', line):
            side = m[1]
            turns[-1]['pick'][side] = english[m[2].strip()]
        elif m := re.match(r'      (.*?) +prix +(\d+) +note +([\d.]+) % +(\d+) parties', line):
            turns[-1]['rows'][side].append([english[m[1]], int(m[2]), float(m[3]), int(m[4])])
        elif m := re.match(r'Vraies parties : A marque ([\d.]+) points sur (\d+)', line):
            return {'turns': turns, 'points': float(m[1]), 'games': int(m[2])}
    raise SystemExit('doc/src/deck_ai/draft_example.txt: no result at the end')


def checked_fit(body):
    """The fit of doc/final_deck_strength.py, its comments in English."""
    code = lambda x: re.sub(r'\s+', '', re.sub(r'#[^\n]*', '', x))
    if code(body) not in code(open('doc/final_deck_strength.py').read()):
        raise SystemExit('fit: not the code of doc/final_deck_strength.py any more')
    return block('doc/final_deck_strength.py · fit', body, 'python')


c_fit = checked_fit('''
def fit(X, y, ridge=0.5, show=None):
    w = np.zeros(X.shape[1])                              # 1. every strength at 0
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ w))                      # the chance of Black in each game
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        d = np.linalg.solve(H, X.T @ (y - p) - ridge * w) # 2. the correction, from the errors y - p
        w += d
        if show:
            show(w)                                       # (prints the table above)
        if np.abs(d).max() < 1e-8:                        # 3. nothing moves any more
            break
''')

# The search of the example after so many iterations: the action it would play, then for no card,
# Meteors, Cage and Zugzwang the visits and the wins in percent.
SEARCH = [
    [1, "d8-e7", [1, 0], [0, 0], [0, 0], [0, 0]],
    [100, "e4-e2", [90, 67.2], [8, 62.5], [1, 50], [1, 0]],
    [300, "d5-c4", [250, 64.8], [46, 66.3], [3, 33.3], [1, 0]],
    [1000, "a4-d1", [947, 64.7], [49, 64.3], [3, 33.3], [1, 0]],
    [2000, "a4-d1", [1635, 64.5], [359, 70.2], [4, 25], [2, 0]],
    [3000, "a4-d1", [1635, 64.5], [1359, 68.4], [4, 25], [2, 0]],
    [5000, "Meteors on f7 and e8, then d8-b6", [1635, 64.5], [2337, 68.4], [962, 74.3], [66, 64.4]],
    [5500, "Meteors on f7 and e8, then d8-b6", [1635, 64.5], [2337, 68.4], [1462, 74.4], [66, 64.4]],
    [6000, "Meteors on f7 and e8, then d8-b6", [1635, 64.5], [2337, 68.4], [1962, 73.4], [66, 64.4]],
    [7000, "Cage on a5, then d8-e7", [1635, 64.5], [2337, 68.4], [2962, 73.3], [66, 64.4]],
    [8000, "Cage on a5, then d8-d7", [1635, 64.5], [2337, 68.4], [3962, 71.3], [66, 64.4]],
    [10000, "Cage on a5, then d8-e7", [1790, 64.6], [2882, 68], [5252, 67.8], [76, 63.2]],
    [15000, "Cage on a5, then e4-f4", [2189, 64], [4553, 67.2], [8173, 67.3], [85, 61.8]],
    [20000, "Cage on a5, then e4-f4", [3587, 64], [7495, 66.3], [8814, 66.3], [104, 61.5]],
]

c_turn = checked('Search::turn, one round', '''
for (int g = 0; g < std::max(1, games / 2); g++) {         // one pair of games at a time
    int line[2];
    State x = e;                                           // the draft as it is now
    for (int s = 0; s < 2; s++) {                          // a card for A, a card for B
        const bool from_reserve = g % 5 == (s ? 2 : 4) && choices[s].has_reserve();
        line[s] = choices[s].next(from_reserve, last, EXPLORE_DRAFT, rng);
        x.choose(rules, s, choices[s].card[line[s]]);
    }
    // the rest of the draft, then two whole games: the mean result of A, from 0 to 1
    const double r = finish(x, iterations, 2 * iterations);
    choices[0].add(line[0], r, 2);
    choices[1].add(line[1], 1 - r, 2);
}
''', 'doc/final_deck_draft.cpp')

c_priors = checked('Search::card_priors', '''
void Search::card_priors(const St& s) {
    int copies[NB_CARDS] = {}, cards = 0;             // cards: how many cards can be played now
    // a Joker counts once, whatever it copies
    for (size_t i = 1; i < choices.size(); i++) cards += !copies[choices[i] / 256]++;
    const float part = std::clamp(float(cards) / (float(turns_left(s)) + 1), CARD_SHARE, 0.5f);  // 0.15
    prior.resize(choices.size());
    prior[0] = 1 - part;                              // choices[0]: no card
    for (size_t i = 1; i < choices.size(); i++) prior[i] = part / float(cards * copies[choices[i] / 256]);
}''')

c_puct = checked('Search::by_puct', '''
// choices: what can be chosen at this node; prior: the share given to each (their sum is 1).
int Search::by_puct(int node, int side) {
    const double mean = mean_of(node, side), rootN = std::sqrt(double(T[node].n) + 1.0);
    double best = -1e18;
    int chosen = 0, ties = 0, x = T[node].first_child;
    for (size_t i = 0; i < choices.size(); i++) {
        while (x >= 0 && T[x].choice < choices[i]) x = T[x].next_sib;   // x: on to the child of choice i
        const bool known = x >= 0 && T[x].choice == choices[i];
        const double n = known ? double(T[x].n) : 0.0;
        const double Q = known ? T[x].w / n : mean;                // never tried: the mean of the node
        const double score = Q + PUCT * prior[i] * rootN / (1.0 + n);   // 0.7
        if (score > best + 1e-12) { best = score; ties = 1; chosen = int(i); }
        else if (score >= best - 1e-12 && rng() % uint64_t(++ties) == 0) chosen = int(i);   // a tie: at random
    }
    return chosen;
}''')

c_ucb = checked('Search::by_ucb', '''
int Search::by_ucb(int node) {
    const Node& me = T[node];
    // how many squares the node may work with after me.n visits: 2 √(n + 1), at least 2
    const int target = std::min(int(choices.size()), std::max(2, int(std::ceil(2.0 * std::sqrt(double(me.n + 1))))));
    int known = 0, unknown = 0, fresh = -1, chosen = 0, ties = 0;
    const double lnN = std::log(double(std::max(2, me.n)));
    int x = me.first_child;
    for (size_t i = 0; i < choices.size(); i++) {                       // count those tried, draw one of the others
        while (x >= 0 && T[x].choice < choices[i]) x = T[x].next_sib;
        if (x >= 0 && T[x].choice == choices[i]) known++;
        else if (++unknown == 1 || rng() % uint64_t(unknown) == 0) fresh = int(i);
    }
    if (known < target && fresh >= 0) return fresh;                  // room for a new square
    double best = -1e18;
    x = me.first_child;
    for (size_t i = 0; i < choices.size(); i++) {                       // else the best UCB score among those tried
        while (x >= 0 && T[x].choice < choices[i]) x = T[x].next_sib;
        if (x < 0 || T[x].choice != choices[i]) continue;
        const double Q = T[x].w / T[x].n;
        const double score = Q + EXPLORE * std::sqrt(lnN / T[x].n);   // 0.7
        if (score > best + 1e-12) { best = score; ties = 1; chosen = int(i); }
        else if (score >= best - 1e-12 && rng() % uint64_t(++ties) == 0) chosen = int(i);
    }
    return chosen;
}''')

c_card = checked('turns_left, playout_card', '''
int turns_left(const St& s) { return std::max(1, (free_count(s) - 8) / 2); }   // the last 8 are rarely all played
...
    while (nc) {                                                    // the counters with a target, in a random order
        const size_t i = size_t(rng() % uint64_t(nc));
        const int c = counters[i];
        if (learnt.play(side, c, rng)) return c;                    // played or kept, with the chance learnt
        counters[i] = counters[--nc];                               // kept: the next one
    }
    if (n) {                                                        // n other cards in hand
        const int turns = std::max(1, left - (n - 1));              // left = turns_left(s), less the rests
        // the chance n / (turns + 1)
        if (rng() % uint64_t(turns + 1) < uint64_t(n)) return others[rng() % uint64_t(n)];
    }
    return NONE;''')

c_chance = checked('CounterGames::chance', '''
double CounterGames::chance(int side, int card) const {
    double share[2], var = 0;                         // [0]: kept, [1]: played
    for (int k = 0; k < 2; k++) {
        const Arm& a = arm[side][card][k];            // its games, and the points this side made in them
        share[k] = (a.points + 1) / (a.games + 2);    // a win and a loss added: never 0 nor 1
        var += share[k] * (1 - share[k]) / (a.games + 3);     // how uncertain this share still is
    }
    // the gap against its uncertainty: 1/2 for no gap, 0.84 for one standard deviation
    return std::clamp(0.5 * std::erfc((share[0] - share[1]) / std::sqrt(2 * var)), 0.1, 0.9);
}''')

c_playout = checked('playout', '''
double playout(St s, Work& wb, CounterGames& learnt, std::mt19937_64& rng) {
    for (int k = 0; !terminal(s) && k < 200; k++) {
        const bool cards_left = s.hand[0] | s.hand[1];
        const int card = playout_card(s, wb.h, learnt, rng);          // a card this turn? which one?
        if (card && play_random_card(s, card, wb, rng)) continue;     // squares at random, slide with the guide
        const int side = s.p.current_player();
        const St before = s;
        ordinary_slides(s, wb.mv);
        if (wb.mv.empty()) {                                          // no slide: a pass, a frozen turn…
            static const Hist none;
            children(s, none, false, wb.ch);
            s = wb.ch[rng() % wb.ch.size()].s;
        } else {
            Guide g(Raw(s.p), side);
            wb.w.clear();
            for (auto [a, b] : wb.mv) wb.w.push_back(g.note(a, b));   // the mark of each slide
            const auto [a, b] = wb.mv[draw_softmax(wb.w, rng)];       // one drawn, e^mark / Σ e^mark
            apply_plain_slide(s, side, a, b);
        }
        if (cards_left) wb.h.push_back(before);                       // the counters look at the state before
    }
    const double black = result_black(s);                             // 1: Black wins, 0.5: a draw, 0: White wins
    learnt.end(black);                                                // the counters of this game have their result
    return black;
}''')

c_iter = checked('Search::iteration (the choice at the levels 1 to 4 shortened)', '''
void Search::iteration() {
    St s = real;                                      // the real position
    wb.h.assign(game.end() - std::min<long>(4, long(game.size())), game.end());
    std::vector<int> path;                            // the nodes gone through
    int cur = 0;
    bool added = false;                               // has this iteration added a node?

    // ── 1 and 2. GO DOWN, one whole turn at each pass, until a node is added ──
    while (!terminal(s) && !added) {
        const int side = s.p.current_player(), position = cur;
        const bool root_turn = position == 0 && !decided.empty();   // the last checks of a card square by square (3.2)

        legal_card_keys(s, wb.h, choices);             // level 0: no card, or which one?
        int key = 0;
        if (root_turn) {
            key = decided[0];
        } else if (choices.size() > 1) {
            card_priors(s);
            key = choices[size_t(by_puct(cur, side))];
        }
        cur = step(cur, key, side, added);            // to its node, created if needed (then added = true)
        path.push_back(cur);

        const int id = key & 255 ? key & 255 : key / 256;     // the card, or the one a Joker copies
        Picks squares;                                // Targets, Forbidden zone, Abnegation: a node per square
        if (by_squares(id)) squares = choose_squares(s, id, side, cur, added, path, root_turn);

        const Entry* e = card_actions(s, position, cur, key, squares);   // the actions of that card, sorted
        int lo = 0, hi = int(e->acts.size());                 // [lo, hi[: those that agree with the decisions taken
        for (int lv = 1; lv < LEVELS; lv++) {
            if (hi - lo == 1 && e->ch[lo].lazy) {             // the effect is chosen: its slides, only now
                e = effect_slides(s, cur, e, lo);
                lo = 0; hi = int(e->acts.size());
            }
            if (e->acts[lo].choice[lv] == -1 && e->acts[hi - 1].choice[lv] == -1) continue;   // nothing to decide
            ...
            cur = step(cur, branches[size_t(pick)].choice, side, added);  // pick: the choice taken, among the branches
            path.push_back(cur);
            lo = branches[size_t(pick)].lo; hi = branches[size_t(pick)].hi;
        }
        assert(hi - lo == 1);                         // every decision taken: one action is left
        T[cur].turn_end = 1;
        if (!e->ch[lo].failed) wb.h.push_back(s);     // a counter stopped by a Shield: the same turn goes on
        s = e->ch[lo].s;                              // the state after it
        if (squares.n && !is_abnegation(id)) set_squares(s, side, id, squares);
    }

    // ── 3. FINISH THE GAME at random ──
    const double r = terminal(s) ? result_black(s) : playout(s, wb, counters, rng);

    // ── 4. GO BACK UP: one visit, and the result for the side that took each decision ──
    for (int x : path) {
        T[x].n++;
        T[x].w += T[x].side == Yolah::BLACK ? r : 1.0 - r;
    }
    T[0].n++;
}''')

body = f'''<div class="page">
<nav class="toc" aria-label="Contents">
  <div class="toc-title">Contents</div>
  <ol id="toc-list"></ol>
</nav>
<main>
<header class="hero">
  <div class="eyebrow">Yolah · deck builder · doc/final_deck_mcts.cpp</div>
  <h1>Yolah Deck Builder AI</h1>
  <p class="lede">In the deck builder, each player buys a hand of cards before the game: the draft. What is each card worth? A first set of values came from 200 000 games between random hands. They are now refined with the real way to play, the draft. The same AI does both, and this page explains it: how it plays a move, how the first values were found, and how it buys its cards.</p>
  <div class="stat-row">
    <div class="stat"><b>115</b><span>cards in the prototype</span></div>
    <div class="stat"><b>20 000</b><span>iterations for one move, about one second</span></div>
    <div class="stat"><b>0</b><span>opinion on the cards: no network, no value given to a card</span></div>
    <div class="stat"><b>200 000</b><span>games between random hands, for the first prices</span></div>
  </div>
</header>
<details class="mobile-toc"><summary>Contents</summary><ol id="toc-list-m"></ol></details>

<section id="s1">
<h2><span class="num">1</span>The story: from random hands to the draft</h2>
<div class="col">
<p>What is Cage worth? At the start, nobody knew. And without prices, no draft is possible: the players would all buy the strongest cards. So the work goes in two steps.</p>
</div>
<div class="diagram wide" id="d-path"></div>
<div class="col">
<p><strong>Step 1, done: a first set of values, with random hands.</strong></p>
<ol>
<li>Two hands of 2 to 5 cards are drawn at random. The <strong>same AI</strong> plays both sides, from a random opening. Then the game is played again from the same opening with the hands exchanged, so neither the opening nor the first move favours a hand.</li>
<li>After 200 000 games, a calculation finds the strength of each card that best explains who won. The price follows: 1 point for 20 Elo (section 5).</li>
</ol>
<p>Nothing was assumed about the cards, but nobody plays this way: a real player chooses its cards, for their combinations and against those of the opponent.</p>
<p><strong>Step 2, under way: refining with the real way to play, the draft.</strong></p>
<ol>
<li>With these first prices, two AIs buy their hands turn by turn, each seeing what the other has bought. They choose by playing games, without looking at the strengths of step 1 (section 6).</li>
<li>Then the two hands play. A card bought often, and winning, is too cheap; one bought often, and losing, is misjudged; one never bought is perhaps too expensive. The prices are corrected, and the drafts start again.</li>
</ol>
<p>The draft is programmed and checked. The large campaign of drafts has not been run yet, so the prices are still those of step 1.</p>
<p>Everything rests on the AI: a card is measured as well as the AI plays it. Sections 2 to 4 explain how it plays.</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>To read the code</th><th>What is there</th></tr></thead>
<tbody>
<tr><td><code>doc/final_deck_mcts.h</code></td><td>start here (the comments of the <code>doc/final_deck</code> files are in French): the game, the example of section 3, the glossary, the state of a game with cards</td></tr>
<tr><td><code>doc/final_deck_mcts.cpp</code></td><td>the AI: the guide, the random games, the tree, the choice of the move</td></tr>
<tr><td><code>doc/final_deck_cards.cpp</code></td><td>the rules of the 115 cards, to look up card by card</td></tr>
<tr><td><code>doc/final_deck_games.cpp</code></td><td>the games between random hands (step 1)</td></tr>
<tr><td><code>doc/final_deck_strength.py</code></td><td>from their results to the strengths and the first prices (step 1)</td></tr>
<tr><td><code>doc/final_deck_guide.py</code></td><td>where the weights of the guide come from (section 4.3)</td></tr>
<tr><td><code>doc/final_deck_draft.cpp</code></td><td>the draft: how the AI buys its cards (step 2)</td></tr>
<tr><td><code>tmp/deck/deck.cpp</code>, <code>mcts_gemini.inc</code>, <code>draft.inc</code></td><td>the prototype that runs on the cluster. There, this AI is called <code>mctsgemini2</code>; the older AIs and the experiments are in the same files</td></tr>
<tr><td><code>tmp/deck/cluster/</code></td><td>the campaigns (<code>plan.py</code>, <code>run.sh</code>), their tables (<code>bilan.py</code>) and the strength of the cards (<code>strength.py</code>)</td></tr>
<tr><td><code>app/assets/cards/cartes.json</code></td><td>the cards as the player reads them</td></tr>
</tbody></table></div>
</section>

<section id="s2">
<h2><span class="num">2</span>A turn with cards</h2>
<div class="col">
<p>Without cards, a turn is a slide: a piece moves like a chess queen, its starting square becomes a hole, and it scores 1 point. With cards, a side may instead play <strong>one card</strong> of its hand, once in the game:</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>What the card does</th><th>Example</th></tr></thead>
<tbody>
<tr><td>it replaces the slide</td><td>Free jump (Saut libre): a piece jumps to any free square</td></tr>
<tr><td>an effect, <strong>then</strong> a slide</td><td>Cage: close all the free squares around an enemy piece that has 4 or fewer, then slide</td></tr>
<tr><td>a slide, <strong>then</strong> an effect</td><td>Embargo: slide, and for 2, 4 or 6 turns the opponent pays if it plays a card (2 points, for example)</td></tr>
<tr><td>it answers an enemy card (a <strong>counter</strong>)</td><td>Mason (Maçon): reopen the squares the enemy card has just closed, close one next to an enemy piece, then slide</td></tr>
<tr><td>it is never played</td><td>a Shield (Blindage) stops the first enemy counter: both cards are spent, and the side that played the counter goes on with its turn; a permanent objective gives points when it is reached</td></tr>
</tbody></table></div>
<div class="col">
<p>Two rules matter for the AI. A card played is <strong>gone</strong>. And the turn after a card is a <strong>rest</strong>: it is played without a card, except a counter. A counter asks for no rest either, so it can itself be countered. So the question is never only “which card?”, but also “<strong>now or later?</strong>”</p>
</div>
</section>

<section id="s3">
<h2><span class="num">3</span>One move, followed to its end</h2>
<div class="col">
<p>Black is to move after four slides. Black holds Meteors (Météores), Cage and Zugzwang; White holds Tempo and Mason.</p>
</div>
<div class="twocol wide with-board">
<div class="diagram" id="d-board"></div>
<div>
<div class="tbl"><table>
<thead><tr><th>Black can play</th><th class="num-r">Actions</th></tr></thead>
<tbody>
<tr><td>no card, a slide</td><td class="num-r">48</td></tr>
<tr><td>Meteors: close any two free squares, then slide</td><td class="num-r">59 212</td></tr>
<tr><td>Cage: only a5 has 4 free squares or fewer around it</td><td class="num-r">40</td></tr>
<tr><td>Zugzwang: pass, for 1 point</td><td class="num-r">1</td></tr>
</tbody></table></div>
<p>The AI has 20 000 iterations. It cannot try each action even once. That is the difficulty of a game with cards.</p>
</div>
</div>

<h3 id="s3-iter"><span class="num">3.1</span>One iteration</h3>
<div class="col">
<p>To choose this one move, the AI repeats the same thing 20 000 times:</p>
</div>
<div class="diagram wide" id="d-iter"></div>
<div class="col">
<p>The <strong>first</strong> iteration here: the tree is empty, the AI takes “no card”. This node is new: the tree knows nothing of what follows, so the rest of the turn is drawn at random, the slide d8-e7. The game is finished at random from there, and White wins it. “No card”, “from d8” and “to e7” each get 1 visit, and no win.</p>
<p>One random game proves nothing. Thousands of them, always more often through the choices that win, do.</p>
</div>

<h3 id="s3-steps"><span class="num">3.2</span>An action is decided in steps</h3>
<div class="col">
<p>59 212 separate actions for Meteors would be 59 212 nodes, each visited at most once. So an action is cut into small decisions, and each decision is a node of the tree: <strong>which card, which squares, from where, to where</strong>. Here is the tree of the example after 20 000 iterations, with the visits of each node:</p>
</div>
<div class="diagram wide" id="d-tree"></div>
<div class="col">
<p>Two things are gained. Every game that starts from e4 teaches something about e4, whatever the arrival. And at the first step, Meteors is <strong>one</strong> choice against Cage, not 59 212 against 40: a card with many actions does not weigh more than another.</p>
<p>The move played is read at the end: at each step, the most visited node. Cage, on a5, from e4, to f4.</p>
<p>Three families choose their squares <strong>one by one</strong>, a node for each, because a list would be far too long: Targets (Cibles), Forbidden zone (Zone interdite) and Abnegation (Abnégation). A zone of 3 squares among 40 has 9 880 possibilities; the tree chooses the first square, then the second, then the third. These turns have many steps, and the last ones would get few visits. So when such a card is chosen at the end, the AI searches a little more before each step, with the steps already taken imposed, until the node has a quarter of the visits of the whole search.</p>
</div>

<h3 id="s3-widget"><span class="num">3.3</span>How the visits are shared</h3>
<div class="col">
<p>Move the slider: it shows the first step (which card?) of the real search, after so many iterations.</p>
</div>
<div class="widget" id="w-search">
  <div class="widget-head">
    <div class="widget-title">After <span id="ws-n"></span> iterations</div>
    <div class="controls">
      <button id="ws-prev" type="button">◀ back</button>
      <input id="ws-i" type="range" min="0" max="{len(SEARCH) - 1}" step="1" value="{len(SEARCH) - 1}" aria-label="iterations">
      <button id="ws-next" type="button">next ▶</button>
    </div>
  </div>
  <div style="overflow-x:auto"><svg id="ws-svg" width="860" height="230" viewBox="0 0 860 230" role="img" aria-label="visits and scores of each choice"></svg></div>
  <div class="log" id="ws-out"></div>
</div>
<div class="col">
<p>At each iteration the AI goes to the choice with the highest <strong>score</strong>, the sum of two terms:</p>
</div>
<div class="formula">score = Q + 0.7 × p × √(N + 1) / (1 + n)

Q : the share of games won through this choice
p : the share of the search it is given at the start (no card 0.85, each card 0.05)
n : its visits        N : the visits of all the choices</div>
<div class="col">
<ul>
<li><strong>Q</strong> pulls towards what has won so far.</li>
<li>The <strong>second term</strong> pulls towards what is little known. It grows while the others are visited, and falls each time the choice is.</li>
</ul>
<p>This is what happens to Cage. It loses its first games: at 3 000 iterations it has 4 visits and one win. But its second term keeps growing, so it is tried again from time to time. Before 5 000 its new games are won: it passes in front and takes the visits. White's answers are then searched too, and Q comes down from 74 % to 66 %. It is still better than playing no card (64 %).</p>
<p>With 5 000 iterations the AI would have played Meteors and missed Cage. A card needs time to show what it is worth.</p>
</div>
<h3 id="s3-puct"><span class="num">3.4</span>The same choice in the code, line by line</h3>
<div class="col">
<p>The function <code>by_puct</code> computes this score for every choice, keeps the highest, and returns its place in the list. What it reads:</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Name</th><th>What it is</th></tr></thead>
<tbody>
<tr><td><code>choices</code></td><td>what can be chosen, sorted, each only once. A choice is written as a number, which is only its name: 0 for no card, 256 × its number for a card (Meteors is card 10: 2560), 0 to 63 for a square</td></tr>
<tr><td><code>i</code></td><td>a place in this list: 0 for the first choice, 1 for the second…</td></tr>
<tr><td><code>prior</code></td><td>the <em>p</em> of the formula: <code>prior[i]</code> is the share given to <code>choices[i]</code></td></tr>
<tr><td><code>T</code></td><td>the tree: a table of nodes, and a node is designated by its place in the table. <code>node</code> is the place where we are</td></tr>
<tr><td><code>T[x].choice</code></td><td>the choice that leads to node <code>x</code></td></tr>
<tr><td><code>T[x].n</code>, <code>T[x].w</code></td><td>its visits, and the games won in them by the side that chose. So its value is Q = w / n: the only value here in the sense of a “Q value”</td></tr>
<tr><td><code>T[node].first_child</code>, <code>T[x].next_sib</code></td><td>the first child of a node, then from each child to the next one (its sibling). −1: there is no other. The children are sorted by <code>choice</code>, and a choice never tried has none</td></tr>
<tr><td><code>mean_of(node, side)</code></td><td>the share of games won at this node by <code>side</code>, the player who chooses now</td></tr>
<tr><td><code>PUCT</code></td><td>0.7, the constant of the formula</td></tr>
</tbody></table></div>
<div class="col">
<p>Follow it on a small node, with invented numbers: 24 visits, and Cage has never been tried. The lines being run are lit in the code.</p>
</div>
<div class="widget" id="w-puct">
  <div class="widget-head">
    <div class="widget-title">Step <span id="wp-n"></span></div>
    <div class="controls"><button id="wp-prev" type="button">◀ back</button><button id="wp-next" type="button">next ▶</button></div>
  </div>
  <div style="overflow-x:auto"><svg id="wp-svg" width="860" height="216" viewBox="0 0 860 216" role="img" aria-label="the choices, the nodes of the tree and the scores"></svg></div>
  <div class="log" id="wp-say"></div>
  {c_puct}
</div>
<div class="col">
<p><strong>Why <code>x</code> and <code>i</code> do not move together.</strong> <code>i</code> goes through all the choices. <code>x</code> goes through the children that exist, and a choice never tried has none. Both lists are sorted, so <code>x</code> moves on as long as it is before choice <code>i</code>, and never goes back:</p>
</div>
<div class="tbl wide as-code"><table>
<thead><tr><th class="num-r">i</th><th>choices[i]</th><th class="num-r">T[x].choice before</th><th>the while</th><th class="num-r">T[x].choice after</th><th>the same as choices[i]?</th></tr></thead>
<tbody>
<tr><td class="num-r">0</td><td>0, no card</td><td class="num-r">0</td><td>0 &lt; 0? no</td><td class="num-r">0</td><td>yes: its child</td></tr>
<tr><td class="num-r">1</td><td>2560, Meteors</td><td class="num-r">0</td><td>0 &lt; 2560? yes, move on; 2560 &lt; 2560? no</td><td class="num-r">2560</td><td>yes: its child</td></tr>
<tr><td class="num-r">2</td><td>2816, Cage</td><td class="num-r">2560</td><td>2560 &lt; 2816? yes, move on; 7424 &lt; 2816? no</td><td class="num-r">7424</td><td><strong>no: Cage has no child</strong></td></tr>
<tr><td class="num-r">3</td><td>7424, Zugzwang</td><td class="num-r">7424</td><td>7424 &lt; 7424? no</td><td class="num-r">7424</td><td>yes: its child</td></tr>
</tbody></table></div>
<div class="col">
<p>At <code>i</code> = 2, <code>x</code> has gone past Cage: that is how the code knows it was never tried. At <code>i</code> = 3, <code>x</code> is already in the right place and does not move.</p>
<p><strong>Equal scores.</strong> Two cards never tried have the same mean and the same prior, so the same score. <code>ties</code> counts the choices that share the best score, and one of them is drawn. With three choices A, B and C at 0.758:</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Choice</th><th class="num-r">ties</th><th>What happens</th><th>Its chance at the end</th></tr></thead>
<tbody>
<tr><td>A</td><td class="num-r">1</td><td>it is in front</td><td>1/2 (B does not replace it) × 2/3 (nor does C) = 1/3</td></tr>
<tr><td>B</td><td class="num-r">2</td><td>it replaces A one time in 2</td><td>1/2 × 2/3 (C does not replace it) = 1/3</td></tr>
<tr><td>C</td><td class="num-r">3</td><td>it replaces the one in front one time in 3</td><td>1/3</td></tr>
</tbody></table></div>
<div class="col">
<p>Always keeping the first would favour the smallest numbers, such as the square a1. And why <code>1e-12</code>? The computer rounds its results: two scores that should be equal can differ at the 16th digit. Below 0.000000000001 of difference, they count as equal.</p>
</div>
<h3 id="s3-tree"><span class="num">3.5</span>Watch the tree grow</h3>
<div class="col">
<p>Here the AI itself runs in the page, on the same example. <strong>Next step</strong> follows one iteration, choice after choice, then its random game. <strong>Run</strong> goes on by itself up to 20 000 iterations. Click a node to see its position and its choices.</p>
</div>
<div class="widget" id="w-tree">
  <div class="widget-head">
    <div class="widget-title"><span id="wt-n">0</span> iterations</div>
    <div class="controls">
      <button id="wt-step" type="button">Next step ▶</button>
      <button id="wt-one" type="button">+ 1 iteration</button>
      <button id="wt-run" type="button">Run ▶▶</button>
      <button id="wt-again" type="button">Start again</button>
    </div>
  </div>
  <div class="log" id="wt-say" aria-live="polite">Loading the AI…</div>
  <div class="wt-scroll"><svg id="wt-tree" role="group" aria-label="the search tree"></svg></div>
  <p class="wt-key"><span class="b">Black decides</span><span class="w">White decides</span><span>the number: its visits</span><span>the bar: the share of games won by the side that decides</span><span>+3: three more choices, not drawn</span><span class="p">the path followed, or the action that would be played now</span></p>
  <div class="wt-low">
    <svg id="wt-board" viewBox="0 0 300 300" role="img" aria-label="the position"></svg>
    <div id="wt-rows"></div>
  </div>
</div>
<div class="note">The search is the one of the previous sections, up to about 3 000 iterations. Then a browser rounds one operation differently, one random draw changes, and all the games that follow are others. The visits at the end are not the same, but Cage is played in both.</div>
</section>

<section id="s4">
<h2><span class="num">4</span>The four settings of the search</h2>
<h3 id="s4-share"><span class="num">4.1</span>The share of the cards: now or later?</h3>
<div class="col">
<p>In the example, <em>p</em> was 0.85 for “no card” and 0.05 for each card. Where does it come from? If 3 cards must be played during the 22 turns that are left, about 3 turns in 23 are the turn of a card. So the cards together get:</p>
</div>
<div class="formula">share of the cards = number of cards / (turns left + 1),    between 0.15 and 0.5
turns left         = (free squares − 8) / 2</div>
<div class="widget" id="w-share">
  <div class="widget-head">
    <div class="widget-title">The share of the search given to the cards</div>
    <div class="controls">
      <label for="wh-c">playable cards <input id="wh-c" type="range" min="1" max="5" step="1" value="3"> <span id="wh-cv"></span></label>
      <label for="wh-f">free squares <input id="wh-f" type="range" min="6" max="56" step="1" value="52"> <span id="wh-fv"></span></label>
    </div>
  </div>
  <div style="overflow-x:auto"><svg id="wh-svg" width="860" height="70" viewBox="0 0 860 70" role="img" aria-label="share of the cards"></svg></div>
  <div class="readout" id="wh-out"></div>
</div>
<div class="col">
<p>In the example: 52 free squares, 22 turns left, 3 / 23 = 0.13, below the minimum. So 0.15, that is 0.05 for each of the three cards.</p>
<p><strong>It is the setting that counts.</strong> The previous version gave half of its search to the cards at every turn. “No card” was then studied too little, looked worse than it is, and the cards were spent too early: at the 9th half-move (median) instead of the 18th. Matches between the two versions, 1 000 games each, 20 000 iterations a move, the same hands on both sides:</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Smallest share of the cards</th><th class="num-r">0.05</th><th class="num-r">0.15</th><th class="num-r">0.3</th><th class="num-r">0.5</th></tr></thead>
<tbody>
<tr><td>score against the previous version</td><td class="num-r">66.3 %</td><td class="num-r"><strong>66.8 %</strong></td><td class="num-r">62.7 %</td><td class="num-r">49.5 %</td></tr>
</tbody></table></div>
<div class="col">
<p>66.8 % ± 2.7 is worth +121 Elo. Between 0.05 and 0.15 there is no measurable difference (51.7 % ± 2.7 when they meet); 0.15 was kept.</p>
</div>
{c_priors}

<h3 id="s4-ucb"><span class="num">4.2</span>The squares of an effect: no opinion</h3>
<div class="col">
<p>Meteors closes two squares among 52. Which ones? The AI must have no opinion, since the card is what we measure. But trying 52 squares at every node would waste the search. So the number of squares it works with grows slowly with the visits <em>n</em> of the node:</p>
</div>
<div class="tbl"><table>
<thead><tr><th>Visits of the node</th><th class="num-r">0</th><th class="num-r">24</th><th class="num-r">99</th><th class="num-r">399</th></tr></thead>
<tbody><tr><td>squares in play, 2 × √(n + 1)</td><td class="num-r">2</td><td class="num-r">10</td><td class="num-r">20</td><td class="num-r">40</td></tr></tbody></table></div>
<div class="col">
<p>New squares are drawn at random. Among those already tried, the AI takes the highest <strong>Q + 0.7 × √(ln N / n)</strong>. For a node with 399 visits: a square that wins 55 % in 40 visits scores 0.55 + 0.27 = 0.82; another that wins 45 % in 6 visits scores 0.45 + 0.70 = 1.15. The second one is visited again: we hardly know it.</p>
</div>
<details><summary>The code: Search::by_ucb</summary>
{c_ucb}
</details>

<h3 id="s4-guide"><span class="num">4.3</span>The slides: a small guide</h3>
<div class="col">
<p>Slides are different: slides drawn blindly would make games that look nothing like Yolah. So each slide a → b gets a <strong>mark</strong>, the sum of ten simple counts, each multiplied by a weight. Here is the best slide of a real position, d5-d7:</p>
</div>
<div class="twocol wide with-board">
<div class="diagram" id="d-guide"></div>
<div class="tbl"><table>
<thead><tr><th>Black slides d5-d7</th><th class="num-r">count</th><th class="num-r">weight</th><th class="num-r">adds</th></tr></thead>
<tbody>
<tr><td>slides possible from d7</td><td class="num-r">8</td><td class="num-r">0.175</td><td class="num-r">+1.40</td></tr>
<tr><td>slides possible from d5, given up</td><td class="num-r">6</td><td class="num-r">−0.284</td><td class="num-r">−1.71</td></tr>
<tr><td>free neighbours of d7</td><td class="num-r">6</td><td class="num-r">0.420</td><td class="num-r">+2.52</td></tr>
<tr><td>free neighbours of d5, given up</td><td class="num-r">2</td><td class="num-r">−0.338</td><td class="num-r">−0.68</td></tr>
<tr><td>enemy pieces that could slide to d7</td><td class="num-r">2</td><td class="num-r">0.488</td><td class="num-r">+0.98</td></tr>
<tr><td>enemy pieces next to d7</td><td class="num-r">1</td><td class="num-r">−0.452</td><td class="num-r">−0.45</td></tr>
<tr><td>the same, more if nearly enclosed</td><td class="num-r">1</td><td class="num-r">0.978</td><td class="num-r">+0.98</td></tr>
<tr><td>our other pieces next to d7</td><td class="num-r">0</td><td class="num-r">−0.675</td><td class="num-r">0</td></tr>
<tr><td>free squares within 2 of d7</td><td class="num-r">13</td><td class="num-r">0.182</td><td class="num-r">+2.37</td></tr>
<tr><td>enemy pieces next to d5, left</td><td class="num-r">2</td><td class="num-r">−0.493</td><td class="num-r">−0.99</td></tr>
<tr><td><strong>mark</strong></td><td></td><td></td><td class="num-r"><strong>+4.42</strong></td></tr>
</tbody></table></div>
</div>
<div class="col">
<p>The chance of a slide is e<sup>mark</sup> divided by the sum of e<sup>mark</sup> over all the slides. Here d5-d7 has 25 %. The last of the 35 slides, g4-g1, has a mark of −2.73 and a chance of 0.02 %.</p>
<p>The weights were not chosen by hand. The alpha-beta with the NNUE network played 160 games without cards, and the weights were fitted so that the slide it played in each of 6 103 positions gets the largest chance (<code>doc/final_deck_guide.py</code>). There are four sets of weights, for four phases of the game. The guide says nothing about the cards: they were not in those games.</p>
<p>The same chances are used as <em>p</em> in the tree, for the steps “from” and “to”.</p>
</div>

<h3 id="s4-playout"><span class="num">4.4</span>The end of the game, at random</h3>
<div class="col">
<p>Each iteration finishes a whole game, cards included. When does a card fall in it? With 9 turns left and one card, the chance is 1/10 at this turn, then 1/9, then 1/8… The card falls at each turn with the same chance, and stays in the hand one time in ten.</p>
<p>A counter serves only just after the right card. When it has a target, should it be played, or kept for a better one? No fixed figure is right, so the search <strong>learns it</strong>. For each side and each counter, it counts the games where it was played when it could be, and those where it was kept. Here is Mason in the search of the example:</p>
</div>
<div class="tbl"><table>
<thead><tr><th>Mason, White</th><th class="num-r">Games</th><th class="num-r">Points</th><th class="num-r">Share</th></tr></thead>
<tbody>
<tr><td>played</td><td class="num-r">13 196</td><td class="num-r">4 370</td><td class="num-r">33.1 %</td></tr>
<tr><td>kept</td><td class="num-r">3 755</td><td class="num-r">1 206</td><td class="num-r">32.1 %</td></tr>
</tbody></table></div>
<div class="col">
<p>The chance to play it compares the gap between the two shares with its uncertainty: here 0.87. The gap is only one point, but thousands of games support it; with ten times fewer, the chance would be 0.63. It is a rule to choose, not the true probability that playing is better: the games of a search are not independent of one another. Without any game it is 1/2, and it stays between 0.1 and 0.9, so that both are always tried. These counts start again from zero at each move. When several counters have a target, each is asked in turn, in a random order, until one is played.</p>
</div>
{c_card}
{c_chance}
{c_playout}
<div class="note"><strong>Why no network here?</strong> The network of Yolah has never seen a card. For it, a hand of five cards is worth an empty hand. Finishing the games lets the cards speak for themselves: a card is worth what the games won with it are worth.</div>

<h3 id="s4-code"><span class="num">4.5</span>The whole iteration</h3>
<div class="col">
<p>With the four settings in place, this is the iteration of section 3.1. The part left out (<code>...</code>) chooses <code>q</code> at the steps 1 to 4: with the guide for a slide (4.3), without an opinion for a square (4.2), at random once a node has been added.</p>
</div>
{c_iter}
</section>

<section id="s5">
<h2><span class="num">5</span>Step 1: from 200 000 results to the first prices</h2>
<h3 id="s5-model"><span class="num">5.1</span>The strength of a hand</h3>
<div class="col">
<p>Each card <em>c</em> has a strength, a number of Elo points, that we are looking for. The strength of a hand is the <strong>sum</strong> of its cards. The difference between the two hands gives the chance to win:</p>
</div>
<div class="formula">chance of A = 1 / (1 + 10^(−(strength of A − strength of B) / 400))</div>
<div class="col">
<p>An example with four strengths of the campaign <code>decks2</code>: Quadrants for the opponent (Cadrans), 5 turns, +536; Free jump +395; Blast (Explosion) +395; Embargo, 6 turns, +102.</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Hand A</th><th>Hand B</th><th class="num-r">Difference</th><th class="num-r">Chance of A</th></tr></thead>
<tbody>
<tr><td>Free jump, Embargo (497)</td><td>nothing (0)</td><td class="num-r">+497</td><td class="num-r">95 %</td></tr>
<tr><td>Free jump, Embargo (497)</td><td>Blast (395)</td><td class="num-r">+102</td><td class="num-r">64 %</td></tr>
<tr><td>Free jump, Embargo (497)</td><td>Quadrants (536)</td><td class="num-r">−39</td><td class="num-r">44 %</td></tr>
</tbody></table></div>
<h3 id="s5-fit"><span class="num">5.2</span>Finding the strengths</h3>
<div class="col">
<p>In reality we know the results, not the strengths. The calculation goes the other way: start with every strength at 0, predict each game, look at the errors, correct the strengths, and start again until nothing moves. A card whose hands win more than predicted goes up. Since the other cards of both hands are in the sum, a weak card does not become strong by being drawn beside a strong one.</p>
</div>
<div class="col">
<p>An example with three made-up cards of strengths 200, 100 and 0. 40 000 results are drawn with these strengths, and the calculation sees only the results:</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th></th><th class="num-r">Card 1</th><th class="num-r">Card 2</th><th class="num-r">Card 3</th></tr></thead>
<tbody>
<tr><td>start</td><td class="num-r">0</td><td class="num-r">0</td><td class="num-r">0</td></tr>
<tr><td>after 1 round</td><td class="num-r">+175</td><td class="num-r">+88</td><td class="num-r">+4</td></tr>
<tr><td>after 2 rounds</td><td class="num-r">+199</td><td class="num-r">+103</td><td class="num-r">+5</td></tr>
<tr><td>after 3 rounds</td><td class="num-r">+200 ± 6</td><td class="num-r">+104 ± 5</td><td class="num-r">+5 ± 5</td></tr>
<tr><td><strong>the true strengths</strong></td><td class="num-r"><strong>+200</strong></td><td class="num-r"><strong>+100</strong></td><td class="num-r"><strong>0</strong></td></tr>
</tbody></table></div>
{c_fit}
<div class="col">
<ul>
<li><code>X</code> has one line per game and one column per card: +1 if Black holds it, −1 if White does, and a column of 1 for Black's advantage.</li>
<li><code>y</code> is the result: 1, 0.5 or 0. <code>p</code> is the prediction, and <code>y - p</code> the error.</li>
<li><code>w</code> holds the strengths; <code>w += d</code> corrects them.</li>
<li>The rest of the function gives the interval (± 6). The two games of a pair of hands are counted together there, since they share their opening.</li>
</ul>
</div>
<h3 id="s5-price"><span class="num">5.3</span>The price</h3>
<div class="col">
<p>1 point for 20 Elo, and at least 1. Free jump: 395 / 20 = 19.7, so 20 points. Embargo, 6 turns: 5.</p>
<p>Is a price that adds up fair? Two checks on <code>decks2</code> say yes on average. The sum of the strengths predicts the score within 0.2 % when one hand has more cards than the other. And hands of nearly equal sums score between 49 and 50 %, whatever their number of cards (13 000 games).</p>
<p>But a sum does not see which card meets which. Quadrants for the opponent, 5 turns, against a hand that holds Liberation (Libération), a counter: 620 Elo less than the sum says. That is what the draft is for (section 6): the player who sees Quadrants can buy Liberation.</p>
</div>
<div class="note"><strong>These strengths are provisional.</strong> The rules of the counters, of the Shields, of Forbidden zone and of Abnegation have changed since this campaign (section 8).</div>
</section>

<section id="s6">
<h2><span class="num">6</span>Step 2: the draft, how the AI buys its cards</h2>
<div class="col">
<p>In the real game, the hands are not random: each player buys its own. Each has a credit, 30 points for example, and at most 5 cards. At each turn both choose a card <strong>at the same time</strong>, or pass, then see the two choices. To pass is final. Both may take the same card.</p>
<p>The AI does not use the strengths of section 5 here. They are averages over random hands, and trusting them would be a vicious circle: a badly measured card would be bought badly, for ever. Only the prices come from them. To know what a card is worth <strong>now</strong>, with these two hands and these credits, the AI takes it and plays games.</p>
</div>
<h3 id="s6-pair"><span class="num">6.1</span>Trying a card</h3>
<div class="diagram wide" id="d-draft"></div>
<div class="col">
<p>The rest of the draft is imagined by a small tree, with thousands of random games: it only has to give credible hands. The two games are played by the AI of sections 3 and 4, with few iterations a move. Their result counts for the card of A, and the opposite result for the card of B: every pair of games teaches something about both.</p>
</div>
{c_turn}
<h3 id="s6-rounds"><span class="num">6.2</span>Four rounds: fewer cards, better games</h3>
<div class="col">
<p>The result of one game says little, and there are 113 cards. So the AI starts with many quick games on all the cards, then puts its time on the best ones. At the first turn:</p>
</div>
<div class="tbl wide"><table>
<thead><tr><th>Round</th><th class="num-r">Iterations a move</th><th class="num-r">Games</th><th class="num-r">Choices in the race</th></tr></thead>
<tbody>
<tr><td>1</td><td class="num-r">50</td><td class="num-r">2 400</td><td class="num-r">114 (113 cards, and passing)</td></tr>
<tr><td>2</td><td class="num-r">100</td><td class="num-r">1 200</td><td class="num-r">48</td></tr>
<tr><td>3</td><td class="num-r">200</td><td class="num-r">600</td><td class="num-r">20</td></tr>
<tr><td>4</td><td class="num-r">400</td><td class="num-r">300</td><td class="num-r">8</td></tr>
</tbody></table></div>
<div class="col">
<ul>
<li><strong>No card is lost.</strong> Those that leave the race go to a reserve. For each player, one pair of games in five tries one of them again: a card that a hurried AI plays badly can come back when the games get better.</li>
<li><strong>Old games fade.</strong> From one round to the next, the earlier games keep a quarter of their weight: they were played less well.</li>
<li><strong>The last round</strong> gives its games to the most promising cards. The card bought is drawn among the most played ones, in proportion to their games, without those that have less than half the games of the first. A player who always bought the same card would be easy to answer.</li>
</ul>
</div>
<h3 id="s6-example"><span class="num">6.3</span>A whole draft, turn by turn</h3>
<div class="col">
<p>A real draft of the program, with 24 cards for sale and ten times fewer games than the full settings, so that it can be played again in a few minutes. For each player: the best scores at the end of the turn, and in blue the card bought.</p>
</div>
<div class="widget" id="w-draft">
  <div class="widget-head">
    <div class="widget-title" id="wd-t"></div>
    <div class="controls"><button id="wd-prev" type="button">◀ back</button><button id="wd-next" type="button">next ▶</button></div>
  </div>
  <div class="wd-two"><div id="wd-A"></div><div id="wd-B"></div></div>
  <div class="log" id="wd-say"></div>
</div>
<div class="note"><strong>With so few games, a choice owes much to chance.</strong> The score counts one win and one loss more than the games played, and the games shown are those of the last round only. The full settings play ten times more. The prices are provisional too: a card bought in nearly every draft, and winning, is too cheap. That is what the phase <code>drafts</code> is for.</div>
</section>

<section id="s7">
<h2><span class="num">7</span>The campaigns</h2>
<div class="tbl wide"><table>
<thead><tr><th>Phase</th><th>Question</th><th>Games</th></tr></thead>
<tbody>
<tr><td><code>decks</code></td><td>the strength of each card, with the previous AI (<code>mctsgemini</code>)</td><td>200 000</td></tr>
<tr><td><code>ai2</code></td><td>is the corrected AI (<code>mctsgemini2</code>) stronger, and with which share? (section 4.1)</td><td>6 matches of 1 000</td></tr>
<tr><td><strong><code>decks2</code></strong></td><td>the strength of each card, with the corrected AI. The same openings and hands as <code>decks</code>, without the two Kings (Roi) 78 and 79, removed from the game. It gives the figures of section 5</td><td>200 000</td></tr>
<tr><td><code>ai3</code></td><td>is the AI stronger since it learns when to play a counter in the random games? (section 4.4) Not run yet</td><td>4 000</td></tr>
<tr><td><code>conv</code></td><td>do the results move when the AI thinks longer, 1 000, 5 000 or 80 000 iterations a move? Not run yet</td><td>72 tasks</td></tr>
<tr><td><code>drafts</code></td><td>which cards does the AI buy, and do they win? 128 drafts under each of six sets of rules (30 or 40 points, random credit, highest price, cards removed). Not run yet</td><td>768 drafts, 16 games each</td></tr>
</tbody></table></div>
{block('on the cluster, in tmp/deck', """
python3 cluster/plan.py decks2                             # writes the list of the 40 tasks (9 to 15 hours each)
bash cluster/run.sh submit decks2                          # sends them
bash cluster/run.sh status decks2                          # done, running, waiting
bash cluster/run.sh resubmit decks2                        # those that were lost
python3 cluster/strength.py decks2 > cluster/strength2.md  # the strength and the price of each card
""", 'bash')}
{block('on one computer, in tmp/deck', """
./build.sh
./deck list                                                # the cards and their numbers
./deck match --ai-a "mctsgemini2,it=2000" --ai-b "mctsgemini,it=2000" --hands "11,29;10,44" --n 4
./deck selftest                                            # the checks of the prototype
""", 'bash')}
<details><summary>Before this AI: the alpha-beta, and why it was left</summary>
<div class="col">
<p>The first AI of the prototype was an alpha-beta of 3 or 4 half-moves with the NNUE network, and each card was measured alone against an empty hand (phases <code>a</code> to <code>tpb</code>). It had three faults for this work:</p>
<ul>
<li>it needed a value for a card still in hand, set by us: this is an opinion on the cards, and it decided when they were played;</li>
<li>it kept only the 8 or 10 best actions of a card, sorted by a network that does not know the cards;</li>
<li>a card alone against nothing says little of a hand: counters answer cards, and cards help each other.</li>
</ul>
<p>Its options, its phases and its results are still described in <code>tmp/deck/README.md</code>, with the phases <code>pilot</code>, <code>m</code>, <code>m2</code> and <code>ai</code> that led to the present AI.</p>
</div>
</details>
</section>

<section id="s8">
<h2><span class="num">8</span>What the measure does not say</h2>
<div class="col">
<ul>
<li><strong>It is the strength of a card played by this AI.</strong> A better player could make more of a card, or answer it better.</li>
<li><strong>The hands are visible.</strong> A card that lives by surprise is not measured as such.</li>
<li><strong>The strengths of section 5 come from random hands.</strong> There, a counter is worth what it brings against an average hand. In a draft (section 6), the player who sees the opponent's cards can buy the right counter: its price may have to change.</li>
<li><strong>The squares of Abnegation (Abnégation) are not random in the random games.</strong> There, a count of moves ranks them: with squares at random the card loses, keeping it in hand looks bad, and the AI spends it too early. In the tree, every square is possible.</li>
<li><strong>The rules have changed since <code>decks2</code>.</strong> On 30 December 2026: counters without rest, a turn that goes on after a counter stopped by a Shield, Liberation playable under the Embargo that forbids cards, and every square possible for Forbidden zone and Abnegation. The strengths of these cards are to be measured again.</li>
</ul>
</div>
<h3 id="s8-checks"><span class="num">8.1</span>Checks</h3>
<div class="col">
<ul>
<li><code>bash test/final_deck_mcts_check.sh</code>: the commented code of this page and the prototype, in one program, on games with random hands. The same actions, the same playable cards, the same move chosen, the same next random number, the same whole games.</li>
<li><code>bash test/final_deck_mcts_check.sh exemple</code>: the search of section 3, with the numbers of the slider.</li>
<li><code>node test/deck_ai_tree_check.mjs</code>: the search that runs in section 3.5 against the same code compiled for the computer, up to 20 000 iterations.</li>
<li><code>bash test/final_deck_draft_check.sh</code>: the commented draft against the prototype, 64 drafts number for number; with <code>exemple</code>, the draft of section 6.3.</li>
<li><code>bash test/final_deck_measure_check.sh</code>: the commented games, strengths and guide against the prototype. The same games line for line, the same tables, the same weights.</li>
<li><code>python3 doc/build_deck_doc.py</code> builds this page, and stops if an extract is no longer the code of <code>doc/final_deck_mcts.cpp</code> or <code>doc/final_deck_strength.py</code>.</li>
</ul>
</div>
</section>
<footer class="col" style="margin-top:56px; padding-top:14px; border-top:1px solid var(--rule); font-family:var(--font-display); font-size:13px; color:var(--ink-3)">
Repository state: 31 December 2026. Times measured on one thread.
</footer>
</main>
</div>'''

diagrams = 'const SEARCH = ' + json.dumps(SEARCH) + ';\n' + r'''
/* a board: rows from 8 to 1; marks: {square: colour}; arrow: [from, to] */
function board(id, rows, marks, arrow, label) {
  const C = 34, X = 22, Y = 6;
  let s = "";
  const at = q => [X + (q.charCodeAt(0) - 97) * C + C / 2, Y + (8 - Number(q[1])) * C + C / 2];
  rows.forEach((row, r) => [...row].forEach((c, f) => {
    const x = X + f * C, y = Y + r * C, q = "abcdefgh"[f] + (8 - r);
    s += `<rect x="${x}" y="${y}" width="${C}" height="${C}" style="fill:${c === "#" ? "var(--hole)" : (marks || {})[q] || "var(--paper)"};stroke:var(--rule)"/>`;
    if (c === "B" || c === "W")
      s += `<circle cx="${x + C / 2}" cy="${y + C / 2}" r="11" style="fill:${c === "B" ? "#1b1f26" : "#ffffff"};stroke:${c === "B" ? "#8b94a3" : "#1b1f26"};stroke-width:1.5"/>`;
  }));
  for (let i = 0; i < 8; i++) {
    s += T(X - 9, Y + i * C + C / 2 + 4, String(8 - i), "dg-lbl", "middle") + T(X + i * C + C / 2, Y + 8 * C + 15, "abcdefgh"[i], "dg-lbl", "middle");
  }
  if (arrow) { const [x1, y1] = at(arrow[0]), [x2, y2] = at(arrow[1]); s += `<path class="dg-a acc" style="stroke-width:2.6" d="M${x1},${y1} L${x2},${y2}"/>`; }
  svg(id, X + 8 * C + 6, Y + 8 * C + 22, s, label);
}
board("d-board", ["#..B...#", "........", "........", "W..BW...", "B..WB..W", "........", "........", "#......#"],
      {a6: "var(--accent-soft)", b6: "var(--accent-soft)", b5: "var(--accent-soft)", b4: "var(--accent-soft)"}, null,
      "the position: in blue, the four free squares around the white piece a5, that Cage would close");
board("d-guide", ["#......#", ".....W..", "#.W.#...", "..WB#...", "...##.B.", "..BWB..#", "..#.#...", "##...#.#"], {d7: "var(--accent-soft)"}, ["d5", "d7"],
      "the slide d5-d7");

/* 1 the two steps */
(function () {
  let s = T(10, 14, "step 1: a first set of values", "dg-lbl") + T(112, 134, "step 2: refining with the draft", "dg-lbl");
  s += B(10, 24, 180, 62, "two random hands", ["2 to 5 cards each"]) + A(190, 55, 238, 55)
     + B(238, 24, 180, 62, "the same AI, twice", ["hands exchanged"], "k-acc") + A(418, 55, 466, 55)
     + B(466, 24, 180, 62, "a strength per card", ["from 200 000 results"], "k-w") + A(646, 55, 694, 55)
     + B(694, 24, 180, 62, "the first prices", ["1 point for 20 Elo"], "k-good");
  s += P("M784,86 L784,112 L100,112 L100,142", "acc");
  s += B(10, 144, 180, 62, "a draft", ["the AI buys its cards"], "k-acc") + A(190, 175, 238, 175)
     + B(238, 144, 180, 62, "the two hands play", ["whole games"], "k-acc") + A(418, 175, 466, 175)
     + B(466, 144, 180, 62, "bought? winning?", ["card by card"], "k-w") + A(646, 175, 694, 175)
     + B(694, 144, 180, 62, "corrected prices", ["to come"], "k-dim");
  s += P("M784,206 L784,226 L100,226 L100,208", "dash") + T(442, 242, "again, until no card is too cheap", "dg-lbl", "middle");
  svg("d-path", 884, 250, s, "step 1: random hands, games, strengths, first prices; step 2: drafts, games, corrected prices");
})();

/* 6.1 trying a card */
(function () {
  const t = [["1  take", ["A takes the card to try,", "B takes one too"], "k-acc"], ["2  finish the draft", ["quickly, by a small", "tree of choices"], ""],
             ["3  play two games", ["the AI, whole games,", "colours exchanged"], "k-b"], ["4  note the result", ["for the card of A, and", "the opposite for B's"], "k-w"]];
  let s = "";
  t.forEach(([a, b, k], i) => { const x = 10 + i * 218; s += B(x, 14, 180, 74, a, b, k); if (i < 3) s += A(x + 180, 51, x + 218, 51); });
  svg("d-draft", 854, 100, s, "trying a card in the draft");
})();

/* 3.1 one iteration */
(function () {
  const t = [["1  go down", ["in the tree, to the", "most promising choice"], "k-acc"], ["2  add", ["the first choice that", "is not in the tree yet"], "k-acc"],
             ["3  finish the game", ["at random, cards", "included, to its end"], "k-b"], ["4  go back up", ["a visit, and the result,", "for each node used"], "k-w"]];
  let s = "";
  t.forEach(([a, b, k], i) => { const x = 10 + i * 218; s += B(x, 14, 180, 74, a, b, k); if (i < 3) s += A(x + 180, 51, x + 218, 51); });
  s += P("M754,88 L754,116 L100,116 L100,90", "dash") + T(427, 134, "20 000 times, then the most visited choice is played", "dg-lbl", "middle");
  svg("d-iter", 854, 142, s, "the four parts of an iteration");
})();

/* 3.2 the tree */
(function () {
  const X = [10, 158, 306, 454, 602, 762];
  const cols = ["", "which card?", "which piece?", "from", "to", "White's turn"];
  let s = "";
  cols.forEach((c, i) => { if (c) s += T(X[i] + 56, 14, c, "dg-lbl", "middle"); });
  const N = (c, y, t, v, k) => B(X[c], y, 112, 38, t, v, k || "");
  const L = (c, y1, y2, on) => A(X[c] + 112, y1 + 19, X[c + 1], y2 + 19, on ? "acc" : "");
  s += L(0, 120, 30) + L(0, 120, 78) + L(0, 120, 126, 1) + L(0, 120, 174) + L(1, 126, 126, 1)
     + L(2, 126, 54) + L(2, 126, 102, 1) + L(2, 126, 150) + L(2, 126, 198) + L(3, 102, 54) + L(3, 102, 102, 1) + L(3, 102, 150) + L(3, 102, 198)
     + L(4, 102, 54) + L(4, 102, 102, 1) + L(4, 102, 150);
  s += N(0, 120, "position", "20 000", "") + N(1, 30, "no card", "3 587") + N(1, 78, "Meteors", "7 495") + N(1, 126, "Cage", "8 814", "k-acc") + N(1, 174, "Zugzwang", "104")
     + N(2, 126, "a5", "8 814", "k-acc") + N(3, 54, "d8", "3 084") + N(3, 102, "e4", "3 430", "k-acc") + N(3, 150, "a4", "1 894") + N(3, 198, "d5", "406")
     + N(4, 54, "c2", "655") + N(4, 102, "f4", "1 643", "k-acc") + N(4, 150, "h7", "209") + N(4, 198, "…", "the others", "k-dim")
     + N(5, 54, "Mason", "730") + N(5, 102, "no card", "891") + N(5, 150, "Tempo", "21");
  svg("d-tree", 884, 246, s, "the tree of the example, with the visits of each node");
})();

/* 3.3 the search, step by step */
(function () {
  const NAMES = ["no card", "Meteors", "Cage", "Zugzwang"], PR = [0.85, 0.05, 0.05, 0.05];
  const nf = n => String(n).replace(/\B(?=(\d{3})+$)/g, " ");
  const SAY = {
    1: "The first iteration: “no card”, the slide d8-e7, a game lost.",
    100: "Almost all the visits go to “no card”, which starts with 0.85 of the search.",
    1000: "“No card” still has almost all the visits. Cage has won 1 game of 3.",
    2000: "Meteors wins its new games, 70 %, and is visited more often.",
    3000: "All the last iterations went to Meteors.",
    5000: "Cage was tried again and won: 74 % of 962 games. Meteors still has the most visits: the search would play it.",
    7000: "All the last iterations went to Cage: it is now the most visited.",
    10000: "White answers better, and the Q of Cage comes down: the others are visited again.",
    20000: "The end. The four scores are close: the visits go to whichever is in front, and that brings its score down. Cage has the most visits: it is played."};
  function render() {
    const [N, play, ...c] = SEARCH[Number($("ws-i").value)];
    $("ws-n").textContent = nf(N);
    let s = T(10, 16, "choice", "dg-lbl") + T(100, 16, "visits", "dg-lbl") + T(480, 16, "Q", "dg-lbl", "end") + T(660, 16, "0.7 × p × √(N + 1) / (1 + n)", "dg-lbl", "end") + T(760, 16, "score", "dg-lbl", "end");
    const most = Math.max(...c.map(x => x[0]));
    c.forEach(([n, q], i) => {
      const y = 34 + i * 44, w = 270 * n / N, b = 0.7 * PR[i] * Math.sqrt(N + 1) / (1 + n);
      s += T(10, y + 17, NAMES[i], "dg-t");
      s += `<rect x="100" y="${y}" width="${Math.max(w, n ? 1.5 : 0)}" height="24" rx="3" style="fill:${n === most ? "var(--accent)" : "var(--neutral)"}"/>`;
      s += T(108 + w, y + 17, nf(n), "dg-s");
      s += T(480, y + 17, n ? (q / 100).toFixed(3) : "–", "dg-m", "end") + T(660, y + 17, b.toFixed(3), "dg-m", "end") + T(760, y + 17, n ? (q / 100 + b).toFixed(3) : "–", "dg-m", "end");
    });
    s += T(100, 222, "if the search stopped here, it would play: " + play, "dg-t");
    $("ws-svg").innerHTML = s;
    $("ws-out").textContent = SAY[N] || "";
    $("ws-prev").disabled = Number($("ws-i").value) === 0;
    $("ws-next").disabled = Number($("ws-i").value) === SEARCH.length - 1;
  }
  const go = d => { $("ws-i").value = String(Number($("ws-i").value) + d); render(); };
  $("ws-i").addEventListener("input", render);
  $("ws-prev").addEventListener("click", () => go(-1));
  $("ws-next").addEventListener("click", () => go(1));
  render();
})();

/* 4.1 the share of the cards */
(function () {
  function render() {
    const c = Number($("wh-c").value), f = Number($("wh-f").value);
    $("wh-cv").textContent = c; $("wh-fv").textContent = f;
    const left = Math.max(1, Math.trunc((f - 8) / 2)), raw = c / (left + 1), part = Math.min(0.5, Math.max(0.15, raw)), W = 840, w0 = W * (1 - part);
    let s = `<rect x="10" y="10" width="${w0}" height="34" style="fill:var(--accent-soft);stroke:var(--accent)"/>` + T(10 + w0 / 2, 32, "no card " + (1 - part).toFixed(2), "dg-t", "middle");
    for (let i = 0; i < c; i++) s += `<rect x="${10 + w0 + i * W * part / c}" y="10" width="${W * part / c}" height="34" style="fill:var(--black-soft);stroke:var(--black-pc)"/>`;
    s += T(850, 62, `${c} card${c > 1 ? "s" : ""}: ${part.toFixed(2)}`, "dg-s", "end");
    $("wh-svg").innerHTML = s;
    $("wh-out").textContent = `turns left ${left}   ${c} / ${left + 1} = ${raw.toFixed(2)}` + (raw < 0.15 ? "  → the minimum, 0.15" : raw > 0.5 ? "  → the maximum, 0.50" : "") + `   for each card: ${(part / c).toFixed(3)}`;
  }
  $("wh-c").addEventListener("input", render); $("wh-f").addEventListener("input", render);
  render();
})();
''' + 'const DRAFT = ' + json.dumps(draft_example()) + ';\n' + open('doc/src/deck_ai/draft.js').read() + open('doc/src/deck_ai/puct.js').read() + open('doc/src/deck_ai/tree.js').read()
body = ''.join(x if k % 2 else re.sub(r'(?<=\d) (?=\d{3}\b|%)', '\u00a0', x)     # 20 000, 66 %: not cut at the end of a line
               for k, x in enumerate(re.split(r'(<script.*?</script>|<svg.*?</svg>)', body, flags=re.S)))
extra = '<style>' + open('doc/src/deck_ai/style.css').read() + '.widget svg text { font-family: var(--font-display); } .with-board { grid-template-columns: 340px minmax(0, 1fr); } @media (max-width: 760px) { .with-board { grid-template-columns: minmax(0, 1fr); } }</style>'
engine = '<script id="tree-engine">' + compiled('doc/src/deck_ai/engine.cpp', 'SearchEngine', ['doc/final_deck_cards.cpp'],
                                                    {'traced_player.cpp': traced_player()}, memory_mb=64) + '</script>'
out = head + '\n' + extra + '\n' + body + '\n' + engine + '\n' + tail_a + '\n' + diagrams + '\n' + tail_b + '\n'
open('doc/deck_ai.html', 'w').write(out)
print(len(out))
