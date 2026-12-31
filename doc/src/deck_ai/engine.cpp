// The search of doc/deck_ai.html, section 3.5, compiled to WebAssembly by doc/build_deck_doc.py.
//
// It is the player itself: traced_player.cpp is doc/final_deck_mcts.cpp, where the build adds calls
// to the see_... functions below. They only look, so the search stays the same number for number
// (test/deck_ai_tree_check.mjs).
#include "final_deck_mcts.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <unordered_map>

namespace final_deck {
struct Row { int choice, n; double q, bonus; };            // a choice, its visits, the two terms of its score
struct Decision { std::vector<int> choices; std::vector<float> prior; };       // no prior: the squares of an effect (4.2)
struct Seen { int node, chosen; bool guided, fresh; std::vector<Row> rows; };  // a choice made on the way down

static bool FILMING = false;                               // while one iteration is followed step by step
static std::vector<St> FILM;                               // the positions of the random game
static std::vector<Seen> CHOICES;                          // the choices of the way down
static std::vector<int> WAY;                               // the nodes of the last iteration
static double RESULT = 0;                                  // 1: Black won it
static std::unordered_map<int, Decision> DECISIONS;        // by node: what can be chosen there
static std::unordered_map<int, St> STATES;                 // by node that ends a turn: its position
static std::vector<char> KINDS;                            // by node: c a card, s a square, f from, t to

static void see_state(int node, const St& s) { STATES.try_emplace(node, s); }
static void see_path(const std::vector<int>& path, double r) { WAY = path; RESULT = r; }
static void see_film(const St& s) { if (FILMING) FILM.push_back(s); }
static void see_kind(int node, char kind) {
    if (node >= int(KINDS.size())) KINDS.resize(size_t(node) + 1);
    KINDS[size_t(node)] = kind;
}
template<class S> std::vector<Row> rows_of(S& t, int node, int side) {
    const Decision& d = DECISIONS[node];
    std::vector<Row> r;
    for (size_t i = 0; i < d.choices.size(); i++) {
        const int x = t.child(node, d.choices[i]), n = x < 0 ? 0 : t.T[x].n, N = t.T[node].n;
        if (d.prior.empty() && !n) continue;               // a square never tried has no score
        r.push_back({d.choices[i], n, n ? t.T[x].w / n : t.mean_of(node, side),
                     d.prior.empty() ? 0.7 * std::sqrt(std::log(double(std::max(2, N))) / n) : 0.7 * d.prior[i] * std::sqrt(N + 1.0) / (1.0 + n)});
    }
    std::stable_sort(r.begin(), r.end(), [](const Row& a, const Row& b) { return a.q + a.bonus > b.q + b.bonus; });
    return r;
}
template<class S> int see_choice(S& t, int node, int side, int chosen, bool guided, bool fresh) {
    DECISIONS[node] = {t.choices, guided ? t.prior : std::vector<float>{}};
    if (FILMING) CHOICES.push_back({node, t.choices[size_t(chosen)], guided, fresh, rows_of(t, node, side)});
    return chosen;
}
}  // namespace final_deck

#define private public                                     // the page shows the inside of Search
#include "traced_player.cpp"
#undef private
using namespace final_deck;

static St real;
static const Hist no_past;
static std::mt19937_64 rng;
static std::unique_ptr<Search> search;
static std::vector<Node> before;                           // the tree before the iteration that is followed
static std::string answer;

static const char* say(std::string t) { answer = std::move(t); return answer.c_str(); }
static std::string num(double x) { char b[32]; snprintf(b, sizeof b, "%.4g", x); return b; }
template<class C, class F> std::string array(const C& c, F f) {
    std::string r = "[";
    for (const auto& x : c) r += (r.size() > 1 ? "," : "") + f(x);
    return r + "]";
}
static const auto str = [](int x) { return std::to_string(x); };
static std::string squares(uint64_t m) {
    std::vector<int> v;
    for (; m; m &= m - 1) v.push_back(std::countr_zero(m));
    return array(v, str);
}
static std::string board_of(const St& s) {
    const Raw r(s.p);
    return "[" + squares(r.pc[0]) + "," + squares(r.pc[1]) + "," + squares(r.hole) + "]";
}
static std::string rows_text(const std::vector<Row>& rows) {
    return array(rows, [](const Row& r) { return "[" + str(r.choice) + "," + str(r.n) + "," + num(r.q) + "," + num(r.bonus) + "]"; });
}
// The parents, found again from the lists of children.
static std::vector<int> parents() {
    std::vector<int> up(search->T.size(), -1);
    for (size_t i = 0; i < up.size(); i++)
        for (int x = search->T[i].first_child; x >= 0; x = search->T[x].next_sib) up[size_t(x)] = int(i);
    return up;
}

extern "C" {

// The example of the page (test/final_deck_mcts_check.sh exemple), and an empty tree.
void start() {
    static bool ready = false;
    if (!ready) { magic::init(); final_deck::init(); ready = true; }
    real = St{};
    for (auto [a, b] : {std::pair{0, 24}, {7, 31}, {63, 59}, {56, 32}}) real.p.play(Move(Square(a), Square(b)));
    deal(real, hbit(CAGE) | hbit(METEORES) | hbit(ZUGZWANG1), hbit(MACON) | hbit(TEMPO));
    rng.seed(7);
    search = std::make_unique<Search>(real, no_past, rng);
    before.clear(); DECISIONS.clear(); STATES.clear(); KINDS.assign(1, 'r');
    STATES.emplace(0, real);
}

int run(int n) {
    for (int i = 0; i < n; i++) search->iteration();
    return search->T[0].n;
}

// One iteration, with all that happens in it.
const char* follow() {
    before = search->T;
    FILM.clear(); CHOICES.clear();
    FILMING = true;
    search->iteration();
    FILMING = false;
    return say("{\"path\":" + array(WAY, str) + ",\"known\":" + str(int(before.size())) + ",\"result\":" + num(RESULT) + ",\"film\":" + array(FILM, board_of)
        + ",\"choices\":" + array(CHOICES, [](const Seen& c) {
              return "{\"node\":" + str(c.node) + ",\"chosen\":" + str(c.chosen) + ",\"guided\":" + str(c.guided) + ",\"fresh\":" + str(c.fresh) + ",\"rows\":" + rows_text(c.rows) + "}";
          }) + "}");
}

// The part of the tree to draw: the last path when `with_path`, then the most visited nodes, until
// `lines` lines and `depth` columns are full. With `old`, the visits are those before the last
// iteration. For each node: [node, parent, choice, visits, wins, side, kind, children not drawn].
const char* tree(int lines, int depth, int with_path, int old) {
    const std::vector<Node>& T = search->T;
    struct Drawn { int parent, column, kids; };
    std::map<int, Drawn> drawn{{0, {-1, 0, 0}}};
    std::vector<std::pair<int, int>> open;                 // (visits, −node): what may be drawn next
    auto parent = parents();
    int used = 1;
    auto draw = [&](int x) {
        Drawn& up = drawn[parent[size_t(x)]];
        if (up.kids++) used++;
        drawn[x] = {parent[size_t(x)], up.column + 1, 0};
    };
    if (with_path) for (int x : WAY) if (drawn[parent[size_t(x)]].column < depth) draw(x); else break;
    auto offer = [&](int x) {
        if (drawn[x].column >= depth) return;
        for (int c = T[size_t(x)].first_child; c >= 0; c = T[size_t(c)].next_sib) if (!drawn.count(c)) open.push_back({T[size_t(c)].n, -c});
    };
    std::vector<int> first;
    for (auto& [x, d] : drawn) first.push_back(x);
    for (int x : first) offer(x);
    while (!open.empty()) {
        const auto best = std::max_element(open.begin(), open.end());
        const int x = -best->second;
        open.erase(best);
        if (used >= lines && drawn[parent[size_t(x)]].kids) continue;
        draw(x); offer(x);
    }
    return say(array(drawn, [&](const auto& e) {
        const int x = e.first;
        int kids = 0;
        for (int c = T[size_t(x)].first_child; c >= 0; c = T[size_t(c)].next_sib) kids++;
        const bool there = !old || x < int(before.size());
        const Node& m = old && there ? before[size_t(x)] : T[size_t(x)];
        return "[" + str(x) + "," + str(e.second.parent) + "," + str(m.choice) + "," + str(there ? m.n : 0) + "," + num(there ? m.w : 0) + "," + str(m.side)
             + ",\"" + KINDS[size_t(x)] + "\"," + str(kids - e.second.kids) + "]";
    }));
}

// The choices at a node, with their present scores.
const char* rows(int node) {
    if (!DECISIONS.count(node)) return say("{\"rows\":[]}");
    const int first = search->T[size_t(node)].first_child;
    return say("{\"guided\":" + str(!DECISIONS[node].prior.empty()) + ",\"kind\":\"" + KINDS[size_t(first)] + "\",\"side\":" + str(search->T[size_t(first)].side)
               + ",\"rows\":" + rows_text(rows_of(*search, node, search->T[size_t(first)].side)) + "}");
}

// The position at a node: that of the last whole turn, and the squares decided since.
const char* position(int node) {
    const auto up = parents();
    std::string marks;
    for (; !STATES.count(node); node = up[size_t(node)])
        marks = "[\"" + std::string(1, KINDS[size_t(node)]) + "\"," + str(search->T[size_t(node)].choice) + "]" + (marks.empty() ? "" : "," + marks);
    return say("{\"board\":" + board_of(STATES.at(node)) + ",\"marks\":[" + marks + "]}");
}

// The action that would be played now, the most visited at each step: [node, choice, kind] each time.
const char* best() {
    std::vector<int> path;
    int x = 0;
    do path.push_back(x = search->most_visited(x)); while (!search->T[size_t(x)].turn_end && search->T[size_t(x)].first_child >= 0);
    return say(array(path, [](int i) { return "[" + str(i) + "," + str(search->T[size_t(i)].choice) + ",\"" + KINDS[size_t(i)] + "\"]"; }));
}

}
