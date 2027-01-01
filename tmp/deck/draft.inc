// draft.inc — the draft by MCTS, on simulated games only: no learned strength of a card or a hand.
// Rules: a credit each, 5 cards at most (--cards); both players choose at the same time, then see both
// choices, and so on. Passing is final; a player also stops when he can no longer buy or holds
// that many cards. The prices are part of the rules (--prices FILE: "id price" lines); the rest comes from games.
// Each turn is one loop on all the choices, cards and pass:
//   - whole games of mctsgemini2, by pairs (one opening, both colours), few iterations a move at first;
//   - the weaker cards go to the reserve, down to 8 finalists: one pair in five tries them again,
//     so a card that weak play misjudges can come back;
//   - twice the iterations, half the games, and again; a round's games weigh four times less in the next.
//   The last round plays the promising cards more.
// After the choice under test, the rest of the draft follows a tree on quick playouts.
namespace drafting {
struct Rules {
    int credit = 30, max_cards = 5, price[NB_CARDS] = {};
    std::vector<int> cards;                               // allowed in this game, the same for both players
};

struct State {
    Hand hand[2] = {0, 0}; int left[2]; bool over[2] = {false, false};
    explicit State(const Rules& r) { left[0] = left[1] = r.credit; }
    void options(const Rules& r, int s, std::vector<int>& o) const {   // 0: pass
        o.clear();
        if (!over[s]) for (int c : r.cards) if (r.price[c] <= left[s] && !(hand[s] & hbit(c))) o.push_back(c);
        o.push_back(0);
    }
    void choose(const Rules& r, int s, int c) {
        if (over[s]) return;
        if (c) hand[s] |= hbit(c), left[s] -= r.price[c];
        over[s] = !c || hpop(hand[s]) == r.max_cards || left[s] <= 0;
    }
    bool done() const { return over[0] && over[1]; }
    // 64 bits for the whole situation: tens of millions are kept, most of them for their key alone.
    uint64_t key() const {
        uint64_t k = 0;
        for (uint64_t part : {uint64_t(over[0] + 2 * over[1]), uint64_t(hand[0]), uint64_t(hand[0] >> 64), uint64_t(hand[1]), uint64_t(hand[1] >> 64)}) {
            k = (k ^ part) * 0x9E3779B97F4A7C15ull; k ^= k >> 32; k *= 0xD6E8FEB86659FD93ull; k ^= k >> 29;
        }
        return k;
    }
};

struct Choices {                                          // the choices of one player in one situation
    // The columns of a table, a line per card: line i is card[i], games[i], points[i]...
    // Small types: the tree has a table per situation, up to 115 lines each. The points of the tree are
    // halves, exact in a float.
    std::vector<uint8_t> card; std::vector<int> games; std::vector<float> points;   // of this round
    std::vector<double> old_games, old_points;            // what is kept of the rounds before
    std::vector<char> set_aside;                          // 1: in the reserve
    int total = 0;
    void set(const std::vector<int>& c, bool rounds) {    // rounds: the loop's table; the tree has no use for the last three columns
        card.assign(c.begin(), c.end()); total = 0;
        games.assign(card.size(), 0); points.assign(card.size(), 0);
        if (rounds) old_games.assign(card.size(), 0), old_points.assign(card.size(), 0), set_aside.assign(card.size(), 0);
    }
    void add(int i, double r, int k = 1) { games[i] += k; total += k; points[i] += float(r * k); }   // k games, r: their mean score

    int ucb(double c, std::mt19937_64& rng) const {
        const size_t m = card.size(), from = rng() % m;   // among cards never tried, any of them first
        int best = 0; double top = -1; const double l = std::log(total + 1.0);
        for (size_t k = 0; k < m; k++) {
            const size_t i = (from + k) % m;
            if (!games[i]) return int(i);
            const double v = double(points[i]) / games[i] + c * std::sqrt(l / games[i]);
            if (v > top) top = v, best = int(i);
        }
        return best;
    }
    // Drawn in proportion to the games among the cards with at least half of the largest number: the opponent
    // cannot foresee the choice, and a card tried only to explore is never taken.
    int draw(std::mt19937_64& rng) const {
        const int most = *std::max_element(games.begin(), games.end()); std::vector<double> p;
        for (int x : games) p.push_back(2 * x >= most ? x : 0);
        return most ? card[std::discrete_distribution<int>(p.begin(), p.end())(rng)] : card[rng() % card.size()];
    }

    // In the loop, on whole games. A win and a loss are added to every score: one lucky game is not 100 %.
    double evidence(int i) const { return old_games[i] + games[i] + 2; }
    double score(int i) const { return (old_points[i] + points[i] + 1) / evidence(i); }
    // The card of the next game, from the reserve or not: the least played, or in the last round
    // the most promising (UCB).
    int next(bool from_reserve, bool last, double c, std::mt19937_64& rng) const {
        const size_t m = card.size(), from = rng() % m;   // equal values: any of them
        int best = -1; double top = 0;
        for (size_t k = 0; k < m; k++) {
            const int i = int((from + k) % m);
            if (bool(set_aside[i]) != from_reserve) continue;
            const double v = last && !from_reserve ? score(i) + c * std::sqrt(std::log(total + 2.0) / evidence(i)) : -games[i];
            if (best < 0 || v > top) top = v, best = i;
        }
        return best;
    }
    bool has_reserve() const { return std::count(set_aside.begin(), set_aside.end(), 1) > 0; }
    void end_round(size_t keep) {                         // the best `keep` cards stay, the others go to the reserve
        const std::vector<int> o = best_first();
        for (size_t k = 0; k < o.size(); k++) set_aside[o[k]] = k >= keep;
        for (size_t i = 0; i < card.size(); i++) old_games[i] = (old_games[i] + games[i]) / 4, old_points[i] = (old_points[i] + points[i]) / 4, games[i] = 0, points[i] = 0;
        total = 0;
    }
    std::vector<int> best_first() const {
        std::vector<int> o(card.size()); std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score(a) > score(b); });
        return o;
    }
};

struct Search {
    const Rules& rules; int opening; double c; std::mt19937_64 rng; mcts_gem::WorkBuf wb;
    using Pair = std::array<Choices, 2>;
    std::unordered_map<uint64_t, std::unique_ptr<Pair>> tree;
    Search(const Rules& r, int opening_, double c_, uint64_t seed)
        : rules(r), opening(opening_), c(c_), rng(seed) {}

    // The first visit only records the situation (most are never seen again: memory) and gives nullptr,
    // the second lists its cards.
    Pair* node(const State& e) {
        auto [it, inserted] = tree.try_emplace(e.key());
        if (inserted) return nullptr;
        if (!it->second) { it->second = std::make_unique<Pair>(); std::vector<int> o; for (int s = 0; s < 2; s++) { e.options(rules, s, o); (*it->second)[s].set(o, false); } }
        return it->second.get();
    }
    double quick(const State& e) {                        // a playout from a random opening: the score of A
        const bool black = rng() & 1; St s; Yolah::MoveList ml; g_eval = 2;
        for (int k = 0; k < opening; k++) { s.p.moves(ml); s.p.play(ml[rng() % ml.size()]); }
        deal(s, e.hand[black ? 0 : 1], e.hand[black ? 1 : 0]);
        wb.h.clear();
        const double r = mcts_gem::playout_gem(s, wb, true, 1.0f, rng, true);
        return black ? r : 1 - r;
    }
    double pair(const State& e, const Player& player) {   // two whole games of this player against himself, colours swapped
        const uint64_t seed = rng(); double r = 0;
        for (int black : {0, 1}) {                        // the side that has the black pieces
            const int d = play_game(e.hand[black], e.hand[1 - black], seed, 1, opening, false, 1, 1, black, &player, &player).diff * (black ? -1 : 1);
            r += d > 0 ? 0.5 : d == 0 ? 0.25 : 0;
        }
        return r;
    }
    void iterate(State e) {
        struct Step { Pair* a; int i[2]; }; std::vector<Step> path;
        while (!e.done()) {
            Pair* q = node(e);
            if (!q) break;
            auto& a = *q; Step& p = path.emplace_back(); p.a = q;
            for (int s = 0; s < 2; s++) p.i[s] = a[s].ucb(c, rng);
            for (int s = 0; s < 2; s++) e.choose(rules, s, a[s].card[p.i[s]]);
        }
        std::vector<int> o;
        while (!e.done()) {
            int k[2];
            for (int s = 0; s < 2; s++) { e.options(rules, s, o); k[s] = o[rng() % o.size()]; }
            for (int s = 0; s < 2; s++) e.choose(rules, s, k[s]);
        }
        const double r = quick(e);
        for (const Step& p : path) for (int s = 0; s < 2; s++) (*p.a)[s].add(p.i[s], s ? 1 - r : r);
    }
    void grow(const State& e, int its) { for (Pair* q = node(e); !q || (*q)[0].total < its; q = node(e)) iterate(e); }

    // The rest of the draft by the tree (need playouts a turn), then two games: the score of A.
    double finish(State x, const Player& player, int need) {
        while (!x.done()) {
            grow(x, need); const auto& b = *node(x); const int k[2] = {b[0].draw(rng), b[1].draw(rng)};
            for (int s = 0; s < 2; s++) x.choose(rules, s, k[s]);
        }
        return pair(x, player);
    }
    // The cards of a turn. log: for each round, the iterations and the number of cards out of the reserve for A and B.
    std::array<Choices, 2> turn(const State& e, int games, int its, int rounds, std::string& log) {
        tree.clear();
        std::array<Choices, 2> choices; std::vector<int> o;
        for (int s = 0; s < 2; s++) { e.options(rules, s, o); choices[s].set(o, true); }
        for (int k = 0; k < rounds; k++, its *= 2, games = std::max(1, games / 2)) {
            const bool last = k == rounds - 1; const Player player = parse_player("mctsgemini2,it=" + std::to_string(its));
            if (k) for (int s = 0; s < 2; s++) {              // in even steps from all the cards to 8
                const double m = double(choices[s].card.size());
                choices[s].end_round(size_t(std::ceil(m * std::pow(std::min(1.0, 8 / m), double(k) / (rounds - 1)))));
            }
            log += (k ? " " : "") + std::to_string(its);
            for (int s = 0; s < 2; s++) log += (s ? "/" : ":") + std::to_string(std::count(choices[s].set_aside.begin(), choices[s].set_aside.end(), 0));
            for (int g = 0; g < std::max(1, games / 2); g++) {
                int i[2]; State x = e;
                for (int s = 0; s < 2; s++) {             // not both from the reserve in the same game
                    i[s] = choices[s].next(g % 5 == (s ? 2 : 4) && choices[s].has_reserve(), last, c, rng);
                    x.choose(rules, s, choices[s].card[i[s]]);
                }
                const double v = finish(x, player, 2 * its);   // the rest of the draft is refined with the games
                for (int s = 0; s < 2; s++) choices[s].add(i[s], s ? 1 - v : v, 2);
            }
        }
        return choices;
    }
};

std::map<int, int> read_prices(const std::string& file) {
    std::map<int, int> p; FILE* f = fopen(file.c_str(), "r"); int id, price;
    while (f && fscanf(f, "%d %d", &id, &price) == 2) p[id] = price;
    if (f) fclose(f);
    if (p.empty()) { fprintf(stderr, "draft: no price in %s (--prices FILE)\n", file.c_str()); exit(1); }
    return p;
}
}  // namespace drafting
