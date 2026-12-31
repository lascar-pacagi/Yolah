// final_deck_mcts_check — doc/final_deck_mcts.{h,cpp} and doc/final_deck_cards.cpp are the
// same player as tmp/deck/deck.cpp's "mctsgemini2" (the AI of phase decks2).
//
// The prototype is compiled in this program (its main renamed). On games between random
// hands, compares:
//   • children: every action of the side to move, in the same order, every field;
//   • the playable cards (legal_card_keys), and the actions of each card, lazy or not;
//   • choose: the action, the state after it, and the next random number, at few and at many
//     iterations a move;
//   • whole games.
// Built by test/final_deck_mcts_check.sh. With the argument "exemple", shows instead the
// search of doc/final_deck_mcts.h's example.
#define main deck_main
#include "../tmp/deck/deck.cpp"
#undef main
#include "final_deck_mcts.h"

namespace fd = final_deck;

static bool same(const St& a, const fd::St& b) {
    const Raw x(a.p), y(b.p);
    bool ok = x.hole == y.hole && x.ply == y.ply && a.frozen == b.frozen && a.passes == b.passes
           && a.shield_vs == b.shield_vs && a.shield == b.shield && a.forced_vs == b.forced_vs && a.forced_sq == b.forced_sq
           && a.swap_vs == b.swap_vs && a.swap_owner == b.swap_owner && a.last_actor == b.last_actor && a.hunt_won == b.hunt_won;
    for (int t = 0; t < 2; t++)
        ok = ok && x.pc[t] == y.pc[t] && x.sc[t] == y.sc[t] && a.hand[t] == b.hand[t] && a.played[t] == b.played[t]
          && a.rest[t] == b.rest[t] && a.lastcard[t] == b.lastcard[t] && a.lastid[t] == b.lastid[t]
          && a.emb_turns[t] == b.emb_turns[t] && a.emb_kind[t] == b.emb_kind[t] && a.dirs[t] == b.dirs[t]
          && a.maxlen[t] == b.maxlen[t] && a.restr_turns[t] == b.restr_turns[t] && a.zone[t] == b.zone[t]
          && a.zone_turns[t] == b.zone_turns[t] && a.off[t] == b.off[t] && a.off_turns[t] == b.off_turns[t]
          && a.obj[t] == b.obj[t] && a.obj_done[t] == b.obj_done[t] && a.targets[t] == b.targets[t] && a.reached[t] == b.reached[t]
          && a.group[t] == b.group[t] && a.king[t] == b.king[t] && a.king_turns[t] == b.king_turns[t];
    return ok;
}
static bool same(const Child& a, const fd::Child& b) {
    return a.card == b.card && a.a == b.a && a.b == b.b && a.x == b.x && a.y == b.y && a.copy == b.copy
        && a.failed == b.failed && a.lazy == b.lazy && same(a.s, b.s);
}
static bool same(const std::vector<Child>& a, const std::vector<fd::Child>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) if (!same(a[i], b[i])) return false;
    return true;
}

struct Count { const char* what; long ok = 0, all = 0; void add(bool b) { all++; ok += b; } };
static Count ACT{"actions of a position"}, KEYS{"playable cards"}, CARD{"actions of a card"}, SQUARES{"squares chosen one by one"}, FEW{"move chosen, 200 iterations"},
             MANY{"move chosen, 20000 iterations"}, GAME{"whole games, 100 iterations a move"};
static std::map<int, long> SEEN;       // the actions compared, per card; key −1: counters stopped by a Blindage
static std::map<int, long> EMPTY;      // the cards said playable that had no action

static void hand_of(std::mt19937_64& rng, int k, Hand& h) {
    h = 0;
    while (hpop(h) < k) h |= hbit(int(1 + rng() % (NB_CARDS - 1)));
}
static void opening(std::mt19937_64& rng, St& s, fd::St& t, int plies) {
    Yolah::MoveList ml;
    for (int i = 0; i < plies; i++) { s.p.moves(ml); const Move m = ml[rng() % ml.size()]; s.p.play(m); t.p.play(m); }
}

// Positions along games where both sides play any action, cards included, at random.
static void random_positions(uint64_t seed) {
    std::mt19937_64 rng(seed);
    St s; fd::St t;
    Hist h; fd::Hist g;
    Hand a, b;
    hand_of(rng, 14, a); hand_of(rng, 14, b);
    opening(rng, s, t, 2);
    deal(s, a, b); fd::deal(t, a, b);
    std::vector<Child> ca, sa, wa; std::vector<fd::Child> cb, sb;
    std::vector<int> ka, kb;
    for (int n = 0; n < 200 && !terminal(s); n++) {
        children(s, h, true, ca); fd::children(t, g, true, cb);
        ACT.add(same(ca, cb));
        if (!same(ca, cb)) return;
        mcts_gem::legal_card_keys(s, h, ka, wa); fd::legal_card_keys(t, g, kb);
        for (const auto& c : cb) SEEN[c.failed ? -1 : c.card]++;
        KEYS.add(ka == kb);
        for (int k : kb) if (k) {      // the lazy effects, then the slides of one of them
            sa.clear(); G_LAZY = true; { Gen x(s, h, sa); x.card(uint8_t(k / 256)); } G_LAZY = false;
            fd::card_children(t, g, k / 256, true, sb);
            bool ok = same(sa, sb);
            if (sb.empty()) EMPTY[k / 256]++;   // said playable, and no action: the search must bear it
            // (a Joker can mix copies with and without lazy effects; the search takes one copy at a time)
            if (const size_t i = sb.empty() ? 0 : rng() % sb.size(); ok && !sb.empty() && sb[i].lazy) {
                const Child lz = sa[i]; const fd::Child ly = sb[i];
                sa.clear(); { Gen x(s, h, sa); G_FX = lz.x; G_FY = lz.y; x.card(lz.card); G_FX = G_FY = -99; }
                std::erase_if(sa, [&](const Child& c) { return c.copy != lz.copy || c.x != lz.x || c.y != lz.y; });
                fd::effect_children(t, g, ly, sb);
                ok = same(sa, sb);
            }
            CARD.add(ok);
            const int id = k & 255 ? k & 255 : k / 256;
            if (by_squares(id)) {      // a random walk in the choices of the squares, then the slides
                Picks p; fd::Picks q;
                std::vector<int> ta, tb;
                std::vector<Child> none;
                bool eq = true;
                for (;;) {
                    Gen(s, h, none).options(id, p, ta); fd::next_squares(t, id, q, tb);
                    eq = eq && ta == tb;
                    if (!eq || ta.empty()) break;
                    const int v = ta[rng() % ta.size()];
                    p.add(v); q.add(v);
                }
                if (eq) {
                    sa.clear(); { Gen x(s, h, sa); x.only_copy = k & 255; x.picks = &p; x.card(uint8_t(k / 256)); }
                    fd::card_children(t, g, k / 256, false, sb, k & 255, &q);
                    const int side = s.p.current_player();
                    if (!is_abnegation(id)) { for (auto& c : sa) set_squares(c.s, side, id, p); for (auto& c : sb) fd::set_squares(c.s, side, id, q); }
                    eq = !sa.empty() && same(sa, sb);
                }
                SQUARES.add(eq);
            }
        }
        // a card when there is one, half of the time, each card as likely
        size_t i = rng() % ca.size();
        if (kb.size() > 1 && rng() % 2) {
            const int c = kb[1 + rng() % (kb.size() - 1)] / 256;
            std::vector<size_t> of;
            for (size_t j = 0; j < ca.size(); j++) if (ca[j].card == c) of.push_back(j);
            i = of[rng() % of.size()];
        }
        if (!ca[i].failed) { h.push_back(s); g.push_back(t); }
        s = ca[i].s; t = cb[i].s;
    }
}

// The move of both players at positions of games; the prototype's move is played.
static void moves(uint64_t seed, int iterations, int every, Count& count) {
    Player p = parse_player("mctsgemini2,it=" + std::to_string(iterations));
    ME = &p;
    std::mt19937_64 rng(seed), ra(seed + 1), rb(seed + 1);
    St s; fd::St t;
    Hist h; fd::Hist g;
    Hand a, b;
    hand_of(rng, 2 + int(rng() % 5), a); hand_of(rng, 2 + int(rng() % 5), b);
    opening(rng, s, t, 2);
    deal(s, a, b); fd::deal(t, a, b);
    AI ai;
    for (int n = 0; n < 200 && !terminal(s); n++) {
        if (n % every == int(seed % uint64_t(every))) {
            const Child x = ai.choose(s, h, ra);
            const fd::Child y = fd::choose(t, g, rb, iterations);
            const bool ok = same(x, y) && ra() == rb();
            count.add(ok);
            if (!ok) return;
            if (!x.failed) { h.push_back(s); g.push_back(t); }
            s = x.s; t = y.s;
        } else {                       // a guided random move, the same for both
            std::vector<Child> ca; std::vector<fd::Child> cb;
            children(s, h, false, ca); fd::children(t, g, false, cb);
            const size_t i = rng() % ca.size();
            h.push_back(s); g.push_back(t);
            s = ca[i].s; t = cb[i].s;
        }
    }
    if (every == 1) GAME.add(same(s, t) && final_diff(s, 0) == fd::final_diff(t, 0));
}

static void example() {
    std::mt19937_64 rng(1);
    fd::St s;
    for (auto [a, b] : {std::pair{0, 24}, {7, 31}, {63, 59}, {56, 32}}) s.p.play(Move(Square(a), Square(b)));
    fd::Hist h;
    fd::deal(s, fd::hbit(fd::CAGE) | fd::hbit(fd::METEORES) | fd::hbit(fd::ZUGZWANG1), fd::hbit(fd::MACON) | fd::hbit(fd::TEMPO));
    const Raw r(s.p);
    for (int y = 7; y >= 0; y--) {
        printf("%d ", y + 1);
        for (int x = 0; x < 8; x++) { const uint64_t b = fd::bit(y * 8 + x); printf(" %c", r.pc[0] & b ? 'N' : r.pc[1] & b ? 'B' : r.hole & b ? '#' : '.'); }
        printf("\n");
    }
    printf("   a b c d e f g h\n");
    std::vector<fd::Child> all;
    fd::children(s, h, true, all);
    std::map<int, int> per;
    for (const auto& c : all) per[c.card]++;
    for (auto [c, n] : per) printf("%-14s %6d actions\n", c ? fd::CARD_NAME[c] : "aucune carte", n);
    for (int it : {1, 100, 300, 1000, 2000, 3000, 5000, 5500, 6000, 7000, 8000, 10000, 15000, 20000}) {   // the same seed: each search is the start of the next
        std::mt19937_64 g(7);
        std::vector<fd::RootStat> st;
        auto t0 = std::chrono::steady_clock::now();
        const fd::Child c = fd::choose(s, h, g, it, &st);
        printf("%d itérations, %.2f s : %s\n", it, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), fd::describe(c).c_str());
        for (const auto& x : st) printf("   %-14s %6d visites   %.1f %%\n", x.key ? fd::CARD_NAME[x.key / 256] : "aucune carte", x.visits, 100 * x.value);
    }
    // the whole game
    std::mt19937_64 g(7);
    for (int n = 0; !fd::terminal(s); n++) {
        const fd::Child c = fd::choose(s, h, g, 5000);
        printf("%2d %s %s\n", n, s.p.current_player() ? "B" : "N", fd::describe(c).c_str());
        if (!c.failed) h.push_back(s);
        s = c.s;
    }
    printf("Noir - Blanc : %d\n", fd::final_diff(s, 0));
}

int main(int argc, char** argv) {
    magic::init(); zobrist::init(); init_tables(); fd::init();
    if (argc > 1 && std::string(argv[1]) == "exemple") { example(); return 0; }
    const int n = argc > 1 ? std::atoi(argv[1]) : 60;
    const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
    g_eval = 2;                        // as play_game for a MCTS without network
    RULES.mcts_mem = 128;
    Player p = parse_player("mctsgemini2");
    ME = &p;
    for (int i = 0; i < n; i++) random_positions(seed * 1000003 + uint64_t(i));
    for (int i = 0; i < n; i++) moves(seed * 2000003 + uint64_t(i), 200, 5, FEW);
    for (int i = 0; i < n / 4; i++) moves(seed * 3000017 + uint64_t(i), 100, 1, GAME);
    for (int i = 0; i < n / 12; i++) moves(seed * 4000037 + uint64_t(i), 20000, 20, MANY);
    bool ok = true;
    for (const Count* c : {&ACT, &KEYS, &CARD, &SQUARES, &FEW, &MANY, &GAME}) {
        printf("%-38s %ld/%ld\n", c->what, c->ok, c->all);
        ok = ok && c->ok == c->all && c->all > 0;
    }
    std::string missing;
    for (int c = 1; c < NB_CARDS; c++)
        if (!fd::permanent_objective(c) && !fd::is_blindage(c) && !SEEN[c]) missing += " " + std::to_string(c);
    printf("cards never playable in these games:%s\n", missing.empty() ? " none" : missing.c_str());
    std::string empty;
    for (auto [c, k] : EMPTY) empty += " " + std::to_string(c) + " (" + std::to_string(k) + ")";
    printf("cards said playable with no action:%s\n", empty.empty() ? " none" : empty.c_str());
    printf("counters stopped by a Blindage: %ld\n", SEEN[-1]);
    printf(ok ? "ok\n" : "DIFFERENT\n");
    return !ok;
}
