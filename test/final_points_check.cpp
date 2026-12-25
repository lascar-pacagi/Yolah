// final_points_check — doc/final_points.cpp is the same code as player/points_solver.cpp.
//
// On random positions (1 to 4 pieces per side, half of them on a 5 × 5 part of the board,
// where private regions are common; random scores and side to move), compares:
//   • final_points::Solver and PointsSolver with ONE thread: same values, same moves, same
//     node counts, for the exact value, a win / draw / loss window and a null window, the
//     same two solvers going on from question to question (the tables are kept), a small
//     table included (its replacements then matter);
//   • final_points::Solver and a plain negamax on the real game: same exact values, and its
//     move reaches the value;
//   • final_points::verify and the plain negamax: verdict, draw or loss, key moves;
//   • the two solvers alone on bigger positions (12 to 17 free squares).
// Built by test/final_points_check.sh. Prints the counts and the mismatches.
#include "final_points.h"
#include "magic.h"
#include "points_solver.h"
#include "zobrist.h"
#include <algorithm>
#include <cstdio>
#include <random>

// The remaining value for the side to move, on the real game.
static int brute(const Yolah& y) {
    if (y.game_over()) return 0;
    Yolah::MoveList ms;
    y.moves(ms);
    int best = -1000;
    for (Move m : ms) {
        Yolah c = y;
        c.play(m);
        best = std::max(best, (m != Move::none()) - brute(c));
    }
    return best;
}

int main(int argc, char* argv[]) {
    magic::init();
    zobrist::init();
    const int count = argc > 1 ? std::atoi(argv[1]) : 1000;
    std::mt19937_64 rng(argc > 2 ? std::atoi(argv[2]) : 17);
    int bad_ref = 0, bad_brute = 0, bad_move = 0, bad_verify = 0, bad_big = 0, with_private = 0;
    auto random_position = [&](int lo, int span) {
        for (;;) {
            // the squares in a random order, those of a 5 × 5 part first one time out of two
            const bool compact = rng() % 2;
            const int f0 = int(rng() % 4), r0 = int(rng() % 4);
            std::vector<int> in, sq;
            for (int s = 0; s < 64; s++) {
                const int f = s % 8, r = s / 8;
                (compact && f >= f0 && f < f0 + 5 && r >= r0 && r < r0 + 5 ? in : sq).push_back(s);
            }
            std::shuffle(in.begin(), in.end(), rng);
            std::shuffle(sq.begin(), sq.end(), rng);
            sq.insert(sq.begin(), in.begin(), in.end());
            const int nb = 1 + int(rng() % 4), nw = 1 + int(rng() % 4), nf = lo + int(rng() % span);
            uint64_t b = 0, w = 0, f = 0;
            int i = 0;
            for (int k = 0; k < nb; k++) b |= 1ULL << sq[size_t(i++)];
            for (int k = 0; k < nw; k++) w |= 1ULL << sq[size_t(i++)];
            for (int k = 0; k < nf; k++) f |= 1ULL << sq[size_t(i++)];
            Yolah y;
            y.set_state(b, w, ~(b | w | f), uint16_t(rng() % 7), uint16_t(rng() % 7), uint16_t(rng() % 2));
            if (!y.game_over()) return y;
        }
    };
    // The same questions to the two solvers; true when every answer is the same.
    auto same = [&](PointsSolver& ref, final_points::Solver& doc, const Yolah& y, int alpha, int beta, bool want_move, final_points::Solver::Result& r) {
        bool complete;
        Move best;
        uint64_t nodes;
        const int v = ref.solve(y, alpha, beta, want_move, nullptr, 0, complete, best, nodes);
        r = doc.solve(y, alpha, beta, want_move);
        const bool ok = complete && r.complete && v == r.value && best == r.move && nodes == r.nodes;
        if (!ok) std::printf("ref/doc mismatch ]%d, %d[: value %d/%d nodes %llu/%llu\n", alpha, beta, v, r.value, (unsigned long long)nodes, (unsigned long long)r.nodes);
        return ok;
    };
    PointsSolver ref(18, 1, 12), ref_small(5, 1, 12);
    final_points::Solver doc(18), doc_small(5);
    for (int n = 0; n < count; n++) {
        const Yolah y = random_position(4, 7);
        const int truth = brute(y);
        const solo::Split sp = solo::split(y);
        with_private += !sp.priv[0].empty() || !sp.priv[1].empty();
        const bool small = n % 4 == 0;
        PointsSolver& a = small ? ref_small : ref;
        final_points::Solver& b = small ? doc_small : doc;
        const int c = int(rng() % 9) - 4;   // where the narrow windows stand
        final_points::Solver::Result r, r2;
        bool ok = same(a, b, y, -1 + c, 1 + c, true, r2);
        ok = same(a, b, y, c, c + 1, false, r2) && ok;
        ok = same(a, b, y, -127, 127, true, r) && ok;
        bad_ref += !ok;
        if (r.value != truth && bad_brute++ < 5) std::printf("brute mismatch: %d vs %d\n", r.value, truth);
        Yolah ch = y;
        ch.play(r.move);
        if ((r.move != Move::none()) - brute(ch) != truth && bad_move++ < 5) std::printf("the move does not reach the value\n");
        // verify: the player's side and the margin (0 to 3) at random
        if (n % 10 == 0) {   // (each builds its own table of 2^23 entries)
            const uint8_t human = uint8_t(rng() % 2);
            const int margin = int(rng() % 4);
            const auto lead = [&](const Yolah& p) { return (p.current_player() == human ? 1 : -1) * (p.score(p.current_player()) + brute(p)); };
            const auto v = final_points::verify(y, human, margin);
            const int l = lead(y);
            bool good = v.verdict == (l >= margin ? final_points::Verdict::Feasible : final_points::Verdict::Impossible);
            if (margin == 1 && l < 1) good = good && v.draw == (l == 0);
            if (l >= margin && y.current_player() == human) {
                Yolah::MoveList ms;
                y.moves(ms);
                std::vector<Move> keys;
                for (Move m : ms) {
                    Yolah p = y;
                    p.play(m);
                    if (lead(p) >= margin) keys.push_back(m);
                }
                good = good && v.keys_counted && v.keys == keys && v.nb_moves == int(ms.size());
            }
            if (!good && bad_verify++ < 5) std::printf("verify mismatch (margin %d): lead %d\n", margin, l);
        }
    }
    const int big = std::max(20, count / 5);
    for (int n = 0; n < big; n++) {
        const Yolah y = random_position(12, 6);
        final_points::Solver::Result r;
        bad_big += !same(ref, doc, y, -127, 127, true, r);
    }
    std::printf("%d positions (%d with private regions): ref/doc mismatches %d, brute %d, moves %d, verify %d; %d bigger positions: ref/doc %d\n",
                count, with_private, bad_ref, bad_brute, bad_move, bad_verify, big, bad_big);
    return bad_ref || bad_brute || bad_move || bad_verify || bad_big;
}
