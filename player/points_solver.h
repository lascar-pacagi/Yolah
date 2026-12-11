#ifndef POINTS_SOLVER_H
#define POINTS_SOLVER_H
#include "game.h"
#include "solo_region.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

// The exact solver of the Points goal without the pass rule (the app's puzzles, the
// exact solver player), behind EndgameSolver (EndgameSolverOptions::reduced). It
// searches the "remaining" value (the side to move's moves from now on minus the
// opponent's) on a reduced state:
//
// - Tempo credit. A private region (one side alone can reach it, solo::split) is a
//   reserve of moves the cluster solver counts exactly; it leaves the board and its
//   size goes to `credit` = the side to move's reserves − the opponent's. Only the
//   difference matters: equal reserves cancel (each side answers a tempo with a tempo,
//   and a tempo never beats the best move in the contested part — proved by induction
//   on the free squares plus the reserves). A side with a positive credit has one more
//   move, "spend a tempo" (+1, the board unchanged). No contested square left: the leaf
//   is worth the credit.
// - Canonical key. Pieces with no free neighbour (they never move again) and free
//   squares nobody reaches leave the key; the key is the smallest over the 8 symmetries
//   of the board, and it holds no side: (pieces to move, other pieces, free, credit)
//   with the colours swapped is the same position for the remaining value. 16
//   symmetries in all. The table's move is stored in the canonical frame.
// - Table: buckets of 2 entries, the first kept for the position that cost the most
//   nodes, the second for the latest (a cheap leaf no longer evicts a costly proof).
//   The table is kept from solve to solve (the key moves after the verdict, the
//   defences after them).
// - Move order: by 2 × the opponent's replies after the move − our own moves after it
//   (a move that blocks the opponent and frees us first), then the history.
// - Guaranteed moves (guaranteed_moves): a bound tighter than "credit ± contested
//   squares" when it is close to the window.
// - Threads: the work is shared at the nodes like EndgameSolver::split (young brothers
//   wait).
//
// Measured, pascal_15 (32 free squares, 8 threads): EndgameSolver with regions 470 to
// 600 s for the verdict alone; this solver 0.9 s, and the whole check (verdict, key
// moves, difficulty line) about 3 s. Checked against EndgameSolver (exact values, random
// positions of 6 to 26 free squares, random bonuses, and positions reached by random
// play from the slow puzzles): no difference.
class PointsSolver {
public:
    PointsSolver(int tt_bits, int threads, int split_min_free);
    // The remaining value of y for its side to move, fail-soft in (alpha, beta) (a bound
    // beyond them). stop: the caller's flag; node_limit: per thread (0: none). complete
    // false: stopped, the value meaningless. best (want_move): a move of y reaching the
    // value found when it is within or above the window (the first move otherwise), proved
    // by a second search on the real children; Move::none() when y has no move, or
    // without want_move (a question whose answer is the value alone: no second search).
    int solve(const Yolah& y, int alpha, int beta, bool want_move, const std::atomic_bool* stop, uint64_t node_limit, bool& complete, Move& best, uint64_t& nodes);
    void clear();

private:
    struct State {
        uint64_t mine, theirs, free;
        int credit;   // the side to move's reserves − the opponent's
    };
    // A table entry, without a lock like EndgameSolver's: `data` packs the bounds, the move
    // (canonical frame; from == to: none) and the work (nodes) of the search that stored it,
    // with a valid bit; `check` = key XOR data. A torn entry (the halves of two writes) is
    // ignored, unless the XOR of the two data words happens to give another key probed in
    // the same bucket: the odds of a 64-bit key collision, which any hashed table accepts.
    struct Entry {
        std::atomic<uint64_t> check{0}, data{0};
    };
    static constexpr uint64_t VALID = uint64_t(1) << 63;
    struct SplitPoint {
        SplitPoint* parent = nullptr;
        State s;
        Move moves[Yolah::MAX_NB_MOVES];
        int n_board = 0;       // the board moves; the tempo, if any, after them
        int total_moves = 0;
        int next = 0;
        int alpha = 0, beta = 0, best = -127;
        Move best_move = Move::none();
        std::atomic<int> workers{0};
        std::mutex m;
        alignas(64) std::atomic<bool> cutoff{false};
        char pad[63];
        bool open() const { return !cutoff.load(std::memory_order_relaxed) && next < total_moves; }
    };
    struct alignas(64) Worker {
        uint64_t nodes = 0;
        SplitPoint* sp = nullptr;
        solo::Solver* solo = nullptr;
        uint32_t hist[64][64] = {};
    };

    bool probe(uint64_t key, int& lo, int& hi, Move& m) const;
    void store(uint64_t key, int alpha, int beta, int val, Move m, int sym, uint64_t work);
    bool stopped(Worker& w);
    static void reduce(solo::Solver& solo, State& s);
    static uint64_t make_key(const State& s, int& sym);
    void sort_moves(const State& s, Move* moves, int first, int n, const Worker& w) const;
    int eval_move(Worker& w, const State& s, int idx, int n_board, const Move* moves, int alpha, int beta);
    int search(Worker& w, State s, int alpha, int beta);
    int run(std::vector<Worker>& workers, const State& s, int alpha, int beta);
    void split(Worker& w, const State& s, const Move* moves, int n_board, int total_moves, int first, int& alpha, int beta, int& best, Move& best_move);
    void work_on(Worker& w, SplitPoint& sp);
    bool help(Worker& w, const SplitPoint* under);
    void helper_loop(Worker& w);

    int threads, split_min_free;
    std::unique_ptr<Entry[]> table;
    size_t mask = 0;   // the first entry of a bucket: key & mask
    std::vector<std::unique_ptr<solo::Solver>> solos;   // one per thread, kept from solve to solve
    const std::atomic_bool* stop = nullptr;
    uint64_t node_limit = 0;
    std::atomic<bool> aborted{false};
    uint64_t split_gen = 0;
    std::mutex sp_mutex;
    std::vector<SplitPoint*> active;
    std::condition_variable sp_cv;
    std::atomic<int> idle{0}, nb_active{0};
    std::atomic<bool> solving{false};
};

#endif
