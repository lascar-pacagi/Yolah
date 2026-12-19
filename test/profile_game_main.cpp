// profile_game — one game of a player against itself, to run under a profiler
// (perf stat, perf record, valgrind).
//
//   profile_game --player CFG [--set 'key=value' ...] [--random-plies 0] [--seed 1]
//
// Two instances of the player (one per colour, each its own table or tree, as
// in a match) play one whole game from the initial position, after
// --random-plies random plies. --set overrides any key of the config (the
// value is JSON: --set 'microseconds=1000000', --set 'max nodes=650000').
// Prints one line per move (ply, move, milliseconds) and the result.

#include "game.h"
#include "magic.h"
#include "zobrist.h"
#include "player.h"
#include "misc.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <format>
#include <sstream>

int main(int argc, char* argv[]) {
    magic::init();
    zobrist::init();
    std::string player_path;
    std::vector<std::pair<std::string, std::string>> overrides;
    size_t random_plies = 0;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); } return std::string(argv[++i]); };
        if (a == "--player") player_path = next();
        else if (a == "--random-plies") random_plies = std::stoul(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--set") {
            const std::string kv = next();
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::cerr << "--set expects key=value\n"; return 2; }
            overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else { std::cerr << "unknown option " << a << "\n"; return 2; }
    }
    if (player_path.empty()) { std::cerr << "--player CFG expected\n"; return 2; }
    json cfg = json::parse(std::ifstream(player_path));
    for (const auto& [key, value] : overrides) cfg[key] = json::parse(value);
    auto black = Player::create(cfg);
    auto white = Player::create(cfg);

    Yolah yolah;
    PRNG prng(seed);
    Yolah::MoveList moves;
    for (size_t i = 0; i < random_plies && !yolah.game_over(); i++) {
        yolah.moves(moves);
        yolah.play(moves[prng.rand<size_t>() % moves.size()]);
    }
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    while (!yolah.game_over()) {
        const auto t0 = clock::now();
        const Move m = (yolah.current_player() == Yolah::BLACK ? black : white)->play(yolah);
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        std::ostringstream move;
        move << m;
        std::cout << std::format("{:3} {} {:9.1f} ms\n", yolah.nb_plies(), move.str(), ms) << std::flush;
        yolah.play(m);
    }
    black->game_over(yolah);
    white->game_over(yolah);
    const auto [black_score, white_score] = yolah.score();
    const double total = std::chrono::duration<double>(clock::now() - start).count();
    std::cout << std::format("result {}-{}, {} plies, {:.1f} s\n", black_score, white_score, yolah.nb_plies(), total);
}
