cmake_minimum_required(VERSION 3.20.0)

# Enable CUDA support (optional - only if CUDA is available)
option(ENABLE_CUDA "Enable CUDA support for AlphaZero" OFF)
# libtorch backend for the AlphaZero MCTS player's ResNet (GPU inference).
# Point CMAKE_PREFIX_PATH at a libtorch install, e.g. the one inside a pip
# torch package:  -DENABLE_TORCH=ON -DCMAKE_PREFIX_PATH=<site-packages>/torch
option(ENABLE_TORCH "Enable the libtorch (GPU) network backend" OFF)

if(ENABLE_CUDA)
    project(Yolah CXX CUDA)
    enable_language(CUDA)
else()
    project(Yolah CXX)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable Link-Time Optimization (LTO/IPO)
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_output)

if(ipo_supported)
    message(STATUS "LTO/IPO is supported and enabled")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE)
else()
    message(WARNING "LTO/IPO is not supported: ${ipo_output}")
endif()

find_package(OpenMP)
find_package(Boost 1.71 COMPONENTS program_options REQUIRED)
find_package(TBB REQUIRED)
find_package(Threads REQUIRED)
find_package(benchmark REQUIRED)
if(ENABLE_TORCH)
    # TorchConfig.cmake of a CUDA-enabled libtorch probes the installed GPUs by
    # compiling a CUDA test project, which needs a matching CUDA toolkit and
    # trips over our C++23 dialect. Giving it the architecture list skips the
    # probe (8.6 = RTX 30xx; 7.5 = Turing; 8.9 = RTX 40xx; 9.0 = H100).
    if(NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT TORCH_CUDA_ARCH_LIST)
        set(TORCH_CUDA_ARCH_LIST "8.6" CACHE STRING "CUDA architectures for the libtorch probe")
    endif()
    set(CMAKE_CUDA_STANDARD 17)
    find_package(Torch REQUIRED)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
    message(STATUS "libtorch backend enabled: ${TORCH_LIBRARIES}")
endif()

add_executable(Yolah main.cpp)
target_compile_options(Yolah PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp -flto=auto)
target_link_options(Yolah PRIVATE -flto=auto)

if(OpenMP_CXX_FOUND)
    target_link_libraries(Yolah PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(Yolah PRIVATE ${Boost_INCLUDE_DIR})
target_link_libraries(Yolah PRIVATE ${Boost_LIBRARIES})
target_link_libraries(Yolah PRIVATE TBB::tbb)
target_link_libraries(Yolah PRIVATE Threads::Threads)
add_subdirectory(game)
target_link_libraries(Yolah PRIVATE game)
add_subdirectory(misc)
target_link_libraries(Yolah PRIVATE misc)
add_subdirectory(test)
target_link_libraries(Yolah PRIVATE test)
add_subdirectory(player)
target_link_libraries(Yolah PRIVATE player)
add_subdirectory(ui)
target_link_libraries(Yolah PRIVATE ui)
add_subdirectory(optimization)
target_link_libraries(Yolah PRIVATE optimization)
add_subdirectory(data)
target_link_libraries(Yolah PRIVATE data)
add_subdirectory(nnue)
target_link_libraries(Yolah PRIVATE nnue)

# Self-check / benchmark of the AlphaZero MCTS player and its network backends:
#   ./alphazero_check [--weights f.bin] [--test-vectors f.test.bin] [--backend cpu|torch] ...
add_executable(alphazero_check test/alphazero_check_main.cpp)
target_compile_options(alphazero_check PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
# With LTO the code is generated at link time: repeat the target flags there.
target_link_options(alphazero_check PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(alphazero_check PRIVATE ${Boost_INCLUDE_DIR})
target_link_libraries(alphazero_check PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(alphazero_check PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(alphazero_check PRIVATE ${TORCH_LIBRARIES})
endif()

# The C++ half of the AlphaZero learning loop (self-play games, evaluation
# matches); driven by nnue/alphazero_learn.py:
#   ./alphazero_learn selfplay --config ../config/alphazero_mcts_selfplay_player.cfg --work <dir>
#   ./alphazero_learn match --config ../config/alphazero_mcts_eval_player.cfg --a new.ts --b old.ts
add_executable(alphazero_learn test/alphazero_learn_main.cpp)
target_compile_options(alphazero_learn PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(alphazero_learn PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(alphazero_learn PRIVATE ${Boost_INCLUDE_DIR})
target_link_libraries(alphazero_learn PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(alphazero_learn PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(alphazero_learn PRIVATE ${TORCH_LIBRARIES})
endif()

# Checks the C++ minimax networks (NNUE and features, float and quantized)
# against PyTorch: ./nets_check dump / check (see test/nets_check_main.cpp).
add_executable(nets_check test/nets_check_main.cpp)
target_compile_options(nets_check PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(nets_check PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(nets_check PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(nets_check PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(nets_check PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(nets_check PRIVATE ${TORCH_LIBRARIES})
endif()

# Data of the fast evaluation per phase study (nnue/phase_fit.py):
# ./phase_fit_dump CACHE_DIR nnue.quantized.txt OUT_DIR [--stride S]
add_executable(phase_fit_dump test/phase_fit_dump_main.cpp player/heuristic_features.cpp)
target_compile_options(phase_fit_dump PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(phase_fit_dump PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(phase_fit_dump PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(phase_fit_dump PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(phase_fit_dump PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(phase_fit_dump PRIVATE ${TORCH_LIBRARIES})
endif()

# Teacher and NNUE against the exact endgame solver (nnue/endgame_truth.py):
# ./endgame_truth CACHE_DIR nnue.quantized.txt OUT.bin [--free 14,16,...] [--per N]
add_executable(endgame_truth test/endgame_truth_main.cpp)
target_compile_options(endgame_truth PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(endgame_truth PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(endgame_truth PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(endgame_truth PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(endgame_truth PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(endgame_truth PRIVATE ${TORCH_LIBRARIES})
endif()

# Solving Baby Yolah, the 6×6 board (a ring of holes, the start reproduced inside; test/sixsix_solve_main.cpp):
#   ./sixsix_solve --list | --task I [--tt BITS] [--out FILE] [--strategy FILE] [--stop N] | --combine FILE... (nnue/sixsix_solve.sh)
add_executable(sixsix_solve test/sixsix_solve_main.cpp)
target_compile_options(sixsix_solve PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(sixsix_solve PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(sixsix_solve PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(sixsix_solve PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(sixsix_solve PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(sixsix_solve PRIVATE ${TORCH_LIBRARIES})
endif()

# Candidate puzzles from real games for the app's editor (test/puzzle_gen_main.cpp):
#   ./puzzle_gen ../data/games --out ../app/assets/puzzles [--goals points,collect,first] [--free 10-20]
add_executable(puzzle_gen test/puzzle_gen_main.cpp)
target_compile_options(puzzle_gen PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(puzzle_gen PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(puzzle_gen PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(puzzle_gen PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(puzzle_gen PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(puzzle_gen PRIVATE ${TORCH_LIBRARIES})
endif()

# Moves of the pieces enclosed in private regions (pruning study):
# ./private_moves CACHE_DIR [--stride S]
add_executable(private_moves test/private_moves_main.cpp)
target_compile_options(private_moves PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(private_moves PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(private_moves PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(private_moves PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(private_moves PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(private_moves PRIVATE ${TORCH_LIBRARIES})
endif()

add_executable(played_moves test/played_moves_main.cpp)
target_compile_options(played_moves PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(played_moves PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(played_moves PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(played_moves PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(played_moves PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(played_moves PRIVATE ${TORCH_LIBRARIES})
endif()

add_executable(pattern_stats test/pattern_stats_main.cpp)
target_compile_options(pattern_stats PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(pattern_stats PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(pattern_stats PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(pattern_stats PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pattern_stats PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(pattern_stats PRIVATE ${TORCH_LIBRARIES})
endif()

add_executable(territory_study test/territory_study_main.cpp)
target_compile_options(territory_study PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(territory_study PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(territory_study PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(territory_study PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(territory_study PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(territory_study PRIVATE ${TORCH_LIBRARIES})
endif()

add_executable(space_features test/space_features_main.cpp)
target_compile_options(space_features PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(space_features PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(space_features PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen ${CMAKE_SOURCE_DIR}/nnue)
target_link_libraries(space_features PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(space_features PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(space_features PRIVATE ${TORCH_LIBRARIES})
endif()

add_executable(pattern5 test/pattern5_main.cpp)
target_compile_options(pattern5 PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(pattern5 PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(pattern5 PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen)
target_link_libraries(pattern5 PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pattern5 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(pattern5 PRIVATE ${TORCH_LIBRARIES})
endif()

# The grading tournament on its own (no boost::program_options, see
# test/tournament_main.cpp): ./yolah_tournament --players ../config/tournament_players.txt
add_executable(yolah_tournament test/tournament_main.cpp)
target_compile_options(yolah_tournament PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(yolah_tournament PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(yolah_tournament PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(yolah_tournament PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(yolah_tournament PRIVATE ${TORCH_LIBRARIES})
endif()

# Balanced openings for the matches between networks (test/opening_book_main.cpp):
#   ./opening_book build --out ../config/openings/balanced.txt ; ./opening_book check
add_executable(opening_book test/opening_book_main.cpp)
target_compile_options(opening_book PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(opening_book PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(opening_book PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(opening_book PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(opening_book PRIVATE ${TORCH_LIBRARIES})
endif()

# Can Black force the board to split early? (test/split_study_main.cpp, doc/solving.html):
#   ./split_study ../config/search_study/dev_u29.cfg --games 200 --ms 100 --margin 0.15
add_executable(split_study test/split_study_main.cpp)
target_compile_options(split_study PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(split_study PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(split_study PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(split_study PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(split_study PRIVATE ${TORCH_LIBRARIES})
endif()

# Opening move filters for the weak solution (test/opening_filter_main.cpp, doc/solving.html):
#   ./opening_filter ../config/search_study/dev_u29.cfg --filter AB --k 6 --games 500 --ms 50
add_executable(opening_filter test/opening_filter_main.cpp)
target_compile_options(opening_filter PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(opening_filter PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(opening_filter PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(opening_filter PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(opening_filter PRIVATE ${TORCH_LIBRARIES})
endif()

# Search benchmarks on fixed positions (test/search_bench_main.cpp):
#   ./search_bench run --player ../config/mm_nnue_dev_player.cfg --depth 7 --positions ...
add_executable(search_bench test/search_bench_main.cpp)
target_compile_options(search_bench PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(search_bench PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(search_bench PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(search_bench PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(search_bench PRIVATE ${TORCH_LIBRARIES})
endif()

# Training data from games of the dev player, for the distillation loop
# (test/selfplay_label_main.cpp, nnue/distill_loop.sh):
#   ./selfplay_label --player ../config/search_study/dev_final.cfg --out games.bin --first-game 0 --games 1000
add_executable(selfplay_label test/selfplay_label_main.cpp)
target_compile_options(selfplay_label PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(selfplay_label PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(selfplay_label PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(selfplay_label PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(selfplay_label PRIVATE ${TORCH_LIBRARIES})
endif()

# The search debugger (test/search_trace_main.cpp): records every step of the
# dev player's search for ui/search_debugger.html. `make search_trace`.
#   ./search_trace --positions ../test/bench_positions.txt --index 40 --depth 7 --out trace.ytrace
# The dev player's source is embedded (the page shows it, line by line).
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/search_trace_source.cpp
    COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_SOURCE_DIR}/player/minmax_nnue_dev_player.cpp
            -DOUT=${CMAKE_BINARY_DIR}/search_trace_source.cpp -DNAME=search_trace_source
            -P ${CMAKE_SOURCE_DIR}/misc/embed_source.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/player/minmax_nnue_dev_player.cpp ${CMAKE_SOURCE_DIR}/misc/embed_source.cmake)
add_executable(search_trace EXCLUDE_FROM_ALL test/search_trace_main.cpp ${CMAKE_BINARY_DIR}/search_trace_source.cpp)
target_compile_options(search_trace PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(search_trace PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_compile_definitions(search_trace PRIVATE YOLAH_SEARCH_TRACE)
target_link_libraries(search_trace PRIVATE game misc test player_trace ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(search_trace PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(search_trace PRIVATE ${TORCH_LIBRARIES})
endif()

# AlphaZero (only if CUDA is enabled)
if(ENABLE_CUDA)
    add_subdirectory(alphazero)
    target_link_libraries(Yolah PRIVATE alphazero)
endif()

add_executable(program_search_dump test/program_search_dump_main.cpp)
target_compile_options(program_search_dump PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(program_search_dump PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_include_directories(program_search_dump PRIVATE ${Boost_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/eigen ${CMAKE_SOURCE_DIR}/nnue)
target_link_libraries(program_search_dump PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(program_search_dump PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(program_search_dump PRIVATE ${TORCH_LIBRARIES})
endif()

# One game of a player against itself, to run under a profiler
# (test/profile_game_main.cpp):
#   perf record -g ./profile_game --player ../config/search_study/dev_final.cfg
add_executable(profile_game test/profile_game_main.cpp)
target_compile_options(profile_game PRIVATE -Wall -march=native -mavx2 -ffast-math -funroll-loops -fopenmp)
target_link_options(profile_game PRIVATE -march=native -mavx2 -ffast-math -fopenmp)
target_link_libraries(profile_game PRIVATE game misc test player ui optimization data nnue
    ${Boost_LIBRARIES} TBB::tbb Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(profile_game PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ENABLE_TORCH)
    target_link_libraries(profile_game PRIVATE ${TORCH_LIBRARIES})
endif()
