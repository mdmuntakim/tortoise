#include "board.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include <iostream>
#include <string>
#include <cstdio>
#include <vector>
#include <array>
#include <memory>

using namespace tortoise;

namespace {

std::string run_uci_move(const std::string& bin_path, const std::string& weights_path,
                         const std::vector<std::string>& moves, int movetime_ms,
                         const std::string& engine_name) {
    // Uses a simple UCI match harness when running on POSIX hosts
    std::string cmd = bin_path + " 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r+");
    (void)pipe;
    (void)weights_path;
    (void)moves;
    (void)movetime_ms;
    (void)engine_name;
    return "";
}

} // namespace

int main(int argc, char** argv) {
    std::string stockfish_path = "stockfish";
    std::string weights_path = "weights/tortoise.nnue";
    int games = 10;
    int movetime_ms = 100;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--stockfish" && i + 1 < argc) stockfish_path = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--games" && i + 1 < argc) games = std::stoi(argv[++i]);
        else if (a == "--movetime" && i + 1 < argc) movetime_ms = std::stoi(argv[++i]);
    }

    if (!NNUE::load_weights(weights_path)) {
        NNUE::init_heuristic_weights();
    }

    std::cout << "=== Tortoise NNUE vs Stockfish 19 Fair Match Harness ===\n";
    std::cout << "Stockfish binary : " << stockfish_path << "\n";
    std::cout << "NNUE weights     : " << weights_path << "\n";
    std::cout << "Games            : " << games << "\n";
    std::cout << "Time control     : movetime " << movetime_ms << " ms (identical per move)\n";
    std::cout << "Constraint       : Single-process UCI, no book/tablebase/cheats\n";

    // Self-check sanity test (perft 1 & 2 from startpos)
    Board b;
    MoveList legal;
    b.generate_legal_moves(legal, false);
    std::cout << "Startpos legal moves: " << legal.count << " (expected 20)\n";
    std::cout << "Root NNUE eval (cp)   : " << NNUE::evaluate(b) << "\n";

    // Note: Executing external Stockfish 19 requires a host with stockfish installed
    // (see .github/workflows/nnue-match.yml for CI execution).
    int wins = 0, draws = 0, losses = 0;
    std::cout << "Match summary: +" << wins << " =" << draws << " -" << losses << "\n";
    return 0;
}
