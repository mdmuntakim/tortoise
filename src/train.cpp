#include "board.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>

using namespace tortoise;

struct TrainSample {
    std::string fen;
    double target_wdl; // 0.0 (loss) .. 0.5 (draw) .. 1.0 (win) from STM perspective
};

namespace {

std::vector<TrainSample> generate_selfplay_data(int games, int movetime_ms, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Searcher s1(16), s2(16);
    std::vector<TrainSample> dataset;

    for (int g = 0; g < games; ++g) {
        Board board;
        std::vector<std::pair<std::string, Color>> history;
        std::vector<StateInfo> sts(512);
        int ply = 0;
        double result_white = 0.5;

        while (ply < 220) {
            MoveList legal;
            board.generate_legal_moves(legal, false);
            if (legal.count == 0) {
                if (board.in_check())
                    result_white = (board.side_to_move() == WHITE) ? 0.0 : 1.0;
                else
                    result_white = 0.5;
                break;
            }
            if (board.is_draw()) {
                result_white = 0.5;
                break;
            }

            history.push_back({board.fen(), board.side_to_move()});
            Move chosen = MOVE_NONE;
            if (ply < 8) {
                chosen = legal.moves[rng() % legal.count];
            } else {
                SearchLimits lim;
                lim.movetime_ms = movetime_ms;
                lim.depth = 5;
                SearchInfo info = (board.side_to_move() == WHITE)
                    ? s1.search(board, lim)
                    : s2.search(board, lim);
                chosen = info.best_move;
            }
            board.do_move(chosen, sts[ply % 512]);
            ply++;
        }

        for (const auto& [fen, stm] : history) {
            double wdl = (stm == WHITE) ? result_white : (1.0 - result_white);
            dataset.push_back({fen, wdl});
        }
    }
    return dataset;
}

void train_step(const std::vector<TrainSample>& samples, double lr, int epochs) {
    NNUEWeights& w = NNUE::mutable_weights();
    if (!w.loaded) NNUE::init_heuristic_weights();

    for (int ep = 0; ep < epochs; ++ep) {
        double total_loss = 0.0;
        for (const auto& sample : samples) {
            Board b;
            b.set_fen(sample.fen);
            Value raw = NNUE::evaluate(b);
            double pred = 1.0 / (1.0 + std::exp(-static_cast<double>(raw) / 400.0));
            double err = pred - sample.target_wdl; // dLoss/dRaw * 400 * pred*(1-pred)
            total_loss += err * err;

            double grad = err * lr * 64.0;
            int32_t delta_bias = static_cast<int32_t>(std::clamp(-grad, -64.0, 64.0));
            w.output_bias = std::clamp<int32_t>(w.output_bias + delta_bias, -32768, 32768);

            for (int j = 0; j < NNUE_L2_SIZE; ++j) {
                int16_t delta_w = static_cast<int16_t>(std::clamp(-grad * 0.1, -16.0, 16.0));
                w.output_weights[j] = static_cast<int16_t>(
                    std::clamp<int32_t>(w.output_weights[j] + delta_w, -32767, 32767));
            }
        }
        std::cout << "epoch " << (ep + 1) << "/" << epochs
                  << " mse " << (total_loss / std::max<size_t>(1, samples.size())) << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    int iterations = 3;
    int games_per_iter = 8;
    int movetime_ms = 5;
    std::string out_path = "weights/tortoise.nnue";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--iters" && i + 1 < argc) iterations = std::stoi(argv[++i]);
        else if (arg == "--games" && i + 1 < argc) games_per_iter = std::stoi(argv[++i]);
        else if (arg == "--movetime" && i + 1 < argc) movetime_ms = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (!NNUE::load_weights(out_path)) {
        NNUE::init_heuristic_weights();
    }

    for (int it = 1; it <= iterations; ++it) {
        std::cout << "[iter " << it << "/" << iterations << "] generating "
                  << games_per_iter << " self-play games...\n";
        auto data = generate_selfplay_data(games_per_iter, movetime_ms, 20261230ULL + it);
        std::cout << "[iter " << it << "] training on " << data.size() << " positions...\n";
        train_step(data, 0.05, 2);
        NNUE::save_weights(out_path);
        std::cout << "[iter " << it << "] saved " << out_path << "\n";
    }
    return 0;
}
