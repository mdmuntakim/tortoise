#ifndef TORTOISE_NNUE_HPP
#define TORTOISE_NNUE_HPP

#include "board.hpp"
#include <array>
#include <string>

namespace tortoise {

// HalfKP-lite / 768 -> 256 -> 32 -> 1 perspective accumulator NNUE
constexpr int NNUE_INPUT_SIZE = 768;   // 12 piece planes * 64 squares
constexpr int NNUE_HIDDEN_SIZE = 256;
constexpr int NNUE_L2_SIZE = 32;

struct NNUEWeights {
    std::array<int16_t, NNUE_INPUT_SIZE * NNUE_HIDDEN_SIZE> feature_weights{};
    std::array<int16_t, NNUE_HIDDEN_SIZE> feature_bias{};
    std::array<int16_t, NNUE_HIDDEN_SIZE * 2 * NNUE_L2_SIZE> l1_weights{};
    std::array<int32_t, NNUE_L2_SIZE> l1_bias{};
    std::array<int16_t, NNUE_L2_SIZE> output_weights{};
    int32_t output_bias = 0;
    bool loaded = false;
};

struct Accumulator {
    std::array<int16_t, NNUE_HIDDEN_SIZE> stm{};
    std::array<int16_t, NNUE_HIDDEN_SIZE> nstm{};
    bool computed = false;
};

class NNUE {
public:
    static bool load_weights(const std::string& path);
    static void save_weights(const std::string& path);
    static void init_heuristic_weights();
    static bool is_loaded() { return weights_.loaded; }

    static Value evaluate(const Board& board);
    static Value classical_eval(const Board& board);

    // Feature-level online training helpers (used by tortoise-train)
    static NNUEWeights& mutable_weights() { return weights_; }

private:
    static NNUEWeights weights_;
    static int feature_index(Color perspective, Piece p, Square sq);
    static void compute_accumulator(const Board& board, Accumulator& acc);
};

} // namespace tortoise

#endif
