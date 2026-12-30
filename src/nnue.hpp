#ifndef TORTOISE_NNUE_HPP
#define TORTOISE_NNUE_HPP

#include "board.hpp"
#include <string>

namespace tortoise {

// Residual perspective-accumulator NNUE: 768 piece-square inputs per side -> 128 -> 1.
// It corrects the handcrafted score, so an all-zero network is exactly that score.
constexpr int NNUE_INPUT_SIZE = 768;
constexpr int NNUE_HIDDEN_SIZE = 128;
constexpr float NNUE_SCALE = 400.0f;

struct NNUEWeights {
    float ft[NNUE_INPUT_SIZE][NNUE_HIDDEN_SIZE];
    float bias[NNUE_HIDDEN_SIZE];
    float out[2 * NNUE_HIDDEN_SIZE];
    float out_bias;
};

class NNUE {
public:
    static bool load_weights(const std::string& path);
    static bool save_weights(const std::string& path);
    static void init_heuristic_weights();
    static bool is_loaded() { return loaded_; }

    static Value evaluate(const Board& board);
    static Value classical_eval(const Board& board);
    static int feature_index(Color perspective, Piece p, Square sq);
    static NNUEWeights& mutable_weights() { return weights_; }

private:
    static NNUEWeights weights_;
    static bool loaded_;
};

} // namespace tortoise

#endif
