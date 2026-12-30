#include "nnue.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace tortoise {

NNUEWeights NNUE::weights_{};
bool NNUE::loaded_ = false;

namespace {
constexpr uint32_t NNUE_MAGIC = 0x544E4E55;
constexpr uint32_t NNUE_VERSION = 2;

constexpr int PIECE_VALUE[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 900, 0};

const int PAWN_PST[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0
};

const int KNIGHT_PST[64] = {
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
};
} // namespace

int NNUE::feature_index(Color perspective, Piece p, Square sq) {
    int color_idx = (color_of(p) == perspective) ? 0 : 1;
    int pt_idx = static_cast<int>(type_of(p)) - 1;
    int sq_idx = (perspective == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
    return (color_idx * 6 + pt_idx) * 64 + sq_idx;
}

void NNUE::init_heuristic_weights() {
    std::memset(&weights_, 0, sizeof(weights_));
    loaded_ = true;
}

bool NNUE::load_weights(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t magic = 0, version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (magic != NNUE_MAGIC || version != NNUE_VERSION) return false;
    static NNUEWeights tmp;
    in.read(reinterpret_cast<char*>(&tmp), sizeof(tmp));
    if (!in) return false;
    weights_ = tmp;
    loaded_ = true;
    return true;
}

bool NNUE::save_weights(const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    uint32_t magic = NNUE_MAGIC, version = NNUE_VERSION;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&weights_), sizeof(weights_));
    return static_cast<bool>(out);
}

Value NNUE::classical_eval(const Board& board) {
    Value score = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        Piece p = board.piece_on(static_cast<Square>(s));
        if (p == NO_PIECE) continue;
        Color c = color_of(p);
        PieceType pt = type_of(p);
        int v = PIECE_VALUE[pt];
        int mirror = (c == WHITE) ? s : (s ^ 56);
        if (pt == PAWN) v += PAWN_PST[mirror];
        else if (pt == KNIGHT) v += KNIGHT_PST[mirror];
        score += (c == WHITE) ? v : -v;
    }
    return (board.side_to_move() == WHITE) ? score : -score;
}

Value NNUE::evaluate(const Board& board) {
    const Value base = classical_eval(board);
    if (!loaded_) return base;

    const Color us = board.side_to_move();
    float acc[2][NNUE_HIDDEN_SIZE];
    std::memcpy(acc[0], weights_.bias, sizeof(weights_.bias));
    std::memcpy(acc[1], weights_.bias, sizeof(weights_.bias));
    for (int s = 0; s < SQUARE_NB; ++s) {
        const Square sq = static_cast<Square>(s);
        const Piece p = board.piece_on(sq);
        if (p == NO_PIECE) continue;
        const float* mine = weights_.ft[feature_index(us, p, sq)];
        const float* theirs = weights_.ft[feature_index(~us, p, sq)];
        for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
            acc[0][i] += mine[i];
            acc[1][i] += theirs[i];
        }
    }
    float sum = weights_.out_bias;
    for (int v = 0; v < 2; ++v)
        for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i)
            sum += weights_.out[v * NNUE_HIDDEN_SIZE + i] * std::clamp(acc[v][i], 0.0f, 1.0f);
    return std::clamp<Value>(base + static_cast<Value>(sum * NNUE_SCALE), -20000, 20000);
}

} // namespace tortoise
