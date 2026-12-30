#include "nnue.hpp"
#include <fstream>
#include <algorithm>
#include <cstring>
#include <cmath>

namespace tortoise {

NNUEWeights NNUE::weights_{};

namespace {
constexpr uint32_t NNUE_MAGIC = 0x544E4E55; // "TNNU"
constexpr uint32_t NNUE_VERSION = 1;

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
    Color pc = color_of(p);
    PieceType pt = type_of(p);
    int color_idx = (pc == perspective) ? 0 : 1;
    int pt_idx = static_cast<int>(pt) - 1;
    int sq_idx = (perspective == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
    return (color_idx * 6 + pt_idx) * 64 + sq_idx;
}

void NNUE::init_heuristic_weights() {
    uint64_t seed = 0x544F52544F495345ULL;
    auto rng = [&]() -> int16_t {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int16_t>((static_cast<int64_t>(seed >> 48) - 32768) / 256);
    };

    weights_.feature_bias.fill(0);
    for (size_t i = 0; i < weights_.feature_weights.size(); ++i)
        weights_.feature_weights[i] = rng();

    // Seed first hidden slots with material & PST priors
    for (int pers = 0; pers < 2; ++pers) {
        Color c = static_cast<Color>(pers);
        for (int s = 0; s < SQUARE_NB; ++s) {
            Square sq = static_cast<Square>(s);
            int mirror = (c == WHITE) ? s : (s ^ 56);
            int p_idx = feature_index(c, make_piece(c, PAWN), sq);
            int n_idx = feature_index(c, make_piece(c, KNIGHT), sq);
            int b_idx = feature_index(c, make_piece(c, BISHOP), sq);
            int r_idx = feature_index(c, make_piece(c, ROOK), sq);
            int q_idx = feature_index(c, make_piece(c, QUEEN), sq);
            weights_.feature_weights[p_idx * NNUE_HIDDEN_SIZE + 0] = static_cast<int16_t>(100 + PAWN_PST[mirror]);
            weights_.feature_weights[n_idx * NNUE_HIDDEN_SIZE + 1] = static_cast<int16_t>(320 + KNIGHT_PST[mirror]);
            weights_.feature_weights[b_idx * NNUE_HIDDEN_SIZE + 2] = 330;
            weights_.feature_weights[r_idx * NNUE_HIDDEN_SIZE + 3] = 500;
            weights_.feature_weights[q_idx * NNUE_HIDDEN_SIZE + 4] = 900;
        }
    }

    weights_.l1_bias.fill(0);
    for (size_t i = 0; i < weights_.l1_weights.size(); ++i)
        weights_.l1_weights[i] = rng();
    weights_.l1_weights[0 * NNUE_L2_SIZE + 0] = 64;
    weights_.l1_weights[1 * NNUE_L2_SIZE + 0] = 64;
    weights_.l1_weights[2 * NNUE_L2_SIZE + 0] = 64;
    weights_.l1_weights[3 * NNUE_L2_SIZE + 0] = 64;
    weights_.l1_weights[4 * NNUE_L2_SIZE + 0] = 64;

    weights_.output_weights.fill(0);
    weights_.output_weights[0] = 64;
    weights_.output_bias = 0;
    weights_.loaded = true;
}

bool NNUE::load_weights(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t magic = 0, version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (magic != NNUE_MAGIC || version != NNUE_VERSION) return false;

    in.read(reinterpret_cast<char*>(weights_.feature_weights.data()),
            weights_.feature_weights.size() * sizeof(int16_t));
    in.read(reinterpret_cast<char*>(weights_.feature_bias.data()),
            weights_.feature_bias.size() * sizeof(int16_t));
    in.read(reinterpret_cast<char*>(weights_.l1_weights.data()),
            weights_.l1_weights.size() * sizeof(int16_t));
    in.read(reinterpret_cast<char*>(weights_.l1_bias.data()),
            weights_.l1_bias.size() * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(weights_.output_weights.data()),
            weights_.output_weights.size() * sizeof(int16_t));
    in.read(reinterpret_cast<char*>(&weights_.output_bias), sizeof(weights_.output_bias));

    weights_.loaded = static_cast<bool>(in);
    return weights_.loaded;
}

void NNUE::save_weights(const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return;
    uint32_t magic = NNUE_MAGIC, version = NNUE_VERSION;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(weights_.feature_weights.data()),
              weights_.feature_weights.size() * sizeof(int16_t));
    out.write(reinterpret_cast<const char*>(weights_.feature_bias.data()),
              weights_.feature_bias.size() * sizeof(int16_t));
    out.write(reinterpret_cast<const char*>(weights_.l1_weights.data()),
              weights_.l1_weights.size() * sizeof(int16_t));
    out.write(reinterpret_cast<const char*>(weights_.l1_bias.data()),
              weights_.l1_bias.size() * sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(weights_.output_weights.data()),
              weights_.output_weights.size() * sizeof(int16_t));
    out.write(reinterpret_cast<const char*>(&weights_.output_bias), sizeof(weights_.output_bias));
}

void NNUE::compute_accumulator(const Board& board, Accumulator& acc) {
    Color stm = board.side_to_move();
    Color nstm = ~stm;

    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        acc.stm[i] = weights_.feature_bias[i];
        acc.nstm[i] = weights_.feature_bias[i];
    }

    for (int s = 0; s < SQUARE_NB; ++s) {
        Square sq = static_cast<Square>(s);
        Piece p = board.piece_on(sq);
        if (p == NO_PIECE || type_of(p) == KING) continue;

        int fi_stm = feature_index(stm, p, sq);
        int fi_nstm = feature_index(nstm, p, sq);
        const int16_t* w_stm = &weights_.feature_weights[fi_stm * NNUE_HIDDEN_SIZE];
        const int16_t* w_nstm = &weights_.feature_weights[fi_nstm * NNUE_HIDDEN_SIZE];

        for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
            acc.stm[i] = static_cast<int16_t>(std::clamp<int32_t>(acc.stm[i] + w_stm[i], -32767, 32767));
            acc.nstm[i] = static_cast<int16_t>(std::clamp<int32_t>(acc.nstm[i] + w_nstm[i], -32767, 32767));
        }
    }
    acc.computed = true;
}

Value NNUE::classical_eval(const Board& board) {
    Value score = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        Square sq = static_cast<Square>(s);
        Piece p = board.piece_on(sq);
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
    if (!weights_.loaded) {
        return classical_eval(board);
    }

    Accumulator acc;
    compute_accumulator(board, acc);

    // Clipped ReLU (0..127)
    std::array<int32_t, NNUE_HIDDEN_SIZE * 2> activated{};
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        activated[i] = std::clamp<int32_t>(acc.stm[i], 0, 127);
        activated[NNUE_HIDDEN_SIZE + i] = std::clamp<int32_t>(acc.nstm[i], 0, 127);
    }

    std::array<int32_t, NNUE_L2_SIZE> l2{};
    for (int j = 0; j < NNUE_L2_SIZE; ++j) {
        int64_t sum = weights_.l1_bias[j];
        for (int i = 0; i < NNUE_HIDDEN_SIZE * 2; ++i) {
            sum += static_cast<int64_t>(activated[i]) * weights_.l1_weights[i * NNUE_L2_SIZE + j];
        }
        l2[j] = std::clamp<int32_t>(static_cast<int32_t>(sum >> 6), 0, 127);
    }

    int64_t out = weights_.output_bias;
    for (int j = 0; j < NNUE_L2_SIZE; ++j) {
        out += static_cast<int64_t>(l2[j]) * weights_.output_weights[j];
    }

    // Blend gently with classical eval for stability when un-converged
    Value nnue_val = static_cast<Value>(out >> 6);
    return nnue_val;
}

} // namespace tortoise
