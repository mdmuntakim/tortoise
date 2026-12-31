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
constexpr uint32_t NNUE_VERSION = 3;

// Tapered (PeSTO-inspired) middlegame/endgame material values and PSTs.
constexpr int MG_VALUE[PIECE_TYPE_NB] = {0, 82, 337, 365, 477, 1025, 0};
constexpr int EG_VALUE[PIECE_TYPE_NB] = {0, 94, 281, 297, 512,  936, 0};
constexpr int PHASE_INC[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};

constexpr int PASSED_MG[8] = {0, 5, 10, 18, 32, 55, 95, 0};
constexpr int PASSED_EG[8] = {0, 10, 18, 32, 55, 90, 145, 0};

constexpr Bitboard FILE_MASK[8] = {
    0x0101010101010101ULL, 0x0202020202020202ULL,
    0x0404040404040404ULL, 0x0808080808080808ULL,
    0x1010101010101010ULL, 0x2020202020202020ULL,
    0x4040404040404040ULL, 0x8080808080808080ULL
};

const int MG_PAWN_PST[64] = {
      0,   0,   0,   0,   0,   0,  0,   0,
    -35,  -1, -20, -23, -15,  24, 38, -22,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -14,  13,   6,  21,  23,  12, 17, -23,
     -6,   7,  26,  31,  65,  56, 25, -20,
     98, 134,  61,  95,  68, 126, 34, -11,
      0,   0,   0,   0,   0,   0,  0,   0
};
const int EG_PAWN_PST[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     13,   8,   8,  10,  13,   0,   2,  -7,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
     32,  24,  13,   5,  -2,   4,  17,  17,
     94, 100,  85,  67,  56,  53,  82,  84,
    178, 173, 158, 134, 147, 132, 165, 187,
      0,   0,   0,   0,   0,   0,   0,   0
};

const int MG_KNIGHT_PST[64] = {
   -105, -21, -58, -33, -17, -28, -19, -23,
    -29, -53, -12,  -3,  -1,  18, -14, -19,
    -23,  -9,  12,  10,  19,  17,  25, -16,
    -13,   4,  16,  13,  28,  19,  21,  -8,
     -9,  17,  19,  53,  37,  69,  18,  22,
    -47,  60,  37,  65,  84, 129,  73,  44,
    -73, -41,  72,  36,  23,  62,   7, -17,
   -167, -89, -34, -49,  61, -97, -15,-107
};
const int EG_KNIGHT_PST[64] = {
    -29, -51, -23, -15, -22, -18, -50, -64,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -58, -38, -13, -28, -31, -27, -63, -99
};

const int MG_BISHOP_PST[64] = {
    -33,  -3, -14, -21, -13, -12, -39, -21,
      4,  15,  16,   0,   7,  21,  33,   1,
      0,  15,  15,  15,  14,  27,  18,  10,
     -6,  13,  13,  26,  34,  12,  10,   4,
     -4,   5,  19,  50,  37,  37,   7,  -2,
    -16,  37,  43,  40,  35,  50,  37,  -2,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -29,   4, -82, -37, -25, -42,   7,  -8
};
const int EG_BISHOP_PST[64] = {
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
     -3,   9,  12,   9,  14,  10,   3,   2,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
    -14, -21, -11,  -8,  -7,  -9, -17, -24
};

const int MG_ROOK_PST[64] = {
    -19, -13,   1,  17,  16,   7, -37, -26,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -24, -11,   7,  26,  24,  35,  -8, -20,
     -5,  19,  26,  36,  17,  45,  61,  16,
     27,  32,  58,  62,  80,  67,  26,  44,
     32,  42,  32,  51,  63,   9,  31,  43
};
const int EG_ROOK_PST[64] = {
     -9,   2,   3,  -1,  -5, -13,   4, -20,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
      4,   3,  13,   1,   2,   1,  -1,   2,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
     11,  13,  13,  11,  -3,   3,   8,   3,
     13,  10,  18,  15,  12,  12,   8,   5
};

const int MG_QUEEN_PST[64] = {
     -1, -18,  -9,  10, -15, -25, -31, -50,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -28,   0,  29,  12,  59,  44,  43,  45
};
const int EG_QUEEN_PST[64] = {
    -33, -28, -22, -43,  -5, -32, -20, -41,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -18,  28,  19,  47,  31,  34,  39,  23,
      3,  22,  24,  45,  57,  40,  57,  36,
    -20,   6,   9,  49,  47,  35,  19,   9,
    -17,  20,  32,  41,  58,  25,  30,   0,
     -9,  22,  22,  27,  27,  19,  10,  20
};

const int MG_KING_PST[64] = {
    -15,  36,  12, -54,   8, -28,  24,  14,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -14, -14, -22, -46, -44, -30, -15, -27,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -17, -20, -12, -27, -30, -25, -14, -36,
     -9,  24,   2, -16, -20,   6,  22, -22,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
    -65,  23,  16, -15, -56, -34,   2,  13
};
const int EG_KING_PST[64] = {
    -53, -34, -21, -11, -28, -14, -24, -43,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -18,  -4,  21,  24,  27,  23,   9, -11,
     -8,  22,  24,  27,  26,  33,  26,   3,
     10,  17,  23,  15,  20,  45,  44,  13,
    -12,  17,  14,  17,  17,  38,  23,  11,
    -74, -35, -18, -18, -11,  15,   4, -17
};

const int* MG_PST[PIECE_TYPE_NB] = {nullptr, MG_PAWN_PST, MG_KNIGHT_PST, MG_BISHOP_PST, MG_ROOK_PST, MG_QUEEN_PST, MG_KING_PST};
const int* EG_PST[PIECE_TYPE_NB] = {nullptr, EG_PAWN_PST, EG_KNIGHT_PST, EG_BISHOP_PST, EG_ROOK_PST, EG_QUEEN_PST, EG_KING_PST};

inline bool is_passed_pawn(Color c, int sq, Bitboard enemy_pawns) {
    int f = sq & 7;
    int r = sq >> 3;
    Bitboard adj = FILE_MASK[f];
    if (f > 0) adj |= FILE_MASK[f - 1];
    if (f < 7) adj |= FILE_MASK[f + 1];
    if (c == WHITE) {
        if (r >= 7) return true;
        Bitboard ahead = ~((1ULL << ((r + 1) * 8)) - 1);
        return (enemy_pawns & adj & ahead) == 0;
    } else {
        if (r <= 0) return true;
        Bitboard ahead = (1ULL << (r * 8)) - 1;
        return (enemy_pawns & adj & ahead) == 0;
    }
}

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
    int mg[2] = {0, 0};
    int eg[2] = {0, 0};
    int bishops[2] = {0, 0};
    int phase = 0;

    Bitboard w_pawns = board.pieces(WHITE, PAWN);
    Bitboard b_pawns = board.pieces(BLACK, PAWN);

    Bitboard occ = board.pieces(WHITE) | board.pieces(BLACK);
    while (occ) {
        int s = __builtin_ctzll(occ);
        occ &= occ - 1;
        Piece p = board.piece_on(static_cast<Square>(s));
        Color c = color_of(p);
        PieceType pt = type_of(p);
        int idx = (c == WHITE) ? s : (s ^ 56);
        mg[c] += MG_VALUE[pt] + MG_PST[pt][idx];
        eg[c] += EG_VALUE[pt] + EG_PST[pt][idx];
        phase += PHASE_INC[pt];

        int f = s & 7;
        int r = s >> 3;
        if (pt == BISHOP) {
            bishops[c]++;
        } else if (pt == PAWN) {
            Bitboard my_pawns = (c == WHITE) ? w_pawns : b_pawns;
            Bitboard en_pawns = (c == WHITE) ? b_pawns : w_pawns;
            if (is_passed_pawn(c, s, en_pawns)) {
                int rel_r = (c == WHITE) ? r : (7 - r);
                mg[c] += PASSED_MG[rel_r];
                eg[c] += PASSED_EG[rel_r];
            }
            Bitboard adj_files = 0;
            if (f > 0) adj_files |= FILE_MASK[f - 1];
            if (f < 7) adj_files |= FILE_MASK[f + 1];
            if ((my_pawns & adj_files) == 0) {
                mg[c] -= 12;
                eg[c] -= 16;
            }
        } else if (pt == ROOK) {
            Bitboard my_pawns = (c == WHITE) ? w_pawns : b_pawns;
            Bitboard en_pawns = (c == WHITE) ? b_pawns : w_pawns;
            if ((my_pawns & FILE_MASK[f]) == 0) {
                if ((en_pawns & FILE_MASK[f]) == 0) {
                    mg[c] += 22;
                    eg[c] += 10;
                } else {
                    mg[c] += 11;
                    eg[c] += 5;
                }
            }
        }
    }

    for (int f = 0; f < 8; ++f) {
        int wc = __builtin_popcountll(w_pawns & FILE_MASK[f]);
        int bc = __builtin_popcountll(b_pawns & FILE_MASK[f]);
        if (wc > 1) { mg[WHITE] -= 10 * (wc - 1); eg[WHITE] -= 18 * (wc - 1); }
        if (bc > 1) { mg[BLACK] -= 10 * (bc - 1); eg[BLACK] -= 18 * (bc - 1); }
    }

    if (bishops[WHITE] >= 2) { mg[WHITE] += 32; eg[WHITE] += 52; }
    if (bishops[BLACK] >= 2) { mg[BLACK] += 32; eg[BLACK] += 52; }

    for (int c_i = 0; c_i < 2; ++c_i) {
        Color c = static_cast<Color>(c_i);
        Square ksq = board.king_square(c);
        if (ksq == SQ_NONE) continue;
        int kf = file_of(ksq), kr = rank_of(ksq);
        Bitboard my_pawns = (c == WHITE) ? w_pawns : b_pawns;
        int shield_r = (c == WHITE) ? (kr + 1) : (kr - 1);
        if (shield_r >= 0 && shield_r <= 7 && ((c == WHITE && kr <= 1) || (c == BLACK && kr >= 6))) {
            int shield = 0;
            for (int df = -1; df <= 1; ++df) {
                int nf = kf + df;
                if (nf < 0 || nf > 7) continue;
                if (my_pawns & (1ULL << make_square(nf, shield_r))) shield++;
            }
            mg[c] += shield * 10;
        }
    }

    int mg_phase = std::min(phase, 24);
    int eg_phase = 24 - mg_phase;
    int mg_score = mg[WHITE] - mg[BLACK];
    int eg_score = eg[WHITE] - eg[BLACK];
    Value score = (mg_score * mg_phase + eg_score * eg_phase) / 24;
    // Damp evaluation toward draw as 50-move counter rises (fortress/endgame awareness).
    int r50 = board.rule50();
    if (r50 > 40) score = score * std::max(0, 100 - r50) / 60;
    return (board.side_to_move() == WHITE) ? (score + 10) : (-score + 10);
}

Value NNUE::evaluate(const Board& board) {
    const Value base = classical_eval(board);
    if (!loaded_) return base;

    const Color us = board.side_to_move();
    float acc[2][NNUE_HIDDEN_SIZE];
    std::memcpy(acc[0], weights_.bias, sizeof(weights_.bias));
    std::memcpy(acc[1], weights_.bias, sizeof(weights_.bias));
    Bitboard occ = board.pieces(WHITE) | board.pieces(BLACK);
    while (occ) {
        const Square sq = static_cast<Square>(__builtin_ctzll(occ));
        occ &= occ - 1;
        const Piece p = board.piece_on(sq);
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
