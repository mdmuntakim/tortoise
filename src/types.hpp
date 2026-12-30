#ifndef TORTOISE_TYPES_HPP
#define TORTOISE_TYPES_HPP

#include <cstdint>
#include <array>
#include <string>

namespace tortoise {

enum Color : int { WHITE = 0, BLACK = 1, COLOR_NB = 2 };

enum PieceType : int {
    NO_PIECE_TYPE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6,
    PIECE_TYPE_NB = 7
};

enum Piece : int {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_ROOK = 4, W_QUEEN = 5, W_KING = 6,
    B_PAWN = 9, B_KNIGHT = 10, B_BISHOP = 11, B_ROOK = 12, B_QUEEN = 13, B_KING = 14,
    PIECE_NB = 16
};

enum Square : int {
    SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64,
    SQUARE_NB = 64
};

enum MoveType : int {
    NORMAL = 0,
    PROMOTION = 1 << 14,
    EN_PASSANT = 2 << 14,
    CASTLING = 3 << 14
};

using Bitboard = uint64_t;
using Key = uint64_t;
using Value = int32_t;

constexpr Value VALUE_ZERO = 0;
constexpr Value VALUE_DRAW = 0;
constexpr Value VALUE_MATE = 32000;
constexpr Value VALUE_INFINITE = 32001;
constexpr Value VALUE_NONE = 32002;
constexpr Value VALUE_MATE_IN_MAX_PLY = VALUE_MATE - 256;
constexpr Value VALUE_MATED_IN_MAX_PLY = -VALUE_MATE_IN_MAX_PLY;

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;

constexpr Color operator~(Color c) { return static_cast<Color>(c ^ 1); }

constexpr Square make_square(int file, int rank) {
    return static_cast<Square>((rank << 3) | file);
}
constexpr int file_of(Square s) { return s & 7; }
constexpr int rank_of(Square s) { return s >> 3; }

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>((c << 3) | pt);
}
constexpr Color color_of(Piece p) { return static_cast<Color>(p >> 3); }
constexpr PieceType type_of(Piece p) { return static_cast<PieceType>(p & 7); }

struct Move {
    uint16_t data = 0;
    constexpr Move() = default;
    constexpr explicit Move(uint16_t d) : data(d) {}
    static constexpr Move make(Square from, Square to, MoveType mt = NORMAL, PieceType promo = KNIGHT) {
        return Move(static_cast<uint16_t>(mt | ((promo - KNIGHT) << 12) | (to << 6) | from));
    }
    constexpr Square from() const { return static_cast<Square>(data & 0x3F); }
    constexpr Square to() const { return static_cast<Square>((data >> 6) & 0x3F); }
    constexpr MoveType type() const { return static_cast<MoveType>(data & (3 << 14)); }
    constexpr PieceType promotion_type() const { return static_cast<PieceType>(((data >> 12) & 3) + KNIGHT); }
    constexpr bool is_ok() const { return data != 0; }
    constexpr bool operator==(Move m) const { return data == m.data; }
    constexpr bool operator!=(Move m) const { return data != m.data; }
};

constexpr Move MOVE_NONE = Move(0);
constexpr Move MOVE_NULL = Move(0xFFFF);

inline std::string square_to_uci(Square s) {
    std::string out;
    out += static_cast<char>('a' + file_of(s));
    out += static_cast<char>('1' + rank_of(s));
    return out;
}

inline std::string move_to_uci(Move m) {
    if (!m.is_ok() || m == MOVE_NULL) return "0000";
    std::string s = square_to_uci(m.from()) + square_to_uci(m.to());
    if (m.type() == PROMOTION) {
        const char pchars[] = "nbrq";
        s += pchars[m.promotion_type() - KNIGHT];
    }
    return s;
}

} // namespace tortoise

#endif
