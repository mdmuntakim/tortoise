#ifndef TORTOISE_BOARD_HPP
#define TORTOISE_BOARD_HPP

#include "types.hpp"
#include <cstring>
#include <string>
#include <vector>

namespace tortoise {

struct StateInfo {
    Key key = 0;
    Key pawn_key = 0;
    int castling_rights = 0;
    Square ep_square = SQ_NONE;
    int rule50 = 0;
    int plies_from_null = 0;
    Piece captured = NO_PIECE;
    StateInfo* previous = nullptr;
};

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;
    void add(Move m) { if (count < MAX_MOVES) moves[count++] = m; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
};

class Board {
public:
    Board();
    void set_fen(const std::string& fen);
    std::string fen() const;

    Piece piece_on(Square s) const { return board_[s]; }
    Bitboard pieces(Color c) const { return by_color_[c]; }
    Bitboard pieces(PieceType pt) const { return by_type_[pt]; }
    Bitboard pieces(Color c, PieceType pt) const { return by_color_[c] & by_type_[pt]; }
    Bitboard occupied() const { return by_color_[WHITE] | by_color_[BLACK]; }
    Square king_square(Color c) const;

    Color side_to_move() const { return side_; }
    Key key() const { return st_->key; }
    int castling_rights() const { return st_->castling_rights; }
    Square ep_square() const { return st_->ep_square; }
    int rule50() const { return st_->rule50; }
    int game_ply() const { return game_ply_; }

    bool is_square_attacked(Square s, Color by_color) const;
    bool in_check() const { return is_square_attacked(king_square(side_), ~side_); }
    bool gives_check(Move m) const;

    void generate_pseudo_legal_moves(MoveList& list, bool captures_only = false) const;
    void generate_legal_moves(MoveList& list, bool captures_only = false) const;
    bool is_legal(Move m) const;

    void do_move(Move m, StateInfo& new_st);
    void undo_move(Move m);
    void do_null_move(StateInfo& new_st);
    void undo_null_move();

    bool is_draw() const;
    bool is_material_draw() const;

private:
    Piece board_[SQUARE_NB];
    Bitboard by_color_[COLOR_NB];
    Bitboard by_type_[PIECE_TYPE_NB];
    Color side_ = WHITE;
    int game_ply_ = 0;
    StateInfo root_state_;
    StateInfo* st_ = &root_state_;

    void clear();
    void put_piece(Piece p, Square s);
    void remove_piece(Square s);
    void compute_keys();
};

} // namespace tortoise

#endif
