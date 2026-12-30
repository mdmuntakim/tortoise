#include "board.hpp"
#include <sstream>
#include <algorithm>
#include <cctype>

namespace tortoise {

namespace {

constexpr Key splitmix64(Key& state) {
    state += 0x9e3779b97f4a7c15ULL;
    Key z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Zobrist {
    Key psq[PIECE_NB][SQUARE_NB];
    Key enpassant[8];
    Key castling[16];
    Key side;
    Zobrist() {
        Key seed = 0x20261230ULL;
        for (int p = 0; p < PIECE_NB; ++p)
            for (int s = 0; s < SQUARE_NB; ++s)
                psq[p][s] = splitmix64(seed);
        for (int f = 0; f < 8; ++f)
            enpassant[f] = splitmix64(seed);
        for (int c = 0; c < 16; ++c)
            castling[c] = splitmix64(seed);
        side = splitmix64(seed);
    }
};

const Zobrist& zobrist() {
    static Zobrist z;
    return z;
}

inline int pop_lsb(Bitboard& b) {
    int idx = __builtin_ctzll(b);
    b &= b - 1;
    return idx;
}

const int KNIGHT_DELTAS[8] = {-17, -15, -10, -6, 6, 10, 15, 17};
const int KING_DELTAS[8] = {-9, -8, -7, -1, 1, 7, 8, 9};
const int BISHOP_DIRS[4] = {-9, -7, 7, 9};
const int ROOK_DIRS[4] = {-8, -1, 1, 8};

bool on_board_delta(int sq, int delta) {
    int nf = file_of(static_cast<Square>(sq)) + (delta % 8);
    if (delta == -17 || delta == 15) nf = file_of(static_cast<Square>(sq)) - 1;
    if (delta == -15 || delta == 17) nf = file_of(static_cast<Square>(sq)) + 1;
    if (delta == -10 || delta == 6)  nf = file_of(static_cast<Square>(sq)) - 2;
    if (delta == -6  || delta == 10) nf = file_of(static_cast<Square>(sq)) + 2;
    int to = sq + delta;
    if (to < 0 || to >= 64) return false;
    int f0 = file_of(static_cast<Square>(sq));
    int f1 = file_of(static_cast<Square>(to));
    int r0 = rank_of(static_cast<Square>(sq));
    int r1 = rank_of(static_cast<Square>(to));
    int df = std::abs(f1 - f0);
    int dr = std::abs(r1 - r0);
    return (df <= 2 && dr <= 2 && (df + dr) > 0);
}

} // namespace

Board::Board() {
    clear();
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

void Board::clear() {
    std::memset(board_, NO_PIECE, sizeof(board_));
    std::memset(by_color_, 0, sizeof(by_color_));
    std::memset(by_type_, 0, sizeof(by_type_));
    side_ = WHITE;
    game_ply_ = 0;
    root_state_ = StateInfo{};
    st_ = &root_state_;
}

void Board::put_piece(Piece p, Square s) {
    board_[s] = p;
    by_color_[color_of(p)] |= (1ULL << s);
    by_type_[type_of(p)] |= (1ULL << s);
}

void Board::remove_piece(Square s) {
    Piece p = board_[s];
    if (p == NO_PIECE) return;
    by_color_[color_of(p)] &= ~(1ULL << s);
    by_type_[type_of(p)] &= ~(1ULL << s);
    board_[s] = NO_PIECE;
}

Square Board::king_square(Color c) const {
    Bitboard kb = pieces(c, KING);
    return kb ? static_cast<Square>(__builtin_ctzll(kb)) : SQ_NONE;
}

void Board::compute_keys() {
    Key k = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        if (board_[s] != NO_PIECE)
            k ^= zobrist().psq[board_[s]][s];
    }
    if (st_->ep_square != SQ_NONE)
        k ^= zobrist().enpassant[file_of(st_->ep_square)];
    k ^= zobrist().castling[st_->castling_rights & 15];
    if (side_ == BLACK)
        k ^= zobrist().side;
    st_->key = k;
}

void Board::set_fen(const std::string& fen) {
    clear();
    std::istringstream ss(fen);
    std::string placement, stm, castling, ep;
    ss >> placement >> stm >> castling >> ep;
    if (!(ss >> st_->rule50)) st_->rule50 = 0;
    int fullmove = 1;
    if (!(ss >> fullmove)) fullmove = 1;

    int rank = 7, file = 0;
    for (char c : placement) {
        if (c == '/') {
            rank--;
            file = 0;
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            file += (c - '0');
        } else {
            Color col = std::isupper(static_cast<unsigned char>(c)) ? WHITE : BLACK;
            PieceType pt = NO_PIECE_TYPE;
            switch (std::tolower(static_cast<unsigned char>(c))) {
                case 'p': pt = PAWN; break;
                case 'n': pt = KNIGHT; break;
                case 'b': pt = BISHOP; break;
                case 'r': pt = ROOK; break;
                case 'q': pt = QUEEN; break;
                case 'k': pt = KING; break;
                default: break;
            }
            if (pt != NO_PIECE_TYPE && rank >= 0 && rank < 8 && file >= 0 && file < 8) {
                put_piece(make_piece(col, pt), make_square(file, rank));
            }
            file++;
        }
    }

    side_ = (stm == "b") ? BLACK : WHITE;
    int cr = 0;
    for (char c : castling) {
        if (c == 'K') cr |= 1;
        else if (c == 'Q') cr |= 2;
        else if (c == 'k') cr |= 4;
        else if (c == 'q') cr |= 8;
    }
    st_->castling_rights = cr;

    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && (ep[1] == '3' || ep[1] == '6')) {
        st_->ep_square = make_square(ep[0] - 'a', ep[1] - '1');
    } else {
        st_->ep_square = SQ_NONE;
    }

    game_ply_ = (fullmove - 1) * 2 + (side_ == BLACK ? 1 : 0);
    compute_keys();
}

std::string Board::fen() const {
    std::ostringstream ss;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board_[make_square(f, r)];
            if (p == NO_PIECE) {
                empty++;
            } else {
                if (empty > 0) { ss << empty; empty = 0; }
                const char chars[] = ".PNBRQK..pnbrqk";
                ss << chars[p];
            }
        }
        if (empty > 0) ss << empty;
        if (r > 0) ss << '/';
    }
    ss << (side_ == WHITE ? " w " : " b ");
    int cr = st_->castling_rights;
    if (!cr) ss << '-';
    else {
        if (cr & 1) ss << 'K';
        if (cr & 2) ss << 'Q';
        if (cr & 4) ss << 'k';
        if (cr & 8) ss << 'q';
    }
    ss << ' ';
    if (st_->ep_square == SQ_NONE) ss << '-';
    else ss << square_to_uci(st_->ep_square);
    ss << ' ' << st_->rule50 << ' ' << (game_ply_ / 2 + 1);
    return ss.str();
}

bool Board::is_square_attacked(Square s, Color by_color) const {
    int sq = static_cast<int>(s);
    int f = file_of(s), r = rank_of(s);

    // Pawns
    if (by_color == WHITE) {
        if (r > 0 && f > 0 && board_[make_square(f - 1, r - 1)] == W_PAWN) return true;
        if (r > 0 && f < 7 && board_[make_square(f + 1, r - 1)] == W_PAWN) return true;
    } else {
        if (r < 7 && f > 0 && board_[make_square(f - 1, r + 1)] == B_PAWN) return true;
        if (r < 7 && f < 7 && board_[make_square(f + 1, r + 1)] == B_PAWN) return true;
    }

    // Knights
    Piece target_knight = make_piece(by_color, KNIGHT);
    for (int d : KNIGHT_DELTAS) {
        int to = sq + d;
        if (to < 0 || to >= 64) continue;
        Square tsq = static_cast<Square>(to);
        int df = std::abs(file_of(tsq) - f), dr = std::abs(rank_of(tsq) - r);
        if ((df == 1 && dr == 2) || (df == 2 && dr == 1)) {
            if (board_[tsq] == target_knight) return true;
        }
    }

    // King
    Piece target_king = make_piece(by_color, KING);
    for (int d : KING_DELTAS) {
        int to = sq + d;
        if (to < 0 || to >= 64) continue;
        Square tsq = static_cast<Square>(to);
        if (std::abs(file_of(tsq) - f) <= 1 && std::abs(rank_of(tsq) - r) <= 1) {
            if (board_[tsq] == target_king) return true;
        }
    }

    Bitboard occ = occupied();
    Piece target_bq = make_piece(by_color, BISHOP);
    Piece target_qq = make_piece(by_color, QUEEN);
    for (int d : BISHOP_DIRS) {
        int cur = sq;
        while (true) {
            int pf = file_of(static_cast<Square>(cur));
            int pr = rank_of(static_cast<Square>(cur));
            cur += d;
            if (cur < 0 || cur >= 64) break;
            int nf = file_of(static_cast<Square>(cur));
            int nr = rank_of(static_cast<Square>(cur));
            if (std::abs(nf - pf) != 1 || std::abs(nr - pr) != 1) break;
            Piece p = board_[cur];
            if (p != NO_PIECE) {
                if (p == target_bq || p == target_qq) return true;
                break;
            }
        }
    }

    Piece target_rq = make_piece(by_color, ROOK);
    for (int d : ROOK_DIRS) {
        int cur = sq;
        while (true) {
            int pf = file_of(static_cast<Square>(cur));
            int pr = rank_of(static_cast<Square>(cur));
            cur += d;
            if (cur < 0 || cur >= 64) break;
            int nf = file_of(static_cast<Square>(cur));
            int nr = rank_of(static_cast<Square>(cur));
            if ((d == -1 || d == 1) && nr != pr) break;
            if ((d == -8 || d == 8) && nf != pf) break;
            Piece p = board_[cur];
            if (p != NO_PIECE) {
                if (p == target_rq || p == target_qq) return true;
                break;
            }
        }
    }
    (void)occ;
    return false;
}

void Board::generate_pseudo_legal_moves(MoveList& list, bool captures_only) const {
    list.count = 0;
    Color us = side_;
    Color them = ~us;
    Bitboard occ = occupied();

    // Pawns
    Bitboard pawns = pieces(us, PAWN);
    while (pawns) {
        Square from = static_cast<Square>(pop_lsb(pawns));
        int f = file_of(from), r = rank_of(from);
        int dir = (us == WHITE) ? 1 : -1;
        int start_r = (us == WHITE) ? 1 : 6;
        int promo_r = (us == WHITE) ? 6 : 1;

        if (!captures_only) {
            Square to = make_square(f, r + dir);
            if (board_[to] == NO_PIECE) {
                if (r == promo_r) {
                    list.add(Move::make(from, to, PROMOTION, QUEEN));
                    list.add(Move::make(from, to, PROMOTION, ROOK));
                    list.add(Move::make(from, to, PROMOTION, BISHOP));
                    list.add(Move::make(from, to, PROMOTION, KNIGHT));
                } else {
                    list.add(Move::make(from, to, NORMAL));
                    if (r == start_r) {
                        Square to2 = make_square(f, r + 2 * dir);
                        if (board_[to2] == NO_PIECE)
                            list.add(Move::make(from, to2, NORMAL));
                    }
                }
            }
        }

        for (int df : {-1, 1}) {
            int nf = f + df;
            if (nf < 0 || nf > 7) continue;
            Square to = make_square(nf, r + dir);
            Piece target = board_[to];
            if (target != NO_PIECE && color_of(target) == them) {
                if (r == promo_r) {
                    list.add(Move::make(from, to, PROMOTION, QUEEN));
                    list.add(Move::make(from, to, PROMOTION, ROOK));
                    list.add(Move::make(from, to, PROMOTION, BISHOP));
                    list.add(Move::make(from, to, PROMOTION, KNIGHT));
                } else {
                    list.add(Move::make(from, to, NORMAL));
                }
            } else if (to == st_->ep_square) {
                list.add(Move::make(from, to, EN_PASSANT));
            }
        }
    }

    // Knights
    Bitboard knights = pieces(us, KNIGHT);
    while (knights) {
        Square from = static_cast<Square>(pop_lsb(knights));
        int f = file_of(from), r = rank_of(from);
        for (int d : KNIGHT_DELTAS) {
            int to = static_cast<int>(from) + d;
            if (to < 0 || to >= 64) continue;
            Square tsq = static_cast<Square>(to);
            int df = std::abs(file_of(tsq) - f), dr = std::abs(rank_of(tsq) - r);
            if (!((df == 1 && dr == 2) || (df == 2 && dr == 1))) continue;
            Piece target = board_[tsq];
            if (target == NO_PIECE) {
                if (!captures_only) list.add(Move::make(from, tsq, NORMAL));
            } else if (color_of(target) == them) {
                list.add(Move::make(from, tsq, NORMAL));
            }
        }
    }

    // Sliders: Bishops, Rooks, Queens
    auto gen_sliders = [&](Bitboard bb, const int* dirs, int ndirs, bool diag) {
        while (bb) {
            Square from = static_cast<Square>(pop_lsb(bb));
            for (int i = 0; i < ndirs; ++i) {
                int d = dirs[i];
                int cur = static_cast<int>(from);
                while (true) {
                    int pf = file_of(static_cast<Square>(cur));
                    int pr = rank_of(static_cast<Square>(cur));
                    cur += d;
                    if (cur < 0 || cur >= 64) break;
                    Square tsq = static_cast<Square>(cur);
                    int nf = file_of(tsq), nr = rank_of(tsq);
                    if (diag) {
                        if (std::abs(nf - pf) != 1 || std::abs(nr - pr) != 1) break;
                    } else {
                        if ((d == -1 || d == 1) && nr != pr) break;
                        if ((d == -8 || d == 8) && nf != pf) break;
                    }
                    Piece target = board_[tsq];
                    if (target == NO_PIECE) {
                        if (!captures_only) list.add(Move::make(from, tsq, NORMAL));
                    } else {
                        if (color_of(target) == them) list.add(Move::make(from, tsq, NORMAL));
                        break;
                    }
                }
            }
        }
    };

    gen_sliders(pieces(us, BISHOP), BISHOP_DIRS, 4, true);
    gen_sliders(pieces(us, ROOK), ROOK_DIRS, 4, false);
    gen_sliders(pieces(us, QUEEN), BISHOP_DIRS, 4, true);
    gen_sliders(pieces(us, QUEEN), ROOK_DIRS, 4, false);

    // King
    Square ksq = king_square(us);
    if (ksq != SQ_NONE) {
        int f = file_of(ksq), r = rank_of(ksq);
        for (int d : KING_DELTAS) {
            int to = static_cast<int>(ksq) + d;
            if (to < 0 || to >= 64) continue;
            Square tsq = static_cast<Square>(to);
            if (std::abs(file_of(tsq) - f) > 1 || std::abs(rank_of(tsq) - r) > 1) continue;
            Piece target = board_[tsq];
            if (target == NO_PIECE) {
                if (!captures_only) list.add(Move::make(ksq, tsq, NORMAL));
            } else if (color_of(target) == them) {
                list.add(Move::make(ksq, tsq, NORMAL));
            }
        }

        // Castling
        if (!captures_only && !is_square_attacked(ksq, them)) {
            int cr = st_->castling_rights;
            if (us == WHITE) {
                if ((cr & 1) && board_[SQ_F1] == NO_PIECE && board_[SQ_G1] == NO_PIECE &&
                    !is_square_attacked(SQ_F1, BLACK) && !is_square_attacked(SQ_G1, BLACK)) {
                    list.add(Move::make(SQ_E1, SQ_G1, CASTLING));
                }
                if ((cr & 2) && board_[SQ_D1] == NO_PIECE && board_[SQ_C1] == NO_PIECE && board_[SQ_B1] == NO_PIECE &&
                    !is_square_attacked(SQ_D1, BLACK) && !is_square_attacked(SQ_C1, BLACK)) {
                    list.add(Move::make(SQ_E1, SQ_C1, CASTLING));
                }
            } else {
                if ((cr & 4) && board_[SQ_F8] == NO_PIECE && board_[SQ_G8] == NO_PIECE &&
                    !is_square_attacked(SQ_F8, WHITE) && !is_square_attacked(SQ_G8, WHITE)) {
                    list.add(Move::make(SQ_E8, SQ_G8, CASTLING));
                }
                if ((cr & 8) && board_[SQ_D8] == NO_PIECE && board_[SQ_C8] == NO_PIECE && board_[SQ_B8] == NO_PIECE &&
                    !is_square_attacked(SQ_D8, WHITE) && !is_square_attacked(SQ_C8, WHITE)) {
                    list.add(Move::make(SQ_E8, SQ_C8, CASTLING));
                }
            }
        }
    }
    (void)occ;
}

bool Board::is_legal(Move m) const {
    Board copy = *this;
    StateInfo st;
    copy.do_move(m, st);
    return !copy.is_square_attacked(copy.king_square(side_), side_);
}

void Board::generate_legal_moves(MoveList& list, bool captures_only) const {
    MoveList pseudo;
    generate_pseudo_legal_moves(pseudo, captures_only);
    list.count = 0;
    for (int i = 0; i < pseudo.count; ++i) {
        if (is_legal(pseudo.moves[i]))
            list.add(pseudo.moves[i]);
    }
}

bool Board::gives_check(Move m) const {
    Board copy = *this;
    StateInfo st;
    copy.do_move(m, st);
    return copy.in_check();
}

void Board::do_move(Move m, StateInfo& new_st) {
    new_st = *st_;
    new_st.previous = st_;
    st_ = &new_st;

    Color us = side_;
    Color them = ~us;
    Square from = m.from();
    Square to = m.to();
    Piece pc = board_[from];
    MoveType mt = m.type();

    st_->captured = NO_PIECE;
    st_->ep_square = SQ_NONE;
    st_->rule50++;
    st_->plies_from_null++;

    if (mt == EN_PASSANT) {
        Square cap_sq = make_square(file_of(to), rank_of(from));
        st_->captured = board_[cap_sq];
        remove_piece(cap_sq);
        remove_piece(from);
        put_piece(pc, to);
        st_->rule50 = 0;
    } else if (mt == CASTLING) {
        remove_piece(from);
        put_piece(pc, to);
        if (to == SQ_G1) { remove_piece(SQ_H1); put_piece(W_ROOK, SQ_F1); }
        else if (to == SQ_C1) { remove_piece(SQ_A1); put_piece(W_ROOK, SQ_D1); }
        else if (to == SQ_G8) { remove_piece(SQ_H8); put_piece(B_ROOK, SQ_F8); }
        else if (to == SQ_C8) { remove_piece(SQ_A8); put_piece(B_ROOK, SQ_D8); }
    } else {
        Piece cap = board_[to];
        if (cap != NO_PIECE) {
            st_->captured = cap;
            remove_piece(to);
            st_->rule50 = 0;
        }
        remove_piece(from);
        if (mt == PROMOTION) {
            put_piece(make_piece(us, m.promotion_type()), to);
            st_->rule50 = 0;
        } else {
            put_piece(pc, to);
        }
        if (type_of(pc) == PAWN) {
            st_->rule50 = 0;
            if (std::abs(rank_of(to) - rank_of(from)) == 2) {
                st_->ep_square = make_square(file_of(from), (rank_of(from) + rank_of(to)) / 2);
            }
        }
    }

    // Update castling rights
    if (from == SQ_E1 || to == SQ_E1) st_->castling_rights &= ~3;
    if (from == SQ_E8 || to == SQ_E8) st_->castling_rights &= ~12;
    if (from == SQ_A1 || to == SQ_A1) st_->castling_rights &= ~2;
    if (from == SQ_H1 || to == SQ_H1) st_->castling_rights &= ~1;
    if (from == SQ_A8 || to == SQ_A8) st_->castling_rights &= ~8;
    if (from == SQ_H8 || to == SQ_H8) st_->castling_rights &= ~4;

    side_ = them;
    game_ply_++;
    compute_keys();
}

void Board::undo_move(Move m) {
    Color them = side_;
    Color us = ~them;
    side_ = us;
    game_ply_--;

    Square from = m.from();
    Square to = m.to();
    MoveType mt = m.type();
    Piece pc = board_[to];

    if (mt == EN_PASSANT) {
        remove_piece(to);
        put_piece(make_piece(us, PAWN), from);
        Square cap_sq = make_square(file_of(to), rank_of(from));
        put_piece(st_->captured, cap_sq);
    } else if (mt == CASTLING) {
        remove_piece(to);
        put_piece(make_piece(us, KING), from);
        if (to == SQ_G1) { remove_piece(SQ_F1); put_piece(W_ROOK, SQ_H1); }
        else if (to == SQ_C1) { remove_piece(SQ_D1); put_piece(W_ROOK, SQ_A1); }
        else if (to == SQ_G8) { remove_piece(SQ_F8); put_piece(B_ROOK, SQ_H8); }
        else if (to == SQ_C8) { remove_piece(SQ_D8); put_piece(B_ROOK, SQ_A8); }
    } else {
        remove_piece(to);
        if (mt == PROMOTION) put_piece(make_piece(us, PAWN), from);
        else put_piece(pc, from);
        if (st_->captured != NO_PIECE) put_piece(st_->captured, to);
    }

    st_ = st_->previous;
}

void Board::do_null_move(StateInfo& new_st) {
    new_st = *st_;
    new_st.previous = st_;
    st_ = &new_st;
    st_->ep_square = SQ_NONE;
    st_->plies_from_null = 0;
    side_ = ~side_;
    game_ply_++;
    compute_keys();
}

void Board::undo_null_move() {
    side_ = ~side_;
    game_ply_--;
    st_ = st_->previous;
}

bool Board::is_material_draw() const {
    int n_white = __builtin_popcountll(by_color_[WHITE]);
    int n_black = __builtin_popcountll(by_color_[BLACK]);
    if (n_white == 1 && n_black == 1) return true;
    if (n_white + n_black == 3 && (pieces(KNIGHT) || pieces(BISHOP))) return true;
    return false;
}

bool Board::is_draw() const {
    if (st_->rule50 >= 100) return true;
    if (is_material_draw()) return true;
    int reps = 0;
    for (const StateInfo* cur = st_->previous; cur != nullptr; cur = cur->previous) {
        if (cur->key == st_->key) {
            reps++;
            if (reps >= 1) return true;
        }
        if (cur->rule50 == 0 || cur->plies_from_null == 0) break;
    }
    return false;
}

} // namespace tortoise
