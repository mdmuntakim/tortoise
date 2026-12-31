#include "search.hpp"
#include "nnue.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace tortoise {

namespace {
constexpr int MVV_LVA[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 900, 20000};

inline int16_t score_to_tt(Value s, int ply) {
    if (s >= VALUE_MATE_IN_MAX_PLY) s += ply;
    else if (s <= -VALUE_MATE_IN_MAX_PLY) s -= ply;
    return static_cast<int16_t>(std::clamp<Value>(s, -32000, 32000));
}

inline Value score_from_tt(int16_t s, int ply) {
    Value v = s;
    if (v >= VALUE_MATE_IN_MAX_PLY) v -= ply;
    else if (v <= -VALUE_MATE_IN_MAX_PLY) v += ply;
    return v;
}
}

Searcher::Searcher(size_t hash_mb) {
    size_t bytes = hash_mb * 1024 * 1024;
    size_t count = std::max<size_t>(1024, bytes / sizeof(TTEntry));
    tt_.resize(count);
    clear_tt();
}

void Searcher::clear_tt() {
    std::fill(tt_.begin(), tt_.end(), TTEntry{});
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(history_, 0, sizeof(history_));
}

int64_t Searcher::now_ms() const {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool Searcher::time_up() const {
    if (stop_.load(std::memory_order_relaxed)) return true;
    if (hard_limit_ms_ > 0 && (nodes_ & 1023) == 0 && now_ms() - start_ms_ >= hard_limit_ms_) {
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    return false;
}

int Searcher::score_move(const Board& board, Move m, Move tt_move, int ply) const {
    if (m == tt_move) return 10000000;
    if (m.type() == PROMOTION) return 5000000 + MVV_LVA[m.promotion_type()];
    Piece cap = board.piece_on(m.to());
    if (cap != NO_PIECE || m.type() == EN_PASSANT) {
        PieceType victim = (m.type() == EN_PASSANT) ? PAWN : type_of(cap);
        PieceType attacker = type_of(board.piece_on(m.from()));
        return 4000000 + MVV_LVA[victim] * 16 - MVV_LVA[attacker];
    }
    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 3000000;
        if (m == killers_[ply][1]) return 2900000;
    }
    return history_[board.side_to_move()][m.from()][m.to()];
}

Value Searcher::quiescence(Board& board, Value alpha, Value beta, int ply) {
    nodes_++;
    if (time_up()) return 0;
    if (board.is_draw()) return VALUE_DRAW;
    if (ply >= MAX_PLY - 1) return NNUE::evaluate(board);

    bool in_check = board.in_check();
    Value stand_pat = VALUE_NONE;
    if (!in_check) {
        stand_pat = NNUE::evaluate(board);
        if (stand_pat >= beta) return stand_pat;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList list;
    board.generate_legal_moves(list, !in_check);
    if (list.count == 0) {
        if (in_check) return -VALUE_MATE + ply;
        return alpha;
    }

    std::array<int, MAX_MOVES> scores{};
    for (int i = 0; i < list.count; ++i) scores[i] = score_move(board, list.moves[i], MOVE_NONE, ply);

    for (int i = 0; i < list.count; ++i) {
        int best = i;
        for (int j = i + 1; j < list.count; ++j)
            if (scores[j] > scores[best]) best = j;
        std::swap(list.moves[i], list.moves[best]);
        std::swap(scores[i], scores[best]);

        Move m = list.moves[i];
        if (!in_check && m.type() != PROMOTION) {
            Piece cap = board.piece_on(m.to());
            if (cap != NO_PIECE && stand_pat + MVV_LVA[type_of(cap)] + 180 <= alpha) continue;
        }

        StateInfo st;
        board.do_move(m, st);
        Value score = -quiescence(board, -beta, -alpha, ply + 1);
        board.undo_move(m);

        if (stop_.load(std::memory_order_relaxed)) return 0;
        if (score >= beta) return score;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

Value Searcher::alpha_beta(Board& board, Value alpha, Value beta, int depth, int ply, bool allow_null) {
    nodes_++;
    if (time_up()) return 0;

    if (ply > 0 && board.is_draw()) return VALUE_DRAW;
    if (ply >= MAX_PLY - 1) return NNUE::evaluate(board);

    // Mate distance pruning: cut branches that cannot improve a found mate.
    if (ply > 0) {
        alpha = std::max<Value>(alpha, -VALUE_MATE + ply);
        beta = std::min<Value>(beta, VALUE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    bool pv_node = (beta - alpha) > 1;
    bool in_check = board.in_check();

    if (in_check && ply < MAX_PLY / 2) depth = std::max(1, depth + 1);
    if (depth <= 0) return quiescence(board, alpha, beta, ply);

    TTEntry& tte = tt_[board.key() % tt_.size()];
    Move tt_move = MOVE_NONE;
    if (tte.key == board.key()) {
        tt_move = tte.best_move;
        if (!pv_node && tte.depth >= depth) {
            Value tt_score = score_from_tt(tte.score, ply);
            if (tte.bound == 1) return tt_score;
            if (tte.bound == 3 && tt_score >= beta) return tt_score;
            if (tte.bound == 2 && tt_score <= alpha) return tt_score;
        }
    }

    // Internal iterative reduction when no TT move is available at high depth.
    if (depth >= 4 && tt_move == MOVE_NONE && !in_check) depth--;

    Value static_eval = in_check ? -VALUE_INFINITE : NNUE::evaluate(board);

    if (!pv_node && !in_check && depth <= 4 && std::abs(beta) < VALUE_MATE_IN_MAX_PLY) {
        Value margin = 85 * depth;
        if (static_eval - margin >= beta) return static_eval;
    }

    bool has_pieces = board.pieces(board.side_to_move()) != (board.pieces(board.side_to_move(), PAWN) | board.pieces(board.side_to_move(), KING));
    if (allow_null && has_pieces && !pv_node && !in_check && depth >= 3 && ply > 0 && static_eval >= beta) {
        StateInfo nst;
        board.do_null_move(nst);
        int r = 2 + depth / 3;
        Value null_score = -alpha_beta(board, -beta, -beta + 1, depth - 1 - r, ply + 1, false);
        board.undo_null_move();
        if (stop_.load(std::memory_order_relaxed)) return 0;
        if (null_score >= beta) return (null_score >= VALUE_MATE_IN_MAX_PLY) ? beta : null_score;
    }

    MoveList list;
    board.generate_legal_moves(list, false);
    if (list.count == 0) return in_check ? (-VALUE_MATE + ply) : VALUE_DRAW;

    std::array<int, MAX_MOVES> scores{};
    for (int i = 0; i < list.count; ++i) scores[i] = score_move(board, list.moves[i], tt_move, ply);

    Value best_score = -VALUE_INFINITE;
    Move best_move = list.moves[0];
    uint8_t bound = 2;
    int searched = 0;
    int quiet_searched = 0;

    bool can_futility = !pv_node && !in_check && depth <= 2 && std::abs(alpha) < VALUE_MATE_IN_MAX_PLY;
    Value futility_margin = 110 * depth;

    for (int i = 0; i < list.count; ++i) {
        int best_idx = i;
        for (int j = i + 1; j < list.count; ++j)
            if (scores[j] > scores[best_idx]) best_idx = j;
        std::swap(list.moves[i], list.moves[best_idx]);
        std::swap(scores[i], scores[best_idx]);

        Move m = list.moves[i];
        bool is_capture = (board.piece_on(m.to()) != NO_PIECE) || (m.type() == EN_PASSANT);
        bool is_quiet = !is_capture && (m.type() != PROMOTION);

        if (is_quiet && searched > 0 && !pv_node && !in_check) {
            if (depth <= 2 && quiet_searched >= (3 + depth * 5)) continue;
            if (can_futility && static_eval + futility_margin <= alpha) {
                quiet_searched++;
                continue;
            }
        }

        StateInfo st;
        board.do_move(m, st);
        bool gives_chk = board.in_check();

        Value score = 0;
        if (searched == 0) {
            score = -alpha_beta(board, -beta, -alpha, depth - 1, ply + 1, true);
        } else {
            int reduction = 0;
            if (depth >= 3 && searched >= 3 && is_quiet && !in_check && !gives_chk) {
                reduction = 1 + (depth >= 6 ? 1 : 0) + (searched >= 10 ? 1 : 0);
                reduction = std::min(reduction, depth - 2);
            }
            score = -alpha_beta(board, -alpha - 1, -alpha, depth - 1 - reduction, ply + 1, true);
            if (score > alpha && reduction > 0) {
                score = -alpha_beta(board, -alpha - 1, -alpha, depth - 1, ply + 1, true);
            }
            if (score > alpha && score < beta) {
                score = -alpha_beta(board, -beta, -alpha, depth - 1, ply + 1, true);
            }
        }
        board.undo_move(m);

        if (stop_.load(std::memory_order_relaxed)) return 0;
        searched++;
        if (is_quiet) quiet_searched++;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                bound = 1;
                if (score >= beta) {
                    bound = 3;
                    if (is_quiet && ply < MAX_PLY) {
                        if (killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        int& h = history_[board.side_to_move()][m.from()][m.to()];
                        int bonus = depth * depth;
                        h += bonus - (h * bonus) / 16384;
                    }
                    break;
                }
            }
        }
    }

    tte.key = board.key();
    tte.best_move = best_move;
    tte.score = score_to_tt(best_score, ply);
    tte.eval = static_cast<int16_t>(std::clamp<Value>(static_eval, -32000, 32000));
    tte.depth = static_cast<uint8_t>(std::clamp(depth, 0, 255));
    tte.bound = bound;

    return best_score;
}

SearchInfo Searcher::search(Board& board, const SearchLimits& limits) {
    stop_.store(false, std::memory_order_relaxed);
    nodes_ = 0;
    start_ms_ = now_ms();

    int64_t my_time = (board.side_to_move() == WHITE) ? limits.wtime_ms : limits.btime_ms;
    int64_t my_inc = (board.side_to_move() == WHITE) ? limits.winc_ms : limits.binc_ms;

    if (limits.movetime_ms > 0) {
        hard_limit_ms_ = std::max<int64_t>(1, limits.movetime_ms - 10);
    } else if (my_time > 0) {
        int64_t alloc = my_time / 25 + my_inc / 2;
        hard_limit_ms_ = std::max<int64_t>(10, std::min<int64_t>(alloc, my_time / 2));
    } else {
        hard_limit_ms_ = 0;
    }

    MoveList root_moves;
    board.generate_legal_moves(root_moves, false);
    SearchInfo info;
    if (root_moves.count == 0) return info;
    info.best_move = root_moves.moves[0];

    int max_d = limits.infinite ? MAX_PLY - 2 : std::min(limits.depth, MAX_PLY - 2);
    for (int d = 1; d <= max_d; ++d) {
        Value delta = 40;
        Value alpha = (d >= 4) ? std::max<Value>(-VALUE_INFINITE, info.score - delta) : -VALUE_INFINITE;
        Value beta = (d >= 4) ? std::min<Value>(VALUE_INFINITE, info.score + delta) : VALUE_INFINITE;
        Value score = 0;

        while (true) {
            score = alpha_beta(board, alpha, beta, d, 0, true);
            if (stop_.load(std::memory_order_relaxed)) break;
            if (score <= alpha && alpha > -VALUE_INFINITE) {
                alpha = std::max<Value>(-VALUE_INFINITE, score - delta);
                delta *= 2;
            } else if (score >= beta && beta < VALUE_INFINITE) {
                beta = std::min<Value>(VALUE_INFINITE, score + delta);
                delta *= 2;
            } else {
                break;
            }
            if (delta > 1200) {
                alpha = -VALUE_INFINITE;
                beta = VALUE_INFINITE;
            }
        }
        if (stop_.load(std::memory_order_relaxed)) break;

        TTEntry& tte = tt_[board.key() % tt_.size()];
        if (tte.key == board.key() && tte.best_move.is_ok()) info.best_move = tte.best_move;
        info.score = score;
        info.depth = d;
        info.nodes = nodes_;
        info.time_ms = now_ms() - start_ms_;

        std::cout << "info depth " << d << " score cp " << score << " nodes " << nodes_
                  << " time " << info.time_ms << " pv " << move_to_uci(info.best_move) << std::endl;

        if (hard_limit_ms_ > 0 && info.time_ms >= (hard_limit_ms_ * 3) / 4) break;
    }
    return info;
}

} // namespace tortoise
