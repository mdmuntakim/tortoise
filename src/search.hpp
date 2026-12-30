#ifndef TORTOISE_SEARCH_HPP
#define TORTOISE_SEARCH_HPP

#include "board.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace tortoise {

struct SearchLimits {
    int depth = 64;
    int64_t movetime_ms = 0;
    int64_t wtime_ms = 0;
    int64_t btime_ms = 0;
    int64_t winc_ms = 0;
    int64_t binc_ms = 0;
    uint64_t nodes = 0;
    bool infinite = false;
};

struct SearchInfo {
    Move best_move = MOVE_NONE;
    Value score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    int64_t time_ms = 0;
};

struct TTEntry {
    Key key = 0;
    Move best_move = MOVE_NONE;
    int16_t score = 0;
    int16_t eval = 0;
    uint8_t depth = 0;
    uint8_t bound = 0; // 0=none, 1=exact, 2=alpha, 3=beta
};

class Searcher {
public:
    explicit Searcher(size_t hash_mb = 64);
    // std::atomic is not assignable, so Hash resizing needs this.
    Searcher& operator=(Searcher&& other) noexcept {
        tt_ = std::move(other.tt_);
        std::memset(killers_, 0, sizeof(killers_));
        std::memset(history_, 0, sizeof(history_));
        return *this;
    }
    void clear_tt();
    void stop() { stop_.store(true, std::memory_order_relaxed); }
    SearchInfo search(Board& board, const SearchLimits& limits);

private:
    std::vector<TTEntry> tt_;
    mutable std::atomic<bool> stop_{false};
    uint64_t nodes_ = 0;
    int64_t start_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
    Move killers_[MAX_PLY][2]{};
    int history_[COLOR_NB][SQUARE_NB][SQUARE_NB]{};

    int64_t now_ms() const;
    bool time_up() const;
    int score_move(const Board& board, Move m, Move tt_move, int ply) const;
    Value quiescence(Board& board, Value alpha, Value beta, int ply);
    Value alpha_beta(Board& board, Value alpha, Value beta, int depth, int ply, bool allow_null);
};

} // namespace tortoise

#endif
