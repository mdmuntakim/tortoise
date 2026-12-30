#include "board.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace tortoise;

namespace {

Move parse_uci_move(const Board& board, const std::string& uci) {
    if (uci.size() < 4) return MOVE_NONE;
    Square from = make_square(uci[0] - 'a', uci[1] - '1');
    Square to = make_square(uci[2] - 'a', uci[3] - '1');
    MoveType mt = NORMAL;
    PieceType promo = KNIGHT;
    if (uci.size() == 5) {
        mt = PROMOTION;
        switch (uci[4]) {
            case 'q': promo = QUEEN; break;
            case 'r': promo = ROOK; break;
            case 'b': promo = BISHOP; break;
            default: promo = KNIGHT; break;
        }
    } else if (type_of(board.piece_on(from)) == KING && std::abs(file_of(to) - file_of(from)) == 2) {
        mt = CASTLING;
    } else if (type_of(board.piece_on(from)) == PAWN && to == board.ep_square()) {
        mt = EN_PASSANT;
    }

    MoveList legal;
    board.generate_legal_moves(legal, false);
    for (int i = 0; i < legal.count; ++i) {
        Move m = legal.moves[i];
        if (m.from() == from && m.to() == to) {
            if (mt == PROMOTION && (m.type() != PROMOTION || m.promotion_type() != promo)) continue;
            return m;
        }
    }
    return MOVE_NONE;
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Board board;
    Searcher searcher(64);
    std::vector<StateInfo> state_stack(1024);
    int st_idx = 0;

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string token;
        if (!(ss >> token)) continue;

        if (token == "uci") {
            std::cout << "id name Tortoise NNUE\n";
            std::cout << "id author Muntakim\n";
            std::cout << "option name Hash type spin default 64 min 1 max 4096\n";
            std::cout << "option name EvalFile type string default weights/tortoise.nnue\n";
            std::cout << "uciok\n" << std::flush;
        } else if (token == "isready") {
            if (!NNUE::is_loaded()) {
                if (!NNUE::load_weights("weights/tortoise.nnue")) {
                    NNUE::init_heuristic_weights();
                }
            }
            std::cout << "readyok\n" << std::flush;
        } else if (token == "setoption") {
            std::string name, val;
            ss >> name;
            std::string opt_name;
            while (ss >> token && token != "value") {
                if (!opt_name.empty()) opt_name += " ";
                opt_name += token;
            }
            std::getline(ss, val);
            if (!val.empty() && val[0] == ' ') val.erase(0, 1);
            if (opt_name == "Hash") {
                size_t mb = static_cast<size_t>(std::stoull(val));
                searcher = Searcher(std::max<size_t>(1, std::min<size_t>(4096, mb)));
            } else if (opt_name == "EvalFile") {
                if (!NNUE::load_weights(val)) {
                    NNUE::init_heuristic_weights();
                }
            }
        } else if (token == "ucinewgame") {
            searcher.clear_tt();
            board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            st_idx = 0;
        } else if (token == "position") {
            std::string sub;
            ss >> sub;
            st_idx = 0;
            if (sub == "startpos") {
                board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            } else if (sub == "fen") {
                std::string fen, part;
                for (int i = 0; i < 6 && (ss >> part); ++i) {
                    if (!fen.empty()) fen += ' ';
                    fen += part;
                }
                board.set_fen(fen);
            }
            while (ss >> token) {
                if (token == "moves") continue;
                Move m = parse_uci_move(board, token);
                if (m.is_ok() && st_idx < 1023) {
                    board.do_move(m, state_stack[st_idx++]);
                }
            }
        } else if (token == "go") {
            SearchLimits limits;
            while (ss >> token) {
                if (token == "depth") ss >> limits.depth;
                else if (token == "movetime") ss >> limits.movetime_ms;
                else if (token == "wtime") ss >> limits.wtime_ms;
                else if (token == "btime") ss >> limits.btime_ms;
                else if (token == "winc") ss >> limits.winc_ms;
                else if (token == "binc") ss >> limits.binc_ms;
                else if (token == "nodes") ss >> limits.nodes;
                else if (token == "infinite") limits.infinite = true;
            }
            if (!NNUE::is_loaded()) {
                if (!NNUE::load_weights("weights/tortoise.nnue")) {
                    NNUE::init_heuristic_weights();
                }
            }
            SearchInfo info = searcher.search(board, limits);
            std::cout << "bestmove " << move_to_uci(info.best_move) << "\n" << std::flush;
        } else if (token == "stop") {
            searcher.stop();
        } else if (token == "quit") {
            searcher.stop();
            break;
        }
    }
    return 0;
}
