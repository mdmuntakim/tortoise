// Self-play on all cores across iterative generations, then train the residual NNUE.
// The net is kept only if it predicts unseen games better than the classical score.
#include "board.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace tortoise;

namespace {

constexpr int H = NNUE_HIDDEN_SIZE;
constexpr float C = 0.0037f;  // centipawns to win-probability logit
constexpr double PI = 3.14159265358979323846;

struct Sample {
    uint16_t f[2][32];
    uint8_t n;
    float base, target;
};

std::vector<Sample> train_set, held_set;
std::mutex data_mutex;
int games_done = 0;

Sample encode(const Board& board) {
    Sample s{};
    const Color us = board.side_to_move();
    for (int sq = 0; sq < 64 && s.n < 32; ++sq) {
        const Piece p = board.piece_on(static_cast<Square>(sq));
        if (p == NO_PIECE) continue;
        s.f[0][s.n] = static_cast<uint16_t>(NNUE::feature_index(us, p, static_cast<Square>(sq)));
        s.f[1][s.n] = static_cast<uint16_t>(NNUE::feature_index(~us, p, static_cast<Square>(sq)));
        ++s.n;
    }
    s.base = static_cast<float>(NNUE::classical_eval(board));
    return s;
}

void selfplay(unsigned seed, int seconds, int movetime_ms) {
    std::mt19937 rng(seed);
    Searcher searcher(8);
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count() < seconds) {
        Board board;
        std::vector<StateInfo> states(512);
        std::vector<Sample> samples;
        std::vector<Color> sides;
        std::vector<float> scores;
        double white = 0.5;
        int streak = 0;
        searcher.clear_tt();
        for (int ply = 0; ply < 260; ++ply) {
            MoveList legal;
            board.generate_legal_moves(legal, false);
            if (legal.count == 0) {
                if (board.in_check()) white = board.side_to_move() == WHITE ? 0.0 : 1.0;
                break;
            }
            if (board.is_draw()) break;
            Move move;
            if (ply < 8) {
                move = legal.moves[rng() % legal.count];
            } else {
                SearchLimits lim;
                lim.depth = 5;
                lim.movetime_ms = movetime_ms;
                const SearchInfo info = searcher.search(board, lim);
                move = info.best_move;
                const bool capture = board.piece_on(move.to()) != NO_PIECE || move.type() != NORMAL;
                if (!board.in_check() && !capture && std::abs(info.score) < 2000) {
                    samples.push_back(encode(board));
                    sides.push_back(board.side_to_move());
                    scores.push_back(static_cast<float>(info.score));
                }
                const int w = board.side_to_move() == WHITE ? info.score : -info.score;
                streak = w > 1100 ? std::max(streak, 0) + 1 : w < -1100 ? std::min(streak, 0) - 1 : 0;
                if (std::abs(streak) >= 5) {
                    white = streak > 0 ? 1.0 : 0.0;
                    break;
                }
            }
            board.do_move(move, states[ply]);
        }
        std::lock_guard<std::mutex> lock(data_mutex);
        auto& dest = (++games_done % 10 == 0) ? held_set : train_set;
        for (size_t i = 0; i < samples.size(); ++i) {
            const float result = static_cast<float>(sides[i] == WHITE ? white : 1.0 - white);
            samples[i].target = 0.5f * result + 0.5f / (1.0f + std::exp(-C * scores[i]));
            dest.push_back(samples[i]);
        }
    }
}

float forward(const NNUEWeights& net, const Sample& s, float acc[2][H]) {
    for (int v = 0; v < 2; ++v) {
        std::memcpy(acc[v], net.bias, sizeof(net.bias));
        for (int k = 0; k < s.n; ++k) {
            const float* row = net.ft[s.f[v][k]];
            for (int i = 0; i < H; ++i) acc[v][i] += row[i];
        }
    }
    float o = net.out_bias;
    for (int v = 0; v < 2; ++v)
        for (int i = 0; i < H; ++i) o += net.out[v * H + i] * std::clamp(acc[v][i], 0.0f, 1.0f);
    return o;
}

double loss(const NNUEWeights& net, const std::vector<Sample>& set) {
    double sum = 0;
    float acc[2][H];
    for (const Sample& s : set) {
        const float p = 1.0f / (1.0f + std::exp(-C * (s.base + NNUE_SCALE * forward(net, s, acc))));
        sum += (p - s.target) * (p - s.target);
    }
    return sum / std::max<size_t>(1, set.size());
}

double train_net(NNUEWeights& net, NNUEWeights& best_net, int epochs, unsigned seed, double baseline_loss) {
    static NNUEWeights grad;
    constexpr int N = sizeof(NNUEWeights) / sizeof(float);
    float* P = reinterpret_cast<float*>(&net);
    float* G = reinterpret_cast<float*>(&grad);
    std::mt19937 rng(seed);
    std::vector<float> m(N, 0.0f), m2(N, 0.0f);
    const size_t batch = 512;
    long step = 0;
    double best = baseline_loss;
    int stale = 0;

    for (int ep = 1; ep <= epochs && train_set.size() >= batch && !held_set.empty(); ++ep) {
        std::shuffle(train_set.begin(), train_set.end(), rng);
        const float lr = static_cast<float>(0.0001 + 0.5 * (0.0018 - 0.0001) * (1.0 + std::cos(PI * (ep - 1) / std::max(1, epochs))));
        for (size_t at = 0; at + batch <= train_set.size(); at += batch) {
            std::memset(&grad, 0, sizeof(grad));
            for (size_t n = at; n < at + batch; ++n) {
                const Sample& s = train_set[n];
                float acc[2][H];
                const float o = forward(net, s, acc);
                const float p = 1.0f / (1.0f + std::exp(-C * (s.base + NNUE_SCALE * o)));
                const float d = 2 * (p - s.target) * p * (1 - p) * C * NNUE_SCALE / batch;
                grad.out_bias += d;
                for (int v = 0; v < 2; ++v) {
                    float da[H];
                    for (int i = 0; i < H; ++i) {
                        const float a = acc[v][i];
                        grad.out[v * H + i] += d * std::clamp(a, 0.0f, 1.0f);
                        da[i] = (a > 0 && a < 1) ? d * net.out[v * H + i] : 0.0f;
                        grad.bias[i] += da[i];
                    }
                    for (int k = 0; k < s.n; ++k) {
                        float* row = grad.ft[s.f[v][k]];
                        for (int i = 0; i < H; ++i) row[i] += da[i];
                    }
                }
            }
            ++step;
            const float b1 = 1 - std::pow(0.9f, static_cast<float>(step));
            const float b2 = 1 - std::pow(0.999f, static_cast<float>(step));
            for (int k = 0; k < N; ++k) {
                m[k] = 0.9f * m[k] + 0.1f * G[k];
                m2[k] = 0.999f * m2[k] + 0.001f * G[k] * G[k];
                P[k] -= lr * ((m[k] / b1) / (std::sqrt(m2[k] / b2) + 1e-8f) + 0.05f * P[k]);
            }
        }
        const double h = loss(net, held_set);
        std::printf("epoch %d lr %.5f held-out %.5f\n", ep, lr, h);
        std::fflush(stdout);
        if (h < best) {
            best = h;
            best_net = net;
            stale = 0;
        } else if (++stale >= 6) {
            std::printf("early stop at epoch %d\n", ep);
            break;
        }
    }
    return best;
}

} // namespace

int main(int argc, char** argv) {
    int seconds = 600, epochs = 40;
    unsigned seed = 1;
    std::string out = "weights/tortoise.nnue";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--seconds") seconds = std::stoi(argv[i + 1]);
        else if (a == "--epochs") epochs = std::stoi(argv[i + 1]);
        else if (a == "--seed") seed = static_cast<unsigned>(std::stoul(argv[i + 1]));
        else if (a == "--out") out = argv[i + 1];
    }

    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    const int gen1_sec = std::max(1, seconds / 2);
    const int gen2_sec = std::max(1, seconds - gen1_sec);

    std::cout.setstate(std::ios::badbit);
    NNUE::init_heuristic_weights();

    {
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < cores; ++t) workers.emplace_back(selfplay, seed * 1000 + t, gen1_sec, 40);
        for (auto& w : workers) w.join();
    }
    std::printf("gen1 games %d, training positions %zu, held-out positions %zu\n", games_done, train_set.size(), held_set.size());
    std::fflush(stdout);

    NNUEWeights& net = NNUE::mutable_weights();
    static NNUEWeights best_net;
    best_net = net;
    const double start = loss(net, held_set);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> init(-0.04f, 0.04f);
    for (auto& row : net.ft)
        for (float& v : row) v = init(rng);
    for (float& v : net.bias) v = 0.25f;

    double best = train_net(net, best_net, epochs, seed + 1, start);
    net = best_net;

    if (gen2_sec >= 5) {
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < cores; ++t) workers.emplace_back(selfplay, seed * 2000 + t, gen2_sec, 50);
        for (auto& w : workers) w.join();
        std::printf("gen2 games %d, training positions %zu, held-out positions %zu\n", games_done, train_set.size(), held_set.size());
        std::fflush(stdout);
        static NNUEWeights zero_net{};
        const double full_start = loss(zero_net, held_set);
        const double full_best_before = loss(best_net, held_set);
        double gen2_best = train_net(net, best_net, epochs, seed + 2, std::min(full_start, full_best_before));
        best = std::min(gen2_best, full_best_before);
        net = best_net;
        if (!NNUE::save_weights(out)) {
            std::printf("could not write %s\n", out.c_str());
            return 1;
        }
        std::printf("RESULT games %d positions %zu start %.5f best %.5f %s\n", games_done, train_set.size(), full_start, best,
                    best < full_start ? "network improved on unseen games" : "NO GAIN: saved an all-zero network");
        return train_set.size() >= 512 ? 0 : 1;
    }

    if (!NNUE::save_weights(out)) {
        std::printf("could not write %s\n", out.c_str());
        return 1;
    }
    std::printf("RESULT games %d positions %zu start %.5f best %.5f %s\n", games_done, train_set.size(), start, best,
                best < start ? "network improved on unseen games" : "NO GAIN: saved an all-zero network");
    return train_set.size() >= 512 ? 0 : 1;
}
