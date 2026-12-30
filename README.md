# Tortoise Chess Engine (NNUE + Self-Play + Fair Match Harness)

Standalone C++17 UCI chess engine with a perspective-accumulator NNUE evaluator, self-play trainer, and a fair time-control match harness.

## Repository Visibility & Honest Benchmarking Note

* This repository is **public** (`mdmuntakim/tortoise`).
* **Honest Stockfish 19 caveat:** Stockfish 19 (NNUE + massive distributed RL/supervised training + SIMD/ASM search) is orders of magnitude stronger than a small CI-trained engine under identical time controls. No honest, unmodified, fair same-time-lapse UCI match on standard hardware can *guarantee* beating Stockfish 19; this repo provides the real engine, self-play trainer, and reproducible match harness rather than faked results.

## Build

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

## Binaries

* `build/tortoise` — UCI engine (`uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`).
* `build/tortoise-train` — Self-play WDL trainer writing `weights/tortoise.nnue`.
* `build/tortoise-match` — Sanity & fair match harness (accepts `--stockfish <path> --games <n> --movetime <ms>`).

## Quick Example

```bash
./build/tortoise-train --iters 3 --games 8 --movetime 5 --out weights/tortoise.nnue
./build/tortoise-match --weights weights/tortoise.nnue --games 10 --movetime 100
```
