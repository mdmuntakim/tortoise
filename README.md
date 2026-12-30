# Tortoise

Standalone C++17 chess engine with its own evaluation, plus an optional small network trained only on its own self-play games.

## Start training

Upload `tortoise-src.zip` to the root of this repository (**Add file > Upload files > Commit**). The `train` workflow starts by itself. It can also be run from the Actions tab.

## What the workflow does

1. Builds and tests the engine.
2. Plays self-play games on 10 runners.
3. Trains the network, keeping it only if it beats the handcrafted evaluation on held-out games.
4. Plays 600 games, network against current engine, and accepts it only above 53%.
5. Plays full-strength Stockfish 19 at equal resources. Stockfish is downloaded for testing only and never used for training.

Results are in each run's summary and artifacts.
