#!/usr/bin/env python3
"""Real UCI match with python-chess as referee. Paired random openings, equal time."""
import argparse
import random

import chess
import chess.engine
import chess.pgn


def start(path, options):
    engine = chess.engine.SimpleEngine.popen_uci(path)
    wanted = {"Hash": 64, "Threads": 1}
    wanted.update(dict(o.split("=", 1) for o in options))
    engine.configure({k: v for k, v in wanted.items() if k in engine.options})
    return engine


def opening(seed):
    rng = random.Random(seed)
    while True:
        board = chess.Board()
        for _ in range(6):
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            return board


p = argparse.ArgumentParser()
p.add_argument("--a", required=True)
p.add_argument("--b", required=True)
p.add_argument("--a-option", action="append", default=[])
p.add_argument("--b-option", action="append", default=[])
p.add_argument("--games", type=int, default=10)
p.add_argument("--movetime", type=int, default=100)
p.add_argument("--pgn", default="match.pgn")
args = p.parse_args()

a = start(args.a, args.a_option)
b = start(args.b, args.b_option)
wins = draws = losses = 0
with open(args.pgn, "w") as out:
    for g in range(args.games):
        board = opening(g // 2)
        a_white = g % 2 == 0
        token = object()  # makes python-chess send ucinewgame
        while not board.is_game_over(claim_draw=True) and board.ply() < 400:
            engine = a if (board.turn == chess.WHITE) == a_white else b
            result = engine.play(board, chess.engine.Limit(time=args.movetime / 1000), game=token)
            board.push(result.move)
        outcome = board.outcome(claim_draw=True)
        winner = outcome.winner if outcome else None
        if winner is None:
            draws += 1
        elif winner == (chess.WHITE if a_white else chess.BLACK):
            wins += 1
        else:
            losses += 1
        game = chess.pgn.Game.from_board(board)
        game.headers["White"] = args.a if a_white else args.b
        game.headers["Black"] = args.b if a_white else args.a
        game.headers["Result"] = outcome.result() if outcome else "1/2-1/2"
        print(game, file=out, end="\n\n", flush=True)
        print(f"game {g + 1}: {game.headers['Result']}  A: +{wins} ={draws} -{losses}", flush=True)
print(f"SCORE A: +{wins} ={draws} -{losses}")
a.quit()
b.quit()
