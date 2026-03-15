import io
import json
import os
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import chess
import chess.pgn
import chess.engine
import zstandard as zstd

ENGINE_PATH = Path("/usr/games/stockfish")
evaluation_games = Path("../data/evaluation_games.pgn.zst")

TARGET_PER_SIDE = 500
TARGET = TARGET_PER_SIDE * 2

DEPTH = 15
SKIP_PLIES = 20
VALUE_CUTOFF = 0.1

def iter_pgn_games_from_zst(path, *, encoding="utf-8", errors="replace"):
    with open(path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding=encoding, errors=errors, newline="")
            while True:
                game = chess.pgn.read_game(text)
                if game is None:
                    break
                yield game

def game_to_uci_moves(game: chess.pgn.Game):
    board = game.board()
    moves = []
    for mv in game.mainline_moves():
        moves.append(mv.uci())
        board.push(mv)
    return moves

def worker_loop(task_q: mp.Queue, out_q: mp.Queue, stop_evt: mp.Event, engine_path: str):
    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    try:
        try:
            engine.configure({"Threads": 1})
        except Exception:
            pass

        while not stop_evt.is_set():
            try:
                uci_moves = task_q.get(timeout=0.2)
            except Exception:
                continue

            if uci_moves is None:  # sentinel
                task_q.task_done()
                break

            board = chess.Board()
            found = None

            for ply, uci in enumerate(uci_moves):
                if stop_evt.is_set():
                    break

                mv = chess.Move.from_uci(uci)
                if mv not in board.legal_moves:
                    found = None
                    break
                board.push(mv)

                if ply < SKIP_PLIES:
                    continue

                info = engine.analyse(board, chess.engine.Limit(depth=DEPTH))
                score = info["score"].white()
                centipawns = score.score(mate_score=10000)
                value = float(np.tanh(centipawns / 400.0))

                if abs(value) <= VALUE_CUTOFF:
                    found = (board.fen(), value, ply)
                    break

            if found is not None:
                out_q.put(found)

            task_q.task_done()

    finally:
        try:
            engine.quit()
        except Exception:
            pass

def main():
    n_workers = max(1, os.cpu_count() or 1)

    ctx = mp.get_context("spawn")
    task_q = ctx.JoinableQueue(maxsize=n_workers * 4)
    out_q = ctx.Queue()
    stop_evt = ctx.Event()

    workers = [
        ctx.Process(
            target=worker_loop,
            args=(task_q, out_q, stop_evt, str(ENGINE_PATH)),
            daemon=True,
        )
        for _ in range(n_workers)
    ]
    for p in workers:
        p.start()

    seen = set()
    n_w = 0
    n_b = 0

    def done():
        return n_w >= TARGET_PER_SIDE and n_b >= TARGET_PER_SIDE

    with open("similar_positions.jsonl", "w") as f:
        try:
            game_iter = iter_pgn_games_from_zst(evaluation_games)

            while not done():
                # Drain available outputs first
                drained = False
                while True:
                    try:
                        fen, value, ply = out_q.get_nowait()
                    except Exception:
                        break

                    drained = True

                    if fen in seen:
                        continue
                    seen.add(fen)

                    turn = fen.split()[1]  # "w" or "b"

                    if turn == "w":
                        if n_w >= TARGET_PER_SIDE:
                            continue
                        n_w += 1
                    else:
                        if n_b >= TARGET_PER_SIDE:
                            continue
                        n_b += 1

                    rec = {"fen": fen, "value": value, "turn": turn, "ply": ply}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()

                    total = n_w + n_b
                    print(
                        f"{total}/{TARGET}  W:{n_w}/{TARGET_PER_SIDE}  B:{n_b}/{TARGET_PER_SIDE}  value={value:.3f}"
                    )

                    if done():
                        break

                if done():
                    break

                # Keep queue fed
                try:
                    game = next(game_iter)
                except StopIteration:
                    break

                uci_moves = game_to_uci_moves(game)

                while not stop_evt.is_set():
                    try:
                        task_q.put(uci_moves, timeout=0.2)
                        break
                    except Exception:
                        if not drained:
                            time.sleep(0.05)

        finally:
            stop_evt.set()

            for _ in workers:
                try:
                    task_q.put_nowait(None)
                except Exception:
                    pass

            for p in workers:
                p.join(timeout=2.0)
            for p in workers:
                if p.is_alive():
                    p.terminate()
            for p in workers:
                p.join(timeout=2.0)

    print(f"Saved {n_w + n_b} positions to similar_positions.jsonl (W={n_w}, B={n_b})")

if __name__ == "__main__":
    main()
