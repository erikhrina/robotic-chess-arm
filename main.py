import sys

from pathlib import Path
import time
from collections import deque, Counter

import numpy as np
import chess
import chess.engine

from libs import movements
from xarm.wrapper import XArmAPI
from libs import depth_camera
#from libs import dictionary


ENGINE_PATH = Path(r"stockfish\stockfish-windows-x86-64-avx2.exe")
THINK_TIME = 0.3

white_occupancy = {
    "left": {
        "R1": False,
        "N1": False,
        "B1": False,
        "K1": False,
        "Q1": False,
        "B2": False,
        "N2": False,
        "R2": False,
    },
    "right": {
        "P1": False,
        "P2": False,
        "P3": False,
        "P4": False,
        "P5": False,
        "P6": False,
        "P7": False,
        "P8": False,
    }
}

black_occupancy = {
    "left": {
        "P1": False,
        "P2": False,
        "P3": False,
        "P4": False,
        "P5": False,
        "P6": False,
        "P7": False,
        "P8": False,
    },
    "right": {
        "R1": False,
        "N1": False,
        "B1": False,
        "K1": False,
        "Q1": False,
        "B2": False,
        "N2": False,
        "R2": False,
    }
}

def choose_capture_space(column: dict, piece: str, is_promotion=False):
    if is_promotion:
        for key, occupied in reversed(column.items()):
            if key.startswith(piece) and not occupied:
                return key
        return None
    else:
        for key, occupied in column.items():
            if key.startswith(piece) and not occupied:
                return key
        return None

def print_board(board):
    print(board)
    print("FEN:", board.fen())
    print()

def board_to_occupancy(board: chess.Board) -> np.ndarray:
    """
    Binary 8x8 occupancy from python-chess board.
    1 = any piece, 0 = empty.
    Row 0 = rank 8 (top), col 0 = file 'a' (left).
    """
    occ = np.zeros((8, 8), dtype=np.uint8)
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p is not None:
            r, c = square_index_to_rc(sq)
            occ[r, c] = 1
    return occ

def square_index_to_rc(sq: int):
    """
    python-chess: a1=0 .. h8=63
    Our grid: row 0 = rank 8 (top), col 0 = file 'a'
    """
    file_ = sq % 8 
    rank_ = sq // 8
    row = 7 - rank_
    col = file_
    return row, col

def rc_to_square_index(row: int, col: int) -> int:
    """
    Inverse of square_index_to_rc.
    row 0 -> rank 8, row 7 -> rank 1
    """
    file_ = col
    rank_ = 7 - row
    return rank_ * 8 + file_

def coords_to_square_name(row: int, col: int) -> str:
    files = "abcdefgh"
    ranks = "87654321"
    return files[col] + ranks[row]

def number_of_differences(occ1, occ2):
    if occ1.shape != (8,8) or occ2.shape != (8,8):
        raise ValueError("Both inputs must be (8,8) arrays.")
    return int(np.sum(occ1 != occ2))

def most_common_frame(frames: deque):
    """Return (most_common_8x8_array, frequency_fraction) over the history buffer."""
    if not frames:
        return None, 0.0
    flat = ["".join(map(str, f.flatten())) for f in frames]
    s, cnt = Counter(flat).most_common(1)[0]
    freq = cnt / len(frames)
    arr = np.array(list(map(int, s)), dtype=np.uint8).reshape(8, 8)
    return arr, freq

def detect_simple_move(ref: np.ndarray, cur: np.ndarray):
    """
    Exactly two changed squares: one 1->0 (from), one 0->1 (to).
    Returns (from_row,from_col, to_row,to_col) or None.
    """
    diff = ref != cur
    changed = np.argwhere(diff)
    if len(changed) != 2:
        return None
    (r1, c1), (r2, c2) = changed
    # case A
    if ref[r1, c1] == 1 and cur[r1, c1] == 0 and ref[r2, c2] == 0 and cur[r2, c2] == 1:
        return (r1, c1, r2, c2)
    # case B
    if ref[r2, c2] == 1 and cur[r2, c2] == 0 and ref[r1, c1] == 0 and cur[r1, c1] == 1:
        return (r2, c2, r1, c1)
    return None

def find_from_square_if_single_change(ref: np.ndarray, cur: np.ndarray):
    """
    Ambiguous capture path for binary occupancy:
    Return (row,col) that changed 1->0 if there is exactly ONE changed cell and it is 1->0.
    Else return None.
    """
    diff = ref != cur
    changed = np.argwhere(diff)
    if len(changed) != 1:
        return None
    r, c = changed[0]
    if ref[r, c] == 1 and cur[r, c] == 0:
        return (r, c)
    return None

def wait_for_stable_frame(cam: depth_camera.ChessBoardDepth, history: deque, interval_s=0.3, stable_fraction=0.80):
    """
    Fill/advance the history buffer until a stable frame (>= stable_fraction) is found.
    Returns (stable_frame, agreement_fraction).
    """
    while True:
        occ = cam.get_occupancy(threshold=0.15)
        history.append(occ)
        if len(history) < history.maxlen:
            time.sleep(interval_s)
            continue
        stable, frac = most_common_frame(history)
        if frac >= stable_fraction:
            return stable, frac
        # not stable yet
        time.sleep(interval_s)

def detect_castling_move(ref: np.ndarray, cur: np.ndarray, board: chess.Board):
    """
    Detects human castling from occupancy change pattern.
    Returns a python-chess Move if pattern matches AND it's legal; else None.

    For binary occupancy, castling flips 4 squares:
      - Kingside (white):  e1,h1 -> 0 ; f1,g1 -> 1   (uci: e1g1)
      - Queenside (white): e1,a1 -> 0 ; c1,d1 -> 1   (uci: e1c1)
      - Kingside (black):  e8,h8 -> 0 ; f8,g8 -> 1   (uci: e8g8)
      - Queenside (black): e8,a8 -> 0 ; c8,d8 -> 1   (uci: e8c8)
    """
    changed = np.argwhere(ref != cur)
    if len(changed) != 4:
        return None

    changed_set = {(int(r), int(c)) for r, c in changed}

    def rc(sq):
        return square_index_to_rc(sq)

    w_e1, w_f1, w_g1, w_h1, w_c1, w_d1, w_a1 = map(rc, [chess.E1, chess.F1, chess.G1, chess.H1, chess.C1, chess.D1, chess.A1])
    b_e8, b_f8, b_g8, b_h8, b_c8, b_d8, b_a8 = map(rc, [chess.E8, chess.F8, chess.G8, chess.H8, chess.C8, chess.D8, chess.A8])

    patterns = [
        ("e1g1", {w_e1, w_h1, w_f1, w_g1}),  # white kingside
        ("e1c1", {w_e1, w_a1, w_c1, w_d1}),  # white queenside
        ("e8g8", {b_e8, b_h8, b_f8, b_g8}),  # black kingside
        ("e8c8", {b_e8, b_a8, b_c8, b_d8}),  # black queenside
    ]

    for uci, expected_set in patterns:
        if changed_set == expected_set:
            move = chess.Move.from_uci(uci)
            if move in board.legal_moves:
                fr = rc(move.from_square)
                to = rc(move.to_square)
                if uci in ("e1g1", "e8g8"):
                    rook_from = rc(chess.H1 if uci == "e1g1" else chess.H8)
                    rook_to   = rc(chess.F1 if uci == "e1g1" else chess.F8)
                else:
                    rook_from = rc(chess.A1 if uci == "e1c1" else chess.A8)
                    rook_to   = rc(chess.D1 if uci == "e1c1" else chess.D8)

                ok = (
                    ref[fr] == 1 and cur[fr] == 0 and # king source emptied
                    ref[rook_from] == 1 and cur[rook_from] == 0 and # rook source emptied
                    ref[to] == 0 and cur[to] == 1 and # king destination filled
                    ref[rook_to] == 0 and cur[rook_to] == 1 # rook destination filled
                )
                if ok:
                    return move

    return None

def detect_human_move(board: chess.Board,
                      cam: depth_camera.ChessBoardDepth,
                      previous_stable: np.ndarray,
                      history: deque,
                      max_attempt_seconds=30.0,
                      interval_s=0.3,
                      stable_fraction=0.80):
    """
    Blocks until a human move is detected (or timeout).
    Returns (uci_move_str, new_previous_stable) or (None, previous_stable) on timeout.
    Prints the exact illegal move it *thinks* you made (UCI) when a candidate is rejected.
    """
    def rc_to_sqname(r, c):
        files = "abcdefgh"; ranks = "87654321"
        return f"{files[c]}{ranks[r]}"

    def list_sq_changes(a, b):
        diffs = []
        for r in range(8):
            for c in range(8):
                if a[r, c] != b[r, c]:
                    diffs.append(rc_to_sqname(r, c))
        return diffs

    t0 = time.time()
    while time.time() - t0 < max_attempt_seconds:
        # Wait for a stable frame
        stable_frame, frac = wait_for_stable_frame(cam, history, interval_s, stable_fraction)
        changes = number_of_differences(previous_stable, stable_frame)

        if changes == 0:
            # Same board - keep waiting
            history.clear()
            continue

        # Simple move (two squares change: src 1->0, dst 0->1)
        if changes == 2:
            mv = detect_simple_move(previous_stable, stable_frame)
            if mv is None:
                diffs = list_sq_changes(previous_stable, stable_frame)
                print(f"Illegal move (2 changes): could not extract src/dst from diffs={diffs}")
                movements.shake_head()
                history.clear()
                continue

            fr, fc, tr, tc = mv
            from_sq = rc_to_square_index(fr, fc)
            to_sq   = rc_to_square_index(tr, tc)
            move_obj = chess.Move(from_sq, to_sq)
            uci_try = move_obj.uci()

            if move_obj in board.legal_moves:
                history.clear()
                return uci_try, stable_frame.copy()
            else:
                print(f"Illegal move (2 changes): tried {uci_try} -> not in legal moves")
                # Show some context: legal moves from the same 'from' square
                same_from = [m.uci() for m in board.legal_moves if m.from_square == from_sq]
                if same_from:
                    print(f"  Legal from {rc_to_sqname(fr,fc)}: {', '.join(same_from)}")
                movements.shake_head()
                history.clear()
                continue

        # Capture (only one square changed because dst remained 1 before & after)
        if changes == 1:
            fr_fc = find_from_square_if_single_change(previous_stable, stable_frame)
            if fr_fc is None:
                diffs = list_sq_changes(previous_stable, stable_frame)
                print(f"Illegal move (1 change): couldn't find unique source in diffs={diffs}")
                movements.shake_head()
                history.clear()
                continue

            fr, fc = fr_fc
            from_sq = rc_to_square_index(fr, fc)

            legal_capture_targets = [m.to_square for m in board.legal_moves
                                     if m.from_square == from_sq and board.is_capture(m)]

            if not legal_capture_targets:
                print(f"Illegal move (1 change): no legal captures from {rc_to_sqname(fr,fc)}")
                same_from = [m.uci() for m in board.legal_moves if m.from_square == from_sq]
                if same_from:
                    print(f"  Legal (non-capture) from {rc_to_sqname(fr,fc)}: {', '.join(same_from)}")
                movements.shake_head()
                history.clear()
                continue

            candidate_cells = [square_index_to_rc(sq) for sq in legal_capture_targets]
            best_cell, best_score, _scores = cam.choose_least_orange(candidate_cells)

            if best_cell is None:
                print(f"Illegal move (1 change): could not choose target among {len(candidate_cells)} candidates "
                      f"from {rc_to_sqname(fr,fc)}")
                movements.shake_head()
                history.clear()
                continue

            tr, tc = best_cell
            to_sq = rc_to_square_index(tr, tc)
            move_obj = chess.Move(from_sq, to_sq)
            uci_try = move_obj.uci()

            if move_obj in board.legal_moves:
                history.clear()
                return uci_try, stable_frame.copy()
            else:
                legal_caps_uci = [chess.Move(from_sq, sq).uci() for sq in legal_capture_targets]
                print(f"Illegal move (1 change, capture guess): tried {uci_try} -> not in legal moves")
                print(f"  Legal capture targets from {rc_to_sqname(fr,fc)}: {', '.join(legal_caps_uci)}")
                movements.shake_head()
                history.clear()
                continue

        # Castling (four squares typically change due to rook + king movement)
        if changes == 4:
            move_obj = detect_castling_move(previous_stable, stable_frame, board)
            if move_obj is not None:
                history.clear()
                return move_obj.uci(), stable_frame.copy()
            else:
                diffs = list_sq_changes(previous_stable, stable_frame)
                # castles = [m.uci() for m in board.legal_moves if m.is_castling()]
                # print(f"Illegal move (4 changes): no castle matched. diffs={diffs}")
                # if castles:
                #     print(f"  Legal castling options: {', '.join(castles)}")
                movements.shake_head()
                history.clear()
                continue

        # Fallback: unknown pattern
        diffs = list_sq_changes(previous_stable, stable_frame)
        print(f"Illegal move (pattern {changes} changes): diffs={diffs}")
        movements.shake_head()
        history.clear()

    # timeout
    return None, previous_stable



def short_eval(engine, board, limit_seconds=0.08):
    try:
        info = engine.analyse(board, chess.engine.Limit(time=limit_seconds))
        score = info.get("score")
        if score is None:
            return None
        
        white_cp = score.white().score(mate_score=100000)
        black_cp = score.black().score(mate_score=100000)
        return white_cp, black_cp
    except Exception:
        return None

def main():
    movements.test_gripper()
    # gripper = input("Is gripper working? (y/n): ")
    # if gripper.lower() != 'y':
    #     print("Gripper is not working. Exiting.")
    #     return

    if not ENGINE_PATH.exists():
        print("Stockfish binary not found at:", ENGINE_PATH)
        sys.exit(1)

    cam = depth_camera.ChessBoardDepth()
    history = deque(maxlen=20)
    STABLE_FRAC = 0.80

    try:
        with chess.engine.SimpleEngine.popen_uci(str(ENGINE_PATH)) as engine:
            try:
                engine.configure({"Threads": 16, "Hash": 256})
            except Exception:
                pass

            print("Engine:", engine.id.get("name"), "by", engine.id.get("author"))

            board = chess.Board()
            print_board(board)

            previous_stable = board_to_occupancy(board)

            while not board.is_game_over():
                arm_move = ""
                arm_move_from = ""
                arm_move_to = ""
                move_piece = ""

                if board.turn == chess.WHITE:
                    print("Waiting for human move (camera)...")
                    uci, new_stable = detect_human_move(
                        board=board,
                        cam=cam,
                        previous_stable=previous_stable,
                        history=history,
                        max_attempt_seconds=120.0,
                        interval_s=0.15,
                        stable_fraction=STABLE_FRAC
                    )
                    if uci is None:
                        print("No human move detected (timeout).")
                        continue

                    move = chess.Move.from_uci(uci)
                    try:
                        san = board.san(move)
                    except Exception:
                        san = "<SAN_unavailable>"
                    print("You play:", move.uci(), "(", san, ")")
                    board.push(move)
                    print_board(board)
                    previous_stable = board_to_occupancy(board)
                    history.clear()

                else:
                    result = engine.play(board, chess.engine.Limit(time=0.3))
                    engine_move = result.move

                    try:
                        san = board.san(engine_move)
                    except Exception:
                        san = "<SAN_unavailable>"

                    arm_move = engine_move.uci()
                    arm_move_from = arm_move[:2]
                    arm_move_to = arm_move[2:]
                    move_piece = str(board.piece_at(engine_move.from_square)).upper()

                    captured = board.piece_at(engine_move.to_square)
                    captured_piece = str(captured).upper() if captured else "NONE"

                    if board.is_castling(engine_move):
                        movements.castling(arm_move_from, move_piece, arm_move_to)

                    elif board.is_en_passant(engine_move):
                        movements.en_passant(arm_move_from, move_piece, arm_move_to)

                    else:
                        if captured_piece != "NONE":
                            if captured_piece == "P":
                                slot_key = choose_capture_space(white_occupancy["right"], captured_piece, is_promotion=False)
                                white_occupancy["right"][slot_key] = True
                            else:
                                slot_key = choose_capture_space(white_occupancy["left"], captured_piece, is_promotion=False)
                                white_occupancy["left"][slot_key] = True
                            movements.remove_piece(arm_move_to, captured_piece, slot_key)
                        movements.pick_and_drop(arm_move_from, move_piece, arm_move_to)

                    print('From move: ', arm_move_from)
                    print('To move: ', arm_move_to)
                    print('Moved Piece: ', str(move_piece).upper())
                    print('Captured Piece: ', captured_piece)

                    print("Engine plays:", engine_move.uci(), "(", san, ")")

                    board.push(engine_move)
                    print_board(board)

                    if board.is_checkmate():
                        print("Checkmate!")
                    elif board.is_check():
                        print("Check!")

                    previous_stable = board_to_occupancy(board)
                    history.clear()

    except FileNotFoundError:
        print("Stockfish executable not found. Check path.")
    except chess.engine.EngineTerminatedError:
        print("Engine terminated unexpectedly.")
    except OSError as e:
        print("OS error launching engine:", e)
    except Exception as e:
        print("Unexpected error:", e)

if __name__ == "__main__":
    # main()
    movements.return_home()
    movements.test_gripper()
    movements.pick_and_drop(('e2'), 'P', ('e4'))

movements.arm.disconnect()