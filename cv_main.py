import sys
import cv2
from pathlib import Path
import time

import chess
import chess.engine

from libs import movements
from cv import change_detection
from calibration.camera_preview import *

ENGINE_PATH = Path(r"stockfish\stockfish-windows-x86-64-avx2.exe")
THINK_TIME = 0.3

def print_board(board):
    print(board)
    print("FEN:", board.fen())
    print()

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


def detect_human_move(board, cap, tracker, max_attempt_seconds=120.0):
    """
    Blocks until a human move is detected using vision-based change detection.
    Returns (uci_move_str, move_type) or (None, None) on timeout/error.
    """
    print("Waiting for human move...")
    t0 = time.time()

    while time.time() - t0 < max_attempt_seconds:
        # Wait for board to stabilize
        input("Make your move and press Enter...")
        new_image = capture_camera_image(cap)

        # Save old state
        old_state = tracker.current_state
        old_squares = tracker.squares

        # Detect move
        move_info = tracker.detect_move(new_image, threshold=3.0)

        if not move_info or move_info['type'] == 'no_move':
            continue

        # Handle different move types
        if move_info['type'] in ['standard_move', 'capture']:
            # Standard move or capture
            from_sq = rc_to_square_index(move_info['from_row'], move_info['from_col'])
            to_sq = rc_to_square_index(move_info['to_row'], move_info['to_col'])
            move = chess.Move(from_sq, to_sq)

            # Check if it's a legal move
            if move in board.legal_moves:
                return move.uci(), 'standard'
            
            # Check for promotion (if pawn reaches last rank)
            from_piece = board.piece_at(from_sq)
            if from_piece and from_piece.piece_type == chess.PAWN:
                # Try promotion to queen
                to_row = move_info['to_row']
                if to_row == 0 or to_row == 7:
                    move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
                    if move in board.legal_moves:
                        return move.uci(), 'promotion'
                    
            print(f"Illegal move detected: {move_info['from']} -> {move_info['to']}")
            print(f"Legal moves from {move_info['from']}: {[m.uci() for m in board.legal_moves if m.from_square == from_sq]}")
            movements.shake_head()
            # Reset to previous state
            tracker.current_state = old_state
            tracker.squares = old_squares
            continue

        elif move_info['type'] == 'move_uncertain':
            # Only one square detected - need more information
            print(f"Uncertain move detected: {move_info.get('message')}")
            
            # Try to infer the move from legal moves
            if 'from_row' in move_info:
                from_sq = rc_to_square_index(move_info['from_row'], move_info['from_col'])
                legal_from_here = [m for m in board.legal_moves if m.from_square == from_sq]
                
                if len(legal_from_here) == 1:
                    # Only one legal move from this square
                    return legal_from_here[0].uci(), 'standard_move'
                else:
                    print(f"Multiple possible moves from {move_info['from']}")
                    movements.shake_head()
                    continue
            else:
                print("Cannot determine move from single destination square")
                movements.shake_head()
                continue

        elif move_info['type'] == 'castling':
            # Detect castling pattern
            changed_positions = [sq['position'] for sq in move_info['changed_squares']]
            print(f"Castling detected: {changed_positions}")

            # Check which castling move is legal
            castling_moves = [m for m in board.legal_moves if board.is_castling(m)]

            if len(castling_moves) == 1:
                return castling_moves[0].uci(), 'castling'
            elif len(castling_moves) > 1:
                # Determine kingside vs queenside based on changed squares
                if any('g' in pos for pos in changed_positions):
                    # Kingside castling
                    for m in castling_moves:
                        if board.san(m) in ['O-O', '0-0']:
                            return m.uci(), 'castling'
                else:
                    # Queenside castling
                    for m in castling_moves:
                        if board.san(m) in ['O-O-O', '0-0-0']:
                            return m.uci(), 'castling'

            print("Invalid castling move")
            movements.shake_head()
            tracker.current_state = tracker.current_state
            continue

        elif move_info['type'] == 'en_passant':
            print("En passant detected")
            # Get legal en passant moves
            ep_moves = [m for m in board.legal_moves if board.is_en_passant(m)]

            if len(ep_moves) == 1:
                return ep_moves[0].uci(), 'en_passant'
            
            print("Could not verify en passant move")
            movements.shake_head()
            tracker.current_state = tracker.current_state
            continue

        elif move_info['type'] == 'error':
            print(f"Detection error: {move_info['message']}")
            movements.shake_head()
            time.sleep(1)
            continue

    # Timeout
    print("Move detection timeout")
    return None, None


def initialize_game(cap, calibration_file='cv/chess_calibration.pkl'):
    """
    Initialize the game:
    1. Calibrate with empty board (if needed)
    2. Set initial state with pieces
    """
    print("Game initialization")

    # Initialize tracker
    tracker = change_detection.ChessboardTracker(calibration_file)

    # Check if calibration exists
    print("STEP 1: Board Calibration")
    if tracker.squares is None:
        print("Please ensure the board is EMPTY and press Enter...")
        input()

        empty_board_image = capture_camera_image(cap)
        tracker.calibrate(empty_board_image)
        vis = change_detection.visualize_squares(empty_board_image, tracker.squares)
        cv2.imwrite('calibration.png', vis)
        print("Calibration complete!\n")
    else:
        print("Using existing calibration\n")

    # Set initial state
    print("STEP 2: Initial Setup")
    print("Please place all pieces in standard chess starting position")
    print("Press Enter when ready...")
    input()

    initial_image = capture_camera_image(cap)
    tracker.set_initial_state(initial_image)

    # Save initial state
    tracker.save_game_state('chess_game_state.pkl')

    print("\nInitialization Complete\n")
    return tracker

def main():
    # Test gripper
    movements.test_gripper()

    # Check Stockfish
    if not ENGINE_PATH.exists():
        print("Stockfish binary not found at:", ENGINE_PATH)
        sys.exit(1)

    # Initialize RealSense camera
    try:
        cap = initialize_realsense_camera()
    except Exception as e:
        print(f"Failed to initialize camera: {e}")
        sys.exit(1)

    try:
        # Initialize game (calibration + initial state)
        tracker = initialize_game(cap)

        # Initialize chess engine
        with chess.engine.SimpleEngine.popen_uci(str(ENGINE_PATH)) as engine:
            try:
                engine.configure({"Threads": 16, "Hash": 256})
            except Exception:
                pass

            print("Engine:", engine.id.get("name"), "by", engine.id.get("author"))

            # Initialize chess board
            board = chess.Board()
            print_board(board)

            move_number = 1

            # Game loop
            while not board.is_game_over():
                
                if board.turn == chess.WHITE:
                    # Human's turn (White)
                    print("Waiting for white to move...")

                    uci, move_type = detect_human_move(
                        board=board,
                        cap=cap,
                        tracker=tracker,
                        max_attempt_seconds=120.0,
                    )

                    if uci is None:
                        print("No move detected (timeout).")
                        continue

                    move = chess.Move.from_uci(uci)
                    try:
                        san = board.san(move)
                    except Exception:
                        san = "<SAN_unavailable>"

                    print(f"You played: {uci} ({san}) [{move_type}]")
                    board.push(move)
                    print_board(board)

                    # Save game state
                    tracker.save_game_state('chess_game_state.pkl')

                else:
                    # Robot's turn (Black)
                    print("Waiting for black to move...")

                    # Engine calculates move
                    result = engine.play(board, chess.engine.Limit(time=THINK_TIME))
                    engine_move = result.move

                    try:
                        san = board.san(engine_move)
                    except Exception:
                        san = "<SAN_unavailable>"

                    # Extract move information
                    uci = engine_move.uci()
                    move_from = uci[:2]
                    move_to = uci[2:4]
                    move_piece = str(board.piece_at(engine_move.from_square)).upper()

                    captured = board.piece_at(engine_move.to_square)
                    captured_piece = str(captured).upper() if captured else "NONE"

                    print(f"Robot plays: {uci} ({san})")
                    print(f"  From: {move_from}")
                    print(f"  To: {move_to}")
                    print(f"  Piece: {move_piece}")
                    print(f"  Captured: {captured_piece}")

                    # Execute physical move
                    if board.is_castling(engine_move):
                        movements.castling(move_from, move_piece, move_to)
                    elif board.is_en_passant(engine_move):
                        movements.en_passant(move_from, move_piece, move_to)
                    else:
                        if captured_piece != "NONE":
                            movements.remove_piece(move_to, captured_piece)
                        movements.pick_and_drop(move_from, move_piece, move_to)
                    


                    # Update board
                    board.push(engine_move)
                    print_board(board)

                    # Check game state
                    if board.is_checkmate():
                        print("\nCHECKMATE! Robot wins!")
                    elif board.is_check():
                        print("\nCHECK!")

                    # Update tracker with robot's move
                    time.sleep(2) # Give arm time to finish
                    new_image = capture_camera_image(cap)
                    tracker.detect_move(new_image, use_relative=True, debug=True)
                    tracker.save_game_state('chess_game_state.pkl')

                    move_number += 1
            
            # Game over
            print("\nGAME OVER\n")

            if board.is_checkmate():
                winner = "White" if board.turn == chess.BLACK else "Black"
                print(f"Checkmate! {winner} wins!")
            elif board.is_stalemate():
                print("Stalemate! Draw.")
            elif board.is_insufficient_material():
                print("Draw by insufficient material.")
            elif board.is_fifty_moves():
                print("Draw by fifty-move rule.")
            elif board.is_repetition():
                print("Draw by threefold repetition.")

    except KeyboardInterrupt:
        print("\n\nGame interrupted by user")
    except FileNotFoundError:
        print("Stockfish executable not found. Check path.")
    except chess.engine.EngineTerminatedError:
        print("Engine terminated unexpectedly.")
    except OSError as e:
        print("OS error launching engine:", e)
    except Exception as e:
        print("Unexpected error:", e)
    finally:
        # Cleanup
        cap.stop()
        movements.arm.disconnect()
        print("\nCleanup complete.")

if __name__ == "__main__":
    main()