import io
import numpy as np
import sys

from pathlib import Path
import time
from collections import deque, Counter

import chess
import chess.pgn
import chess.engine
import zstandard as zstd

from typing import Tuple, Optional, Generator

ENGINE_PATH = Path(r"stockfish\stockfish-windows-x86-64-avx2.exe")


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

def encode_board(board):
    tensor = np.zeros((8, 8, 18), dtype=np.float32)

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue

        row, col = square_index_to_rc(square)
        pt = piece.piece_type
        if piece.color == chess.WHITE:
            plane = pt - 1
        else:
            plane = 6 + (pt - 1)

        tensor[row, col, plane] = 1

    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[:,:,12] = 1
    
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[:,:,13] = 1

    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[:,:,14] = 1

    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[:,:,15] = 1 

    if board.ep_square is not None:
        row, col = square_index_to_rc(board.ep_square)
        tensor[row, col, 16] = 1

    if board.turn == chess.WHITE:
        tensor[:,:, 17] = 1  

    return tensor

# Alpha zero encoding 

# directions vectors for queen and knight style moves 
QUEEN_DIRECTIONS = [
    (-1,0),
    (-1,1),
    (0,1),
    (1,1),
    (1,0),
    (1,-1),
    (0,-1),
    (-1,-1)   
]

KNIGHT_MOVES = [
    (-2, -1), (-2, 1), 
    (-1, -2), (-1, 2), 
    (1, -2),  (1, 2),    
    (2, -1),  (2, 1), 
]

UNDERPROMO_PIECES = [chess.BISHOP, chess.ROOK, chess.KNIGHT]

UNDERPROMO_DIRECTIONS = [
    (0, ),
    (-1, ),
    (1, )
]

def get_move_channel(from_row: int, from_col: int, to_row: int, to_col: int,
                     promotion: Optional[int] = None, is_white_turn: bool = True) -> int:
    """
    Determine which of the 73 move channels a move belongs to.
    
    Channels 0-55: Queen-like sliding moves (8 directions × 7 distances)
    Channels 56-63: Knight moves (8 L-shapes)
    Channels 64-72: Underpromotions (3 pieces × 3 directions)
    
    Returns -1 if move cannot be encoded (shouldn't happen for legal moves).
    """
    dr = to_row - from_row
    dc = to_col - from_col
    
    # Handle underpromotions (not queen promotions - those use regular move encoding)
    if promotion is not None and promotion != chess.QUEEN:
        # Underpromotion
        promo_idx = UNDERPROMO_PIECES.index(promotion)  # 0=N, 1=B, 2=R
        
        # Determine direction: forward, capture-left, capture-right
        if dc == 0:
            dir_idx = 0  # forward
        elif (is_white_turn and dc == -1) or (not is_white_turn and dc == 1):
            dir_idx = 1  # capture left (from player's perspective)
        else:
            dir_idx = 2  # capture right
        
        return 64 + promo_idx * 3 + dir_idx
    
    # Check for knight moves
    for i, (knr, knc) in enumerate(KNIGHT_MOVES):
        if dr == knr and dc == knc:
            return 56 + i
    
    # Check for queen-like sliding moves
    for dir_idx, (dir_r, dir_c) in enumerate(QUEEN_DIRECTIONS):
        if dir_r == 0 and dir_c == 0:
            continue
            
        # Check if move is in this direction
        if dir_r == 0:
            if dr != 0:
                continue
            if (dc > 0) != (dir_c > 0):
                continue
            distance = abs(dc)
        elif dir_c == 0:
            if dc != 0:
                continue
            if (dr > 0) != (dir_r > 0):
                continue
            distance = abs(dr)
        else:
            # Diagonal
            if abs(dr) != abs(dc):
                continue
            if (dr > 0) != (dir_r > 0) or (dc > 0) != (dir_c > 0):
                continue
            distance = abs(dr)
        
        if 1 <= distance <= 7:
            # Channel = direction * 7 + (distance - 1)
            return dir_idx * 7 + (distance - 1)
    
    return -1  # Should not happen for legal moves

def encode_move(board: chess.Board, move: chess.Move) -> int:
    """
    Encode a chess move as an index in the 4672-dimensional action space.
    
    The action space is 8 × 8 × 73 = 4672:
    - 64 "from" squares
    - 73 move channels per square
    
    Returns: index in [0, 4671]
    """
    from_sq = move.from_square
    to_sq = move.to_square
    promotion = move.promotion
    
    from_row, from_col = square_index_to_rc(from_sq)
    to_row, to_col = square_index_to_rc(to_sq)
    
    # Get the move channel (0-72)
    channel = get_move_channel(from_row, from_col, to_row, to_col,
                                promotion, board.turn == chess.WHITE)
    
    if channel == -1:
        raise ValueError(f"Cannot encode move {move.uci()} from position {board.fen()}")
    
    # Final index: from_square * 73 + channel
    # from_square in our row,col system: from_row * 8 + from_col
    from_idx = from_row * 8 + from_col
    
    return from_idx * 73 + channel


def decode_move(board: chess.Board, action_idx: int) -> Optional[chess.Move]:
    """
    Decode an action index back to a chess move.
    
    Returns None if the decoded move is not legal in the given position.
    """
    from_idx = action_idx // 73
    channel = action_idx % 73
    
    from_row = from_idx // 8
    from_col = from_idx % 8
    from_sq = rc_to_square_index(from_row, from_col)
    
    is_white = board.turn == chess.WHITE
    
    if channel < 56:
        # Queen-like move
        dir_idx = channel // 7
        distance = (channel % 7) + 1
        
        dir_r, dir_c = QUEEN_DIRECTIONS[dir_idx]
        to_row = from_row + dir_r * distance
        to_col = from_col + dir_c * distance
        
        if not (0 <= to_row < 8 and 0 <= to_col < 8):
            return None
        
        to_sq = rc_to_square_index(to_row, to_col)
        
        # Check for pawn promotion (queen)
        piece = board.piece_at(from_sq)
        promotion = None
        if piece and piece.piece_type == chess.PAWN:
            if (is_white and to_row == 0) or (not is_white and to_row == 7):
                promotion = chess.QUEEN
        
        move = chess.Move(from_sq, to_sq, promotion=promotion)
        
    elif channel < 64:
        # Knight move
        knight_idx = channel - 56
        dr, dc = KNIGHT_MOVES[knight_idx]
        
        to_row = from_row + dr
        to_col = from_col + dc
        
        if not (0 <= to_row < 8 and 0 <= to_col < 8):
            return None
        
        to_sq = rc_to_square_index(to_row, to_col)
        move = chess.Move(from_sq, to_sq)
        
    else:
        # Underpromotion
        underpromo_idx = channel - 64
        promo_piece_idx = underpromo_idx // 3
        dir_idx = underpromo_idx % 3
        
        promo_piece = UNDERPROMO_PIECES[promo_piece_idx]
        
        # Direction for pawn
        if is_white:
            to_row = from_row - 1  # Moving up
        else:
            to_row = from_row + 1  # Moving down
        
        if dir_idx == 0:
            to_col = from_col  # Forward
        elif dir_idx == 1:
            to_col = from_col - 1 if is_white else from_col + 1  # Capture left
        else:
            to_col = from_col + 1 if is_white else from_col - 1  # Capture right
        
        if not (0 <= to_row < 8 and 0 <= to_col < 8):
            return None
        
        to_sq = rc_to_square_index(to_row, to_col)
        move = chess.Move(from_sq, to_sq, promotion=promo_piece)
    
    return move if move in board.legal_moves else None


def move_to_policy_index(board: chess.Board, move: chess.Move) -> int:
    """
    Convert a move to its policy index, handling board orientation.
    For black's turn, we flip the board perspective.
    """
    return encode_move(board, move)

# Integrating stockfish 

class StockfishEvaluator:
    """Wrapper for Stockfish engine to get best moves and evaluations."""
    
    def __init__(self, stockfish_path: str = "stockfish", depth: int = 15, 
                 time_limit: float = 0.1):
        """
        Initialize Stockfish engine.
        
        Args:
            stockfish_path: Path to Stockfish executable
            depth: Search depth (higher = stronger but slower)
            time_limit: Time limit per move in seconds
        """
        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        self.depth = depth
        self.time_limit = time_limit
    
    def get_best_move(self, board: chess.Board) -> chess.Move:
        """Get Stockfish's best move for the given position."""
        result = self.engine.play(
            board,
            chess.engine.Limit(depth=self.depth, time=self.time_limit)
        )
        return result.move
    
    def get_evaluation(self, board: chess.Board) -> float:
        """
        Get Stockfish evaluation for a position.
        
        Returns:
            float: Value between -1 and 1 (positive = white advantage)
        """
        try:
            info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
            score = info["score"].white()
            
            # Handle mate scores
            if score.is_mate():
                mate_in = score.mate()
                return 1.0 if mate_in > 0 else -1.0
            
            # Convert centipawns to value using tanh
            centipawns = score.score()
            value = np.tanh(centipawns / 400.0)
            
            return float(value)
        
        except Exception as e:
            print(f"Error evaluating position: {e}")
            return 0.0
    
    def close(self):
        """Close the engine."""
        self.engine.quit()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def iter_pgn_games_from_zst(path, *, encoding="utf-8", errors="replace"):
    """
    Yields chess.pgn.Game objects from a .pgn.zst file without fully decompressing to disk.
    """
    with open(path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding=encoding, errors=errors, newline="")
            while True:
                game = chess.pgn.read_game(text)
                if game is None:
                    break
                yield game

def game_to_uci(game):
    return " ".join(move.uci() for move in game.mainline_moves())

def iter_board(game):
    board = game.board()
    yield board.copy()
    for move in game.mainline_moves():
        board.push(move)
        yield board.copy()

def process_game_imitation(game): 
    board = game.board()

    for move in game.mainline_moves():
        board_tensor = encode_board(board) # encode current board state
        move_idx = encode_move(board, move)
        yield board_tensor, move_idx

        board.push(move)

def process_game_stockfish(game: chess.pgn.Game, 
                           evaluator: StockfishEvaluator) -> Generator[Tuple[np.ndarray, int, float], None, None]:
    """
    Process a game, using Stockfish to determine best moves and evaluations.
    Yields (board_tensor, best_move_index, value) tuples.
    """
    board = game.board()
    
    for move in game.mainline_moves():
        if board.is_game_over():
            break
            
        board_tensor = encode_board(board)  # Encode current board state
        best_move = evaluator.get_best_move(board)  # Get Stockfish's best move
        value = evaluator.get_evaluation(board)  # Get position evaluation
        move_idx = encode_move(board, best_move)  # Encode the best move
        
        yield board_tensor, move_idx, value
        # Apply the original game move (to continue the game)
        board.push(move)

def save_dataset(boards: np.array, moves: np.array, values: np.array, output_path: str):
    """Save dataset with boards, moves, and values."""
    np.savez_compressed(output_path, boards=boards, moves=moves, values=values)

def process_single_game_stockfish(args):
    """
    Worker function for parallel processing of a single game.
    Returns list of (board_tensor, move_idx, value) tuples.
    """
    uci_moves, stockfish_path, depth = args
    results = []
    
    try:
        # Reconstruct game from UCI moves
        game = chess.pgn.Game()
        node = game
        board = chess.Board()
        
        for uci_move in uci_moves.split():
            move = chess.Move.from_uci(uci_move)
            node = node.add_variation(move)
            board.push(move)
        
        with StockfishEvaluator(stockfish_path, depth=depth, time_limit=0.1) as evaluator:
            for board_tensor, move_idx, value in process_game_stockfish(game, evaluator):
                results.append((board_tensor, move_idx, value))
    except Exception as e:
        print(f"Error processing game: {e}")
    
    return results

def generate_stockfish_data_parallel(pgn_path: str, stockfish_path: str = "stockfish",
                                     depth: int = 15, max_games: int = None,
                                     max_positions: int = None, num_workers: int = None,
                                     output_dir: str = "../Data_with_evals", shard_size: int = 50000,
                                     batch_size: int = 5000, skip_games: int = 0) -> None:
    """
    Generate training data using Stockfish's best moves with parallel processing.
    Saves data in shards to avoid memory issues and protect against crashes.
    Streams games in batches rather than loading all at once.
    Now includes position evaluations.
    
    Args:
        num_workers: Number of parallel workers (defaults to CPU count)
        output_dir: Directory to save shards
        shard_size: Number of positions per shard file
        batch_size: Number of games to load and process at a time
        skip_games: Number of games to skip at start (for resuming)
    """
    import multiprocessing as mp
    
    start_time = time.time()
    
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Determine shard prefix from input filename
    pgn_name = Path(pgn_path).stem.replace('.pgn', '')
    
    # Check for existing shards and auto-resume
    existing_shards = sorted(output_path.glob(f"{pgn_name}_shard_*.npz"))
    if existing_shards:
        # Extract shard numbers
        shard_numbers = [int(s.stem.split('_')[-1]) for s in existing_shards]
        shard_idx = max(shard_numbers) + 1
        
        # Count existing positions
        existing_positions = 0
        for shard_file in existing_shards:
            data = np.load(shard_file)
            existing_positions += len(data['boards'])
        
        print(f"Found {len(existing_shards)} existing shards with {existing_positions} positions")
        print(f"Resuming from shard {shard_idx}")
    else:
        shard_idx = 0
        existing_positions = 0
    
    print(f"Using {num_workers} parallel workers")
    print(f"Processing games in batches of {batch_size}")
    print(f"Saving shards of {shard_size} positions to {output_dir}")
    if skip_games > 0:
        print(f"Skipping first {skip_games} games")
    
    boards = []
    moves = []
    values = []
    
    n_positions = 0
    n_games_processed = 0
    n_games_skipped = 0
    last_update_time = time.time()
    
    print("Starting processing...")
    
    with mp.Pool(processes=num_workers) as pool:
        game_batch = []
        game_iterator = iter_pgn_games_from_zst(pgn_path)
        
        # Skip games if resuming
        if skip_games > 0:
            print(f"Skipping {skip_games} games...")
            for _ in range(skip_games):
                try:
                    next(game_iterator)
                    n_games_skipped += 1
                    if n_games_skipped % 1000 == 0:
                        print(f"  Skipped {n_games_skipped}/{skip_games} games...")
                except StopIteration:
                    print(f"  Reached end of file after skipping {n_games_skipped} games")
                    break
        
        while True:
            # Load a batch of games
            try:
                for _ in range(batch_size):
                    if max_games and n_games_processed >= max_games:
                        break
                    
                    game = next(game_iterator)
                    uci_string = game_to_uci(game)
                    if uci_string:  # Skip empty games
                        game_batch.append(uci_string)
                        
            except StopIteration:
                # No more games in file
                pass
            
            if not game_batch:
                # No more games to process
                break
            
            # Prepare arguments for this batch
            game_args = [(uci_string, stockfish_path, depth) for uci_string in game_batch]
            
            # Process this batch
            for i, game_results in enumerate(pool.imap_unordered(process_single_game_stockfish, game_args)):
                for board_tensor, move_idx, value in game_results:
                    boards.append(board_tensor)
                    moves.append(move_idx)
                    values.append(value)
                    n_positions += 1
                    
                    # Save shard when reaching shard_size
                    if len(boards) >= shard_size:
                        shard_file = output_path / f"{pgn_name}_shard_{shard_idx:04d}.npz"
                        save_dataset(np.array(boards), np.array(moves), np.array(values, dtype=np.float32), str(shard_file))
                        
                        elapsed = time.time() - start_time
                        rate = n_positions / elapsed if elapsed > 0 else 0
                        total_pos = existing_positions + n_positions
                        print(f"  Saved shard {shard_idx}: {len(boards)} positions to {shard_file.name} | "
                              f"Total: {total_pos} pos | Time: {elapsed/60:.1f}m | Rate: {rate:.0f} pos/s")
                        
                        boards = []
                        moves = []
                        values = []
                        shard_idx += 1
                    
                    if max_positions and n_positions >= max_positions:
                        pool.terminate()
                        break
                
                n_games_processed += 1
                
                # Update every 100 games or every 10 seconds
                current_time = time.time()
                if n_games_processed % 100 == 0 or (current_time - last_update_time) > 10:
                    elapsed = current_time - start_time
                    game_rate = n_games_processed / elapsed if elapsed > 0 else 0
                    pos_rate = n_positions / elapsed if elapsed > 0 else 0
                    total_pos = existing_positions + n_positions
                    print(f"Processed {n_games_processed} games, {n_positions} new positions ({total_pos} total) | "
                          f"Time: {elapsed/60:.1f}m | {game_rate:.1f} games/s, {pos_rate:.0f} pos/s")
                    last_update_time = current_time
                
                if max_positions and n_positions >= max_positions:
                    break
            
            # Clear batch for next iteration
            game_batch = []
            
            # Check if we should stop
            if max_positions and n_positions >= max_positions:
                break
            if max_games and n_games_processed >= max_games:
                break
    
    # Save final shard if there's remaining data
    if len(boards) > 0:
        shard_file = output_path / f"{pgn_name}_shard_{shard_idx:04d}.npz"
        save_dataset(np.array(boards), np.array(moves), np.array(values, dtype=np.float32), str(shard_file))
        print(f"  Saved final shard {shard_idx}: {len(boards)} positions to {shard_file.name}")
    
    total_time = time.time() - start_time
    avg_game_rate = n_games_processed / total_time if total_time > 0 else 0
    avg_pos_rate = n_positions / total_time if total_time > 0 else 0
    final_total = existing_positions + n_positions
    
    print(f"\n{'='*60}")
    print(f"COMPLETED: {n_games_processed} new games, {n_positions} new positions")
    print(f"Total positions across all shards: {final_total}")
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    print(f"Average rate: {avg_game_rate:.1f} games/s, {avg_pos_rate:.0f} positions/s")
    print(f"Saved to {output_path}")
    print(f"{'='*60}\n")
    
    return None


if __name__ == "__main__":
    # Setup paths
    train_pgn = Path("Model/Dataset_creation/real_games_dataset/train_games.pgn.zst")
    val_pgn = Path("Model/Dataset_creation/real_games_dataset/val_games.pgn.zst")
    output_dir = Path("Model/Data_with_evals")
    stockfish_path = str(ENGINE_PATH)
    
    # Check if files exist
    if not train_pgn.exists():
        print(f"Training PGN not found: {train_pgn}")
        sys.exit(1)
    if not val_pgn.exists():
        print(f"Validation PGN not found: {val_pgn}")
        sys.exit(1)
    
    # Generate training data with Stockfish (parallelized, sharded, with evaluations)
    print("=" * 60)
    print("Generating TRAINING data with Stockfish + Evaluations")
    print("=" * 60)
    generate_stockfish_data_parallel(
        str(train_pgn),
        stockfish_path=stockfish_path,
        depth=15,
        max_games=None,
        max_positions=6500000,
        output_dir=str(output_dir),
        shard_size=50000,
        skip_games=7400 + 22300 + 22550 + 97000
    )
    
    # Generate validation data with Stockfish (parallelized, sharded, with evaluations)
    print("\n" + "=" * 60)
    print("Generating VALIDATION data with Stockfish + Evaluations")
    print("=" * 60)
    generate_stockfish_data_parallel(
        str(val_pgn),
        stockfish_path=stockfish_path,
        depth=15,
        max_games=None,
        max_positions=650000,
        output_dir=str(output_dir),
        shard_size=50000,
        skip_games=800 + 2250 + 2200 + 9700
    )
    
    print("\n" + "=" * 60)
    print("Dataset generation complete!")
    print(f"All shards saved to {output_dir}")
    print("=" * 60)