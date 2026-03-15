import numpy as np
import chess
import chess.engine
from pathlib import Path
import time
import sys
import multiprocessing as mp

ENGINE_PATH = Path(r"stockfish\stockfish-windows-x86-64-avx2.exe")


def decode_board_tensor(tensor):
    """
    Convert a board tensor back to a chess.Board object.
    
    Args:
        tensor: (8, 8, 18) numpy array
        
    Returns:
        chess.Board object
    """
    board = chess.Board(fen=None)  # Empty board
    board.clear()
    
    # Piece mapping
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, 
                   chess.ROOK, chess.QUEEN, chess.KING]
    
    # Restore pieces
    for row in range(8):
        for col in range(8):
            # White pieces (planes 0-5)
            for plane_idx, piece_type in enumerate(piece_types):
                if tensor[row, col, plane_idx] == 1:
                    rank = 7 - row  # row 0 = rank 8
                    file = col      # col 0 = file a
                    square = chess.square(file, rank)
                    board.set_piece_at(square, chess.Piece(piece_type, chess.WHITE))
            
            # Black pieces (planes 6-11)
            for plane_idx, piece_type in enumerate(piece_types):
                if tensor[row, col, 6 + plane_idx] == 1:
                    rank = 7 - row
                    file = col
                    square = chess.square(file, rank)
                    board.set_piece_at(square, chess.Piece(piece_type, chess.BLACK))
    
    # Restore castling rights
    castling_fen = ""
    if tensor[0, 0, 12] == 1:  # White kingside
        castling_fen += "K"
    if tensor[0, 0, 13] == 1:  # White queenside
        castling_fen += "Q"
    if tensor[0, 0, 14] == 1:  # Black kingside
        castling_fen += "k"
    if tensor[0, 0, 15] == 1:  # Black queenside
        castling_fen += "q"
    if not castling_fen:
        castling_fen = "-"
    
    board.set_castling_fen(castling_fen)
    
    # Restore en passant square
    ep_square = None
    for row in range(8):
        for col in range(8):
            if tensor[row, col, 16] == 1:
                rank = 7 - row
                file = col
                ep_square = chess.square(file, rank)
                break
        if ep_square:
            break
    
    board.ep_square = ep_square
    
    # Restore turn (plane 17: 1=white, 0=black)
    board.turn = chess.WHITE if tensor[0, 0, 17] == 1 else chess.BLACK
    
    return board


def get_stockfish_evaluation(board, engine, depth=15):
    """
    Get Stockfish evaluation for a position.
    
    Returns:
        float: Value between -1 and 1 (positive = white advantage)
    """
    try:
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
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


def evaluate_batch(args):
    """
    Worker function to evaluate a batch of positions in parallel.
    
    Args:
        args: (board_tensors, stockfish_path, depth)
        
    Returns:
        List of values
    """
    board_tensors, stockfish_path, depth = args
    
    # Each worker gets its own Stockfish instance
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    
    values = []
    for board_tensor in board_tensors:
        board = decode_board_tensor(board_tensor)
        value = get_stockfish_evaluation(board, engine, depth)
        values.append(value)
    
    engine.quit()
    return values


def process_shard(shard_path, stockfish_path, output_dir, depth=15, num_workers=None, batch_size=100):
    """
    Process a single shard: load it, add evaluations (parallelized), save to output_dir.
    
    Args:
        num_workers: Number of parallel workers (defaults to CPU count)
        batch_size: Number of positions per batch for each worker
        
    Returns:
        Number of positions processed
    """
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    shard_name = shard_path.name
    print(f"  Processing {shard_name} with {num_workers} workers...", end=" ", flush=True)
    
    start_time = time.time()
    
    # Load existing shard
    data = np.load(shard_path)
    boards = data['boards']
    moves = data['moves']
    
    n_positions = len(boards)
    
    # Split boards into batches for parallel processing
    batches = []
    for i in range(0, n_positions, batch_size):
        batch = boards[i:i+batch_size]
        batches.append((batch, stockfish_path, depth))
    
    # Process batches in parallel
    values = []
    with mp.Pool(processes=num_workers) as pool:
        batch_count = 0
        for batch_values in pool.imap(evaluate_batch, batches):
            values.extend(batch_values)
            batch_count += 1
            
            # Progress indicator
            if batch_count % 10 == 0:
                positions_done = len(values)
                print(f"{positions_done}/{n_positions}", end="...", flush=True)
    
    values = np.array(values, dtype=np.float32)
    
    # Save new shard with values
    output_path = output_dir / shard_name
    np.savez_compressed(
        output_path,
        boards=boards,
        moves=moves,
        values=values
    )
    
    elapsed = time.time() - start_time
    rate = n_positions / elapsed
    
    print(f" Done! ({elapsed:.1f}s, {rate:.0f} pos/s)")
    
    return n_positions


def add_evaluations_to_shards(input_dir, output_dir, stockfish_path, depth=15, num_workers=None):
    """
    Process all shards in input_dir and save versions with evaluations to output_dir.
    
    Args:
        input_dir: Directory containing existing shards (without values)
        output_dir: Directory to save new shards (with values)
        stockfish_path: Path to Stockfish executable
        depth: Stockfish search depth
        num_workers: Number of parallel workers (defaults to CPU count)
    """
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all shard files
    train_shards = sorted(input_path.glob("train_games_shard_*.npz"))
    val_shards = sorted(input_path.glob("val_games_shard_*.npz"))
    all_shards = train_shards + val_shards
    
    if not all_shards:
        print(f"No shard files found in {input_path}")
        return
    
    print(f"Found {len(train_shards)} training shards and {len(val_shards)} validation shards")
    print(f"Output directory: {output_path}")
    print(f"Using {num_workers} parallel workers")
    print(f"Stockfish depth: {depth}")
    print("="*60)
    
    start_time = time.time()
    total_positions = 0
    
    # Process each shard (each shard uses parallel workers internally)
    for i, shard_path in enumerate(all_shards, 1):
        print(f"[{i}/{len(all_shards)}]", end=" ")
        n_pos = process_shard(shard_path, stockfish_path, output_path, depth, num_workers)
        total_positions += n_pos
    
    # Summary
    total_time = time.time() - start_time
    avg_rate = total_positions / total_time
    
    print("="*60)
    print(f"COMPLETED!")
    print(f"Processed {len(all_shards)} shards with {total_positions} total positions")
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    print(f"Average rate: {avg_rate:.0f} positions/second")
    print(f"Output saved to: {output_path}")
    print("="*60)


if __name__ == "__main__":
    # Configuration
    input_dir = Path("Model/Data")
    output_dir = Path("Model/Data_with_evals")
    stockfish_path = str(ENGINE_PATH)
    
    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}")
        sys.exit(1)
    
    if not ENGINE_PATH.exists():
        print(f"Stockfish executable not found: {ENGINE_PATH}")
        sys.exit(1)
    
    print("="*60)
    print("Adding Stockfish evaluations to existing shards")
    print("="*60)
    
    add_evaluations_to_shards(
        input_dir=input_dir,
        output_dir=output_dir,
        stockfish_path=stockfish_path,
        depth=15,
        num_workers=None
    )