import numpy as np
import chess
import tensorflow as tf
from pathlib import Path
import keras

def square_index_to_rc(sq: int):
    """Convert python-chess square index to row, col."""
    file_ = sq % 8 
    rank_ = sq // 8
    row = 7 - rank_
    col = file_
    return row, col

def rc_to_square_index(row: int, col: int) -> int:
    """Convert row, col to python-chess square index."""
    file_ = col
    rank_ = 7 - row
    return rank_ * 8 + file_

def encode_board(board):
    """Encode a chess board as (8, 8, 18) tensor."""
    tensor = np.zeros((8, 8, 18), dtype=np.float32)

    for square, piece in board.piece_map().items():
        row, col = square_index_to_rc(square)
        pt = piece.piece_type
        plane = (pt - 1) if piece.color == chess.WHITE else (6 + (pt - 1))
        tensor[row, col, plane] = 1.0

    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[:,:,12] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[:,:,13] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[:,:,14] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[:,:,15] = 1.0

    if board.ep_square is not None:
        row, col = square_index_to_rc(board.ep_square)
        tensor[row, col, 16] = 1.0

    if board.turn == chess.WHITE:
        tensor[:,:, 17] = 1.0

    return tensor


# Move encoding (simplified - copy full functions from data_gen.py if needed)
QUEEN_DIRECTIONS = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]
KNIGHT_MOVES = [(-2,-1), (-2,1), (-1,-2), (-1,2), (1,-2), (1,2), (2,-1), (2,1)]
UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

def get_move_channel(from_row, from_col, to_row, to_col, promotion=None, is_white_turn=True):
    """Get move channel index (0-72)."""
    dr = to_row - from_row
    dc = to_col - from_col
    
    # Underpromotions
    if promotion is not None and promotion != chess.QUEEN:
        promo_idx = UNDERPROMO_PIECES.index(promotion)
        if dc == 0:
            dir_idx = 0
        elif (is_white_turn and dc == -1) or (not is_white_turn and dc == 1):
            dir_idx = 1
        else:
            dir_idx = 2
        return 64 + promo_idx * 3 + dir_idx
    
    # Knight moves
    for i, (knr, knc) in enumerate(KNIGHT_MOVES):
        if dr == knr and dc == knc:
            return 56 + i
    
    # Queen-like moves
    for dir_idx, (dir_r, dir_c) in enumerate(QUEEN_DIRECTIONS):
        if dir_r == 0 and dir_c == 0:
            continue
        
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
            if abs(dr) != abs(dc):
                continue
            if (dr > 0) != (dir_r > 0) or (dc > 0) != (dir_c > 0):
                continue
            distance = abs(dr)
        
        if 1 <= distance <= 7:
            return dir_idx * 7 + (distance - 1)
    
    return -1

def encode_move(board, move):
    """Encode move to action index (0-4671)."""
    from_sq = move.from_square
    to_sq = move.to_square
    promotion = move.promotion
    
    from_row, from_col = square_index_to_rc(from_sq)
    to_row, to_col = square_index_to_rc(to_sq)
    
    channel = get_move_channel(from_row, from_col, to_row, to_col,
                                promotion, board.turn == chess.WHITE)
    
    if channel == -1:
        raise ValueError(f"Cannot encode move {move.uci()}")
    
    from_idx = from_row * 8 + from_col
    return from_idx * 73 + channel


class ChessEngine:
    """Wrapper for chess model inference."""
    
    def __init__(self, model_path, verbose=False):
        """
        Load the trained model.
        
        Args:
            model_path: Path to .keras model file or SavedModel directory
        """
        self.verbose = verbose
        model_path = Path(model_path)

        if self.verbose:
            print(f"Loading model from {model_path}...")

        if model_path.is_dir():
            # SavedModel folder: contains saved_model.pb and variables/
            self.model = keras.layers.TFSMLayer(str(model_path), call_endpoint="serve")

            @tf.function
            def _infer(x):
                out = self.model(x)
                # Normalize output into (policy, value)
                if isinstance(out, dict):
                    return out["policy"], out["value"]
                # Some exports return a tuple/list
                return out

        else:
            # Regular Keras model file (.keras)
            self.model = tf.keras.models.load_model(model_path, compile=False)

            @tf.function
            def _infer(x):
                return self.model(x, training=False)

        self._infer = _infer

        if self.verbose:
            print("Model loaded successfully!")
    
    def predict(self, board):
        """
        Get model prediction for a board position.
        
        Args:
            board: chess.Board object
            
        Returns:
            (policy, value)
            
            policy: numpy array of shape (4672,) with move probabilities
            value: float between -1 and 1 (white advantage)
        """
        # Encode board
        board_tensor = encode_board(board)
        
        # Add batch dimension: (8,8,18) -> (1,8,8,18)
        board_batch = np.expand_dims(board_tensor, axis=0)
        
        # Run inference
        policy_tf, value_tf = self._infer(tf.convert_to_tensor(board_batch))
        policy = policy_tf[0].numpy()
        value = float(value_tf[0, 0].numpy())

        return policy, value
        
    def get_best_move(self, board, return_prob=False):
        """
        Get the best legal move according to the model.
        
        Args:
            board: chess.Board object
            
        Returns:
            chess.Move object (best legal move)
        """
        # Get predictions
        policy, value = self.predict(board)
        if self.verbose:
            print(f"Predicted value: {value:.3f} (white advantage)")
        
        best_move = None
        best_prob = -1.0
        # Get legal moves
        for move in board.legal_moves:
            move_idx = encode_move(board, move)
            prob = policy[move_idx]
            if prob > best_prob:
                best_prob = prob
                best_move = move
        
        if best_move is None:
            best_move = next(iter(board.legal_moves))
            best_prob = 0.0

        if self.verbose:
            print(f"Best move: {best_move.uci()} (confidence: {best_prob*100:.1f}%)")
        
        if return_prob:
            return best_move, best_prob
        else:
            return best_move
    
    def get_top_moves(self, board, k=5):
        """
        Get top K legal moves with their probabilities.
        
        Args:
            board: chess.Board object
            k: Number of top moves to return
            
        Returns:
            List of (move, probability) tuples
        """
        policy, value = self.predict(board)
        
        legal_moves = list(board.legal_moves)
        
        move_probs = []
        for move in legal_moves:
            try:
                move_idx = encode_move(board, move)
                prob = policy[move_idx]
                move_probs.append((move, prob))
            except ValueError:
                continue
        
        move_probs.sort(key=lambda x: x[1], reverse=True)
        
        return move_probs[:k]


# Example usage
if __name__ == "__main__":
    # Load model
    model_path = "Model/Models/chess_model_best.keras"
    engine = ChessEngine(model_path, verbose=False)
    
    # Create a board position
    board = chess.Board(fen='r3kr2/pp1qn3/2pp1bp1/6Bp/2P1Pp1P/1PNP1P2/P5K1/R2QR3 w q - 2 22')
    
    # Get best move
    print(f"\nPosition: {board.fen()}")
    best_move = engine.get_best_move(board)
    
    # Get top 5 moves
    print("\nTop 5 moves:")
    top_moves = engine.get_top_moves(board, k=5)
    for i, (move, prob) in enumerate(top_moves, 1):
        print(f"{i}. {move.uci()}: {prob*100:.1f}%")
    
    # Play the move
    board.push(best_move)
    print(f"\nAfter {best_move.uci()}:")
    print(board)
    
    # Get opponent's response
    response = engine.get_best_move(board)
    print(f"\nOpponent plays: {response.uci()}")