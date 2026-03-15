"""
MCTS engine with neural network evaluation
"""
from engine import ChessEngine
import chess_mcts
import chess


class MCTSChessEngine:
    """Chess engine using MCTS with neural network evaluation"""
    
    def __init__(self, model_path, verbose=False):
        """
        Initialize the MCTS engine with a trained model.
        
        Args:
            model_path: Path to the trained chess model
            verbose: Print debug information
        """
        self.model = ChessEngine(model_path, verbose=verbose)
        self.verbose = verbose
    
    def _evaluate_position(self, fen):
        """
        Evaluate a position using the neural network.
        
        Args:
            fen: FEN string
            
        Returns:
            (policy, value) tuple
            policy: numpy array of shape (4672,)
            value: float in [-1, 1]
        """
        board = chess.Board(fen)
        policy, value = self.model.predict(board)
        return (policy.tolist(), float(value))
    
    def _evaluate_positions_batch(self, fens):
        """
        Evaluate multiple positions using the neural network (batched).
        
        Args:
            fens: List of FEN strings
            
        Returns:
            Tuple of (policies, values)
            policies: List of policy dicts {move_uci: probability}
            values: List of values (floats in [-1, 1])
        """
        import numpy as np
        import chess_mcts
        from engine import encode_move
        
        # Encode all boards
        boards = [chess.Board(fen) for fen in fens]
        
        # Use Rust batch encoding
        batch_tensor = chess_mcts.encode_boards_batch(fens)
        
        # Run batched prediction
        import tensorflow as tf
        policy_batch, value_batch = self.model._infer(tf.convert_to_tensor(batch_tensor))
        
        # Extract policy probabilities for legal moves only
        policies_for_legal_moves = []
        for board, policy in zip(boards, policy_batch.numpy()):
            move_probs = {}
            total_prob = 0.0
            
            # Get probabilities for all legal moves
            for move in board.legal_moves:
                try:
                    move_idx = encode_move(board, move)
                    prob = float(policy[move_idx])
                    move_probs[move.uci()] = prob
                    total_prob += prob
                except (ValueError, IndexError):
                    # If move encoding fails, use small uniform probability
                    move_probs[move.uci()] = 0.01
                    total_prob += 0.01
            
            # Normalize to sum to 1
            if total_prob > 0:
                move_probs = {m: p/total_prob for m, p in move_probs.items()}
            
            policies_for_legal_moves.append(move_probs)
        
        # Extract values
        values = [float(v[0]) for v in value_batch.numpy()]
        
        return (policies_for_legal_moves, values)
    
    def get_best_move_mcts(self, board, iterations=1000, use_nn=False, batch_size=32, puct_c=1.5):
        """
        Get best move using MCTS with optional neural network evaluation.
        
        Args:
            board: chess.Board object
            iterations: Number of MCTS iterations
            use_nn: If True, use neural network for evaluation; if False, use random rollouts
            batch_size: Batch size for NN evaluation (only used if use_nn=True)
            puct_c: PUCT exploration constant (lower = more exploitation, higher = more exploration)
                    AlphaZero chess uses 1.0-2.5, default is 1.5
            
        Returns:
            chess.Move object
        """
        fen = board.fen()
        
        if use_nn:
            if batch_size > 1:
                move_uci = chess_mcts.mcts_search_batched(
                    fen, iterations, batch_size, self._evaluate_positions_batch, puct_c
                )
            else:
                move_uci = chess_mcts.mcts_search_with_nn(fen, iterations, self._evaluate_position)
        else:
            move_uci = chess_mcts.mcts_search(fen, iterations)
        
        return chess.Move.from_uci(move_uci)
    
    def get_best_move_nn(self, board):
        """
        Get best move using just the neural network (no MCTS).
        
        Args:
            board: chess.Board object
            
        Returns:
            chess.Move object
        """
        return self.model.get_best_move(board)
    
    def compare_methods(self, board, mcts_iterations=1000, batch_size=32):
        """
        Compare pure NN, MCTS with random rollouts, MCTS with NN, and batched MCTS with NN.
        
        Args:
            board: chess.Board object
            mcts_iterations: Number of MCTS iterations
            batch_size: Batch size for batched MCTS
            
        Returns:
            dict with results from all methods
        """
        import time
        
        # Pure NN
        start = time.time()
        nn_move = self.get_best_move_nn(board)
        nn_time = time.time() - start
        
        # MCTS with random rollouts
        start = time.time()
        mcts_random_move = self.get_best_move_mcts(board, mcts_iterations, use_nn=False)
        mcts_random_time = time.time() - start
        
        # MCTS with NN evaluation (sequential)
        start = time.time()
        mcts_nn_move = self.get_best_move_mcts(board, mcts_iterations, use_nn=True, batch_size=1)
        mcts_nn_time = time.time() - start
        
        # MCTS with NN evaluation (batched)
        start = time.time()
        mcts_batched_move = self.get_best_move_mcts(board, mcts_iterations, use_nn=True, batch_size=batch_size)
        mcts_batched_time = time.time() - start
        
        return {
            'nn_move': nn_move.uci(),
            'nn_time_ms': nn_time * 1000,
            'mcts_random_move': mcts_random_move.uci(),
            'mcts_random_time_ms': mcts_random_time * 1000,
            'mcts_nn_move': mcts_nn_move.uci(),
            'mcts_nn_time_ms': mcts_nn_time * 1000,
            'mcts_batched_move': mcts_batched_move.uci(),
            'mcts_batched_time_ms': mcts_batched_time * 1000,
            'batch_size': batch_size,
        }


# Test the engine
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test MCTS Chess Engine')
    parser.add_argument('--model', type=str, required=True, help='Path to model file')
    parser.add_argument('--fen', type=str, default=None, help='FEN position to analyze')
    parser.add_argument('--iterations', type=int, default=1000, help='MCTS iterations')
    
    args = parser.parse_args()
    
    # Load engine
    print(f"Loading model from {args.model}...")
    engine = MCTSChessEngine(args.model, verbose=True)
    
    # Test position
    if args.fen:
        board = chess.Board(args.fen)
    else:
        board = chess.Board()
    
    print(f"\nPosition:")
    print(board)
    print(f"FEN: {board.fen()}\n")
    
    # Compare methods
    print("Comparing Pure NN vs MCTS variants...\n")
    results = engine.compare_methods(board, args.iterations)
    
    print(f"Pure Neural Network:")
    print(f"  Move: {results['nn_move']}")
    print(f"  Time: {results['nn_time_ms']:.1f}ms")
    
    print(f"\nMCTS with random rollouts:")
    print(f"  Move: {results['mcts_random_move']}")
    print(f"  Time: {results['mcts_random_time_ms']:.1f}ms")
    
    print(f"\nMCTS with NN evaluation (sequential):")
    print(f"  Move: {results['mcts_nn_move']}")
    print(f"  Time: {results['mcts_nn_time_ms']:.1f}ms")
    
    print(f"\nMCTS with NN evaluation (batched, batch_size={results['batch_size']}):")
    print(f"  Move: {results['mcts_batched_move']}")
    print(f"  Time: {results['mcts_batched_time_ms']:.1f}ms")
    print(f"  Speedup vs sequential: {results['mcts_nn_time_ms'] / results['mcts_batched_time_ms']:.2f}x")