/// Encode move to action index (same as Python)
fn encode_move_to_index(board: &Board, mv: chess::ChessMove) -> Option<usize> {
    // This is a simplified version - we need the full move encoding
    // For now, return None to use uniform priors
    // TODO: Implement full move encoding from data_gen.py
    None
}use pyo3::prelude::*;
use numpy::{PyArray3, PyArray4, PyArrayMethods, ToPyArray};
use ndarray::{Array3, Array4};
use chess::{Board, Square, Piece, Color, File, Rank, CastleRights};
use std::str::FromStr;
use std::collections::HashMap;

mod mcts;

/// Convert square index to (row, col)
#[inline]
fn square_index_to_rc(sq: u8) -> (usize, usize) {
    let file = sq % 8;
    let rank = sq / 8;
    let row = 7 - rank as usize;
    let col = file as usize;
    (row, col)
}

/// Convert (row, col) to square index
#[inline]
fn rc_to_square_index(row: usize, col: usize) -> u8 {
    let file = col as u8;
    let rank = (7 - row) as u8;
    rank * 8 + file
}

/// Encode a chess board as (8, 8, 18) tensor
fn encode_board_internal(board: &Board) -> Array3<f32> {
    let mut tensor = Array3::<f32>::zeros((8, 8, 18));
    
    // Encode pieces (planes 0-11)
    for sq in 0..64 {
        let square = unsafe { Square::new(sq) };
        if let Some(piece) = board.piece_on(square) {
            let (row, col) = square_index_to_rc(sq);
            let piece_type = piece.to_index();
            let color = board.color_on(square).unwrap();
            
            let plane = if color == Color::White {
                piece_type  // 0-5 for white pieces
            } else {
                6 + piece_type  // 6-11 for black pieces
            };
            
            tensor[[row, col, plane]] = 1.0;
        }
    }
    
    // Encode castling rights (planes 12-15)
    let castles = board.castle_rights(Color::White);
    if castles.has_kingside() {
        tensor.slice_mut(ndarray::s![.., .., 12]).fill(1.0);
    }
    if castles.has_queenside() {
        tensor.slice_mut(ndarray::s![.., .., 13]).fill(1.0);
    }
    
    let castles = board.castle_rights(Color::Black);
    if castles.has_kingside() {
        tensor.slice_mut(ndarray::s![.., .., 14]).fill(1.0);
    }
    if castles.has_queenside() {
        tensor.slice_mut(ndarray::s![.., .., 15]).fill(1.0);
    }
    
    // Encode en passant square (plane 16)
    // The Rust chess crate returns the square where the capturable pawn IS,
    // but we need to encode the square where the capturing pawn would LAND
    if let Some(ep_square) = board.en_passant() {
        let sq_idx = ep_square.to_index() as u8;
        let (pawn_row, col) = square_index_to_rc(sq_idx);
        
        // Calculate the landing square (one rank towards the capturing side)
        // In our coordinate system: row 0 = rank 8, row 7 = rank 1
        let landing_row = if board.side_to_move() == Color::White {
            pawn_row - 1  // White captures towards rank 8 (lower row index)
        } else {
            pawn_row + 1  // Black captures towards rank 1 (higher row index)
        };
        
        tensor[[landing_row, col, 16]] = 1.0;
    }
    
    // Encode turn (plane 17)
    if board.side_to_move() == Color::White {
        tensor.slice_mut(ndarray::s![.., .., 17]).fill(1.0);
    }
    
    tensor
}

/// Python-exposed function to encode a board from FEN
#[pyfunction]
fn encode_board_from_fen<'py>(py: Python<'py>, fen: &str) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    let tensor = encode_board_internal(&board);
    
    // Convert to numpy array
    Ok(PyArray3::from_array_bound(py, &tensor))
}

/// Test helper: compare with Python encoding
#[pyfunction]
fn test_encode_board(fen: &str) -> PyResult<Vec<f32>> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    let tensor = encode_board_internal(&board);
    Ok(tensor.into_raw_vec())
}

/// Debug function to check en passant
#[pyfunction]
fn debug_en_passant(fen: &str) -> PyResult<String> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    if let Some(ep_square) = board.en_passant() {
        let sq_idx = ep_square.to_index() as u8;
        let (pawn_row, col) = square_index_to_rc(sq_idx);
        
        let landing_row = if board.side_to_move() == Color::White {
            pawn_row - 1
        } else {
            pawn_row + 1
        };
        
        Ok(format!(
            "En passant: pawn at {} (idx={}, row={}, col={}), capture at row={}, col={}, turn={:?}",
            ep_square, sq_idx, pawn_row, col, landing_row, col, board.side_to_move()
        ))
    } else {
        Ok("No en passant square".to_string())
    }
}

/// Encode multiple boards into a batch tensor (batch_size, 8, 8, 18)
#[pyfunction]
fn encode_boards_batch<'py>(py: Python<'py>, fens: Vec<String>) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let batch_size = fens.len();
    
    if batch_size == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("Empty FEN list"));
    }
    
    // Create 4D array: (batch_size, 8, 8, 18)
    let mut batch = Array4::<f32>::zeros((batch_size, 8, 8, 18));
    
    for (i, fen) in fens.iter().enumerate() {
        let board = Board::from_str(fen)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
        
        let tensor = encode_board_internal(&board);
        
        // Copy tensor into batch[i]
        batch.slice_mut(ndarray::s![i, .., .., ..]).assign(&tensor);
    }
    
    Ok(batch.to_pyarray_bound(py))
}

/// Run MCTS search and return best move
#[pyfunction]
fn mcts_search(fen: &str, iterations: u32) -> PyResult<String> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    let mut root = mcts::MCTSNode::new(board, None);
    
    for _ in 0..iterations {
        mcts::mcts_iteration(&mut root);
    }
    
    let best_move = root.best_move()
        .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>("No legal moves"))?;
    
    Ok(format!("{}", best_move))
}

/// Run MCTS and return statistics
#[pyfunction]
fn mcts_search_verbose(fen: &str, iterations: u32) -> PyResult<(String, u32, f32, Vec<(String, u32, f32)>)> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    let mut root = mcts::MCTSNode::new(board, None);
    
    for _ in 0..iterations {
        mcts::mcts_iteration(&mut root);
    }
    
    let best_move = root.best_move()
        .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>("No legal moves"))?;
    
    let best_child = root.children.get(&best_move).unwrap();
    let best_visits = best_child.visits;
    let best_value = best_child.value / best_child.visits as f32;
    
    // Get top 5 moves
    let mut move_stats: Vec<_> = root.children
        .iter()
        .map(|(mv, child)| {
            let avg_value = if child.visits > 0 {
                child.value / child.visits as f32
            } else {
                0.0
            };
            (format!("{}", mv), child.visits, avg_value)
        })
        .collect();
    
    move_stats.sort_by(|a, b| b.1.cmp(&a.1));
    move_stats.truncate(5);
    
    Ok((format!("{}", best_move), best_visits, best_value, move_stats))
}

/// Run MCTS search with neural network evaluation
#[pyfunction]
fn mcts_search_with_nn(
    py: Python,
    fen: &str,
    iterations: u32,
    eval_fn: PyObject,
) -> PyResult<String> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    // Create evaluator that calls Python function
    let evaluator = |board_fen: &str| -> PyResult<(Vec<f32>, f32)> {
        Python::with_gil(|py| {
            let result = eval_fn.call1(py, (board_fen,))?;
            let tuple = result.downcast_bound::<pyo3::types::PyTuple>(py)?;
            
            // Extract policy (array) and value (float)
            let policy_obj = tuple.get_item(0)?;
            let policy: Vec<f32> = policy_obj.extract()?;
            let value: f32 = tuple.get_item(1)?.extract()?;
            
            Ok((policy, value))
        })
    };
    
    let mut root = mcts::MCTSNode::new(board, None);
    
    for _ in 0..iterations {
        mcts::mcts_iteration_with_nn(&mut root, &evaluator)?;
    }
    
    let best_move = root.best_move()
        .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>("No legal moves"))?;
    
    Ok(format!("{}", best_move))
}

/// Run MCTS search with batched neural network evaluation
#[pyfunction]
#[pyo3(signature = (fen, iterations, batch_size, eval_fn, puct_c=1.5))]
fn mcts_search_batched(
    py: Python,
    fen: &str,
    iterations: u32,
    batch_size: u32,
    eval_fn: PyObject,
    puct_c: f32,
) -> PyResult<String> {
    let board = Board::from_str(fen)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e)))?;
    
    let config = mcts::MCTSConfig { puct_c };
    let mut root = mcts::MCTSNode::new_with_config(board, None, config);
    let mut evaluations: HashMap<String, (HashMap<String, f32>, f32)> = HashMap::new();
    
    // Process in batches
    let num_batches = (iterations + batch_size - 1) / batch_size;
    
    for batch_idx in 0..num_batches {
        let batch_iters = std::cmp::min(batch_size, iterations - batch_idx * batch_size);
        
        // Collect positions that need evaluation
        let mut fens_to_eval: Vec<String> = Vec::new();
        
        for _ in 0..batch_iters {
            if let Some((_path, fen_str)) = mcts::collect_position_for_evaluation(&root) {
                if !evaluations.contains_key(&fen_str) {
                    fens_to_eval.push(fen_str);
                }
            }
        }
        
        // Batch evaluate if we have positions
        if !fens_to_eval.is_empty() {
            Python::with_gil(|py| -> PyResult<()> {
                let fens_list = fens_to_eval.clone();
                let result = eval_fn.call1(py, (fens_list,))?;
                
                // Result should be (policies, values)
                // policies is a list of dicts {move_uci: prob}
                let tuple = result.downcast_bound::<pyo3::types::PyTuple>(py)?;
                let policies_obj = tuple.get_item(0)?;
                let values_obj = tuple.get_item(1)?;
                
                // Extract policies (list of dicts) and values (list of floats)
                let policies: Vec<HashMap<String, f32>> = policies_obj.extract()?;
                let values: Vec<f32> = values_obj.extract()?;
                
                // Store evaluations
                for ((fen_str, policy_map), value) in fens_to_eval.iter().zip(policies.iter()).zip(values.iter()) {
                    evaluations.insert(fen_str.clone(), (policy_map.clone(), *value));
                }
                
                Ok(())
            })?;
        }
        
        // Run iterations with cached evaluations
        for _ in 0..batch_iters {
            mcts::mcts_iteration_with_cache(&mut root, &evaluations);
        }
    }
    
    let best_move = root.best_move()
        .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyValueError, _>("No legal moves"))?;
    
    Ok(format!("{}", best_move))
}

/// A Python module implemented in Rust.
#[pymodule]
fn chess_mcts(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_board_from_fen, m)?)?;
    m.add_function(wrap_pyfunction!(encode_boards_batch, m)?)?;
    m.add_function(wrap_pyfunction!(test_encode_board, m)?)?;
    m.add_function(wrap_pyfunction!(debug_en_passant, m)?)?;
    m.add_function(wrap_pyfunction!(mcts_search, m)?)?;
    m.add_function(wrap_pyfunction!(mcts_search_verbose, m)?)?;
    m.add_function(wrap_pyfunction!(mcts_search_with_nn, m)?)?;
    m.add_function(wrap_pyfunction!(mcts_search_batched, m)?)?;
    Ok(())
}