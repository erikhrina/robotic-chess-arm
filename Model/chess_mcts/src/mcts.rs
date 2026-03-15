use chess::{Board, ChessMove, MoveGen, Color};
use rand::seq::SliceRandom;
use std::collections::HashMap;
use pyo3::PyResult;

const EXPLORATION_CONSTANT: f32 = 1.414; // sqrt(2) for UCB1

pub struct MCTSConfig {
    pub puct_c: f32, // Exploration constant for PUCT
}

impl Default for MCTSConfig {
    fn default() -> Self {
        MCTSConfig {
            puct_c: 1.5, // Default value - AlphaZero chess uses 1.0-2.5
        }
    }
}

pub struct MCTSNode {
    pub board: Board,
    pub visits: u32,
    pub value: f32,
    pub children: HashMap<ChessMove, Box<MCTSNode>>,
    pub untried_moves: Vec<ChessMove>,
    pub parent_move: Option<ChessMove>,
    pub nn_value: Option<f32>, // Cached NN evaluation
    pub policy_priors: HashMap<ChessMove, f32>, // Policy priors from NN
    pub config: MCTSConfig,
}

impl MCTSNode {
    pub fn new(board: Board, parent_move: Option<ChessMove>) -> Self {
        Self::new_with_config(board, parent_move, MCTSConfig::default())
    }
    
    pub fn new_with_config(board: Board, parent_move: Option<ChessMove>, config: MCTSConfig) -> Self {
        let movegen = MoveGen::new_legal(&board);
        let untried_moves: Vec<ChessMove> = movegen.collect();
        
        MCTSNode {
            board,
            visits: 0,
            value: 0.0,
            children: HashMap::new(),
            untried_moves,
            parent_move,
            nn_value: None,
            policy_priors: HashMap::new(),
            config,
        }
    }
    
    /// Set policy priors for legal moves from a HashMap
    pub fn set_policy_priors_from_map(&mut self, policy_map: &HashMap<String, f32>) {
        self.policy_priors.clear();
        
        // Set priors for all legal moves (both expanded and unexpanded)
        let all_moves: Vec<ChessMove> = {
            let mut moves = self.untried_moves.clone();
            moves.extend(self.children.keys().copied());
            moves
        };
        
        for mv in all_moves {
            let move_uci = format!("{}", mv);
            let prior = policy_map.get(&move_uci).copied().unwrap_or(0.01);
            self.policy_priors.insert(mv, prior);
        }
    }
    
    /// Set policy priors for legal moves (deprecated - use set_policy_priors_from_map)
    pub fn set_policy_priors(&mut self, policy: &[f32]) {
        // This will be called with policy from the NN
        // We need to map the policy indices to moves
        self.policy_priors.clear();
        
        // For now, initialize with uniform priors
        // We'll update this when we integrate the full policy
        let uniform_prior = 1.0 / self.untried_moves.len().max(1) as f32;
        for mv in &self.untried_moves {
            self.policy_priors.insert(*mv, uniform_prior);
        }
        for (mv, _) in &self.children {
            if !self.policy_priors.contains_key(mv) {
                self.policy_priors.insert(*mv, uniform_prior);
            }
        }
    }
    
    /// Select best child using PUCT formula (with policy priors) or UCB1
    pub fn select_child(&self) -> Option<&ChessMove> {
        if self.children.is_empty() {
            return None;
        }
        
        // Check if we have policy priors
        let use_puct = !self.policy_priors.is_empty();
        
        if use_puct {
            // PUCT: Q + c_puct * P * sqrt(N_parent) / (1 + N)
            let parent_visits_sqrt = (self.visits as f32).sqrt();
            let puct_c = self.config.puct_c;
            
            self.children
                .iter()
                .max_by(|(mv_a, child_a), (mv_b, child_b)| {
                    let puct_a = puct_score(child_a, self.policy_priors.get(mv_a).copied().unwrap_or(0.0), parent_visits_sqrt, puct_c);
                    let puct_b = puct_score(child_b, self.policy_priors.get(mv_b).copied().unwrap_or(0.0), parent_visits_sqrt, puct_c);
                    puct_a.partial_cmp(&puct_b).unwrap()
                })
                .map(|(mv, _)| mv)
        } else {
            // UCB1 fallback
            let total_visits = self.visits as f32;
            let log_total = total_visits.ln();
            
            self.children
                .iter()
                .max_by(|(_, a), (_, b)| {
                    let ucb_a = ucb1_score(a, log_total);
                    let ucb_b = ucb1_score(b, log_total);
                    ucb_a.partial_cmp(&ucb_b).unwrap()
                })
                .map(|(mv, _)| mv)
        }
    }
    
    /// Expand by adding the best untried child (highest policy prior)
    pub fn expand(&mut self) -> Option<ChessMove> {
        if self.untried_moves.is_empty() {
            return None;
        }
        
        // Find the untried move with the highest policy prior
        let mut best_move = self.untried_moves[0];
        let mut best_prior = self.policy_priors.get(&best_move).copied().unwrap_or(0.0);
        
        for &mv in &self.untried_moves[1..] {
            let prior = self.policy_priors.get(&mv).copied().unwrap_or(0.0);
            if prior > best_prior {
                best_prior = prior;
                best_move = mv;
            }
        }
        
        // Remove the selected move from untried_moves
        self.untried_moves.retain(|&m| m != best_move);
        
        let new_board = self.board.make_move_new(best_move);
        let child = MCTSNode::new_with_config(new_board, Some(best_move), MCTSConfig {
            puct_c: self.config.puct_c,
        });
        self.children.insert(best_move, Box::new(child));
        
        Some(best_move)
    }
    
    /// Update node statistics
    pub fn backpropagate(&mut self, value: f32) {
        self.visits += 1;
        self.value += value;
    }
    
    /// Check if node is fully expanded
    pub fn is_fully_expanded(&self) -> bool {
        self.untried_moves.is_empty()
    }
    
    /// Check if node is terminal
    pub fn is_terminal(&self) -> bool {
        self.board.status() != chess::BoardStatus::Ongoing
    }
    
    /// Get the best move based on visit count
    pub fn best_move(&self) -> Option<ChessMove> {
        self.children
            .iter()
            .max_by_key(|(_, child)| child.visits)
            .map(|(mv, _)| *mv)
    }
}

fn ucb1_score(node: &MCTSNode, parent_log_visits: f32) -> f32 {
    if node.visits == 0 {
        return f32::INFINITY;
    }
    
    let exploitation = node.value / node.visits as f32;
    let exploration = EXPLORATION_CONSTANT * (parent_log_visits / node.visits as f32).sqrt();
    
    exploitation + exploration
}

fn puct_score(node: &MCTSNode, prior: f32, parent_visits_sqrt: f32, puct_c: f32) -> f32 {
    let q = if node.visits > 0 {
        // Child's Q is from child's perspective, but parent wants it from parent's perspective
        // Since players alternate, we negate to get parent's view
        -(node.value / node.visits as f32)
    } else {
        0.0
    };
    
    // PUCT formula: Q (from parent's perspective) + c * P * sqrt(N_parent) / (1 + N)
    let u = puct_c * prior * parent_visits_sqrt / (1.0 + node.visits as f32);
    
    q + u
}

/// Run random rollout from a position
pub fn random_rollout(mut board: Board) -> f32 {
    let starting_color = board.side_to_move();
    let mut rng = rand::thread_rng();
    
    // Play random moves until game ends or max depth
    let mut depth = 0;
    while board.status() == chess::BoardStatus::Ongoing && depth < 100 {
        let movegen = MoveGen::new_legal(&board);
        let moves: Vec<ChessMove> = movegen.collect();
        
        if moves.is_empty() {
            break;
        }
        
        let mv = moves.choose(&mut rng).unwrap();
        board = board.make_move_new(*mv);
        depth += 1;
    }
    
    // Evaluate terminal position
    match board.status() {
        chess::BoardStatus::Checkmate => {
            if board.side_to_move() == starting_color {
                -1.0 // We got checkmated
            } else {
                1.0 // We checkmated opponent
            }
        }
        chess::BoardStatus::Stalemate => 0.0,
        _ => 0.0, // Draw or ongoing
    }
}

/// Run one MCTS iteration
pub fn mcts_iteration(root: &mut MCTSNode) -> f32 {
    let root_color = root.board.side_to_move();
    let mut path: Vec<ChessMove> = Vec::new();
    
    // Helper to traverse to a node given a path
    fn get_node_at_path<'a>(root: &'a MCTSNode, path: &[ChessMove]) -> &'a MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get(mv).unwrap();
        }
        node
    }
    
    fn get_node_at_path_mut<'a>(root: &'a mut MCTSNode, path: &[ChessMove]) -> &'a mut MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get_mut(mv).unwrap();
        }
        node
    }
    
    // Selection phase - build path
    loop {
        let node = get_node_at_path(root, &path);
        
        if node.is_terminal() || !node.is_fully_expanded() {
            break;
        }
        
        if let Some(&mv) = node.select_child() {
            path.push(mv);
        } else {
            break;
        }
    }
    
    // Expansion phase
    let node = get_node_at_path_mut(root, &path);
    if !node.is_terminal() {
        if let Some(mv) = node.expand() {
            path.push(mv);
        }
    }
    
    // Simulation phase
    let node = get_node_at_path(root, &path);
    let value = if node.is_terminal() {
        match node.board.status() {
            chess::BoardStatus::Checkmate => {
                if node.board.side_to_move() == root_color {
                    -1.0
                } else {
                    1.0
                }
            }
            _ => 0.0,
        }
    } else {
        random_rollout(node.board)
    };
    
    // Backpropagation phase
    root.backpropagate(value);
    for i in 0..path.len() {
        let node = get_node_at_path_mut(root, &path[..=i]);
        node.backpropagate(value);
    }
    
    value
}

/// Run one MCTS iteration with neural network evaluation
pub fn mcts_iteration_with_nn<F>(root: &mut MCTSNode, evaluator: &F) -> PyResult<f32>
where
    F: Fn(&str) -> PyResult<(Vec<f32>, f32)>,
{
    let root_color = root.board.side_to_move();
    let mut path: Vec<ChessMove> = Vec::new();
    
    // Helper to traverse to a node given a path
    fn get_node_at_path<'a>(root: &'a MCTSNode, path: &[ChessMove]) -> &'a MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get(mv).unwrap();
        }
        node
    }
    
    fn get_node_at_path_mut<'a>(root: &'a mut MCTSNode, path: &[ChessMove]) -> &'a mut MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get_mut(mv).unwrap();
        }
        node
    }
    
    // Selection phase - build path
    loop {
        let node = get_node_at_path(root, &path);
        
        if node.is_terminal() || !node.is_fully_expanded() {
            break;
        }
        
        if let Some(&mv) = node.select_child() {
            path.push(mv);
        } else {
            break;
        }
    }
    
    // Expansion phase
    let node = get_node_at_path_mut(root, &path);
    if !node.is_terminal() {
        if let Some(mv) = node.expand() {
            path.push(mv);
        }
    }
    
    // Evaluation phase - use neural network instead of random rollout
    let node = get_node_at_path(root, &path);
    let value = if node.is_terminal() {
        match node.board.status() {
            chess::BoardStatus::Checkmate => {
                if node.board.side_to_move() == root_color {
                    -1.0
                } else {
                    1.0
                }
            }
            _ => 0.0,
        }
    } else {
        // Call neural network evaluator
        let fen = format!("{}", node.board);
        let (_policy, value) = evaluator(&fen)?;
        
        // Value is from the perspective of the side to move
        // We need it from root's perspective
        if node.board.side_to_move() == root_color {
            value
        } else {
            -value
        }
    };
    
    // Backpropagation phase
    root.backpropagate(value);
    for i in 0..path.len() {
        let node = get_node_at_path_mut(root, &path[..=i]);
        node.backpropagate(value);
    }
    
    Ok(value)
}

/// Collect positions that need evaluation during MCTS iteration
/// Returns (path_to_node, fen)
pub fn collect_position_for_evaluation(root: &MCTSNode) -> Option<(Vec<ChessMove>, String)> {
    let mut path: Vec<ChessMove> = Vec::new();
    
    // Helper to traverse to a node given a path
    fn get_node_at_path<'a>(root: &'a MCTSNode, path: &[ChessMove]) -> &'a MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get(mv).unwrap();
        }
        node
    }
    
    // Selection phase - build path
    loop {
        let node = get_node_at_path(root, &path);
        
        if node.is_terminal() {
            return None; // Terminal nodes don't need evaluation
        }
        
        // If this node needs evaluation (not expanded yet or no cached value)
        if !node.is_fully_expanded() {
            // This node or its child will need evaluation
            return Some((path.clone(), format!("{}", node.board)));
        }
        
        if let Some(&mv) = node.select_child() {
            path.push(mv);
            let child = get_node_at_path(root, &path);
            
            // If child needs evaluation
            if child.nn_value.is_none() && !child.is_terminal() {
                return Some((path.clone(), format!("{}", child.board)));
            }
        } else {
            break;
        }
    }
    
    None
}

/// Run MCTS iteration using cached evaluations
pub fn mcts_iteration_with_cache(
    root: &mut MCTSNode,
    evaluations: &HashMap<String, (HashMap<String, f32>, f32)>, // (policy_map, value)
) -> f32 {
    let root_color = root.board.side_to_move();
    let mut path: Vec<ChessMove> = Vec::new();
    
    // Helper functions
    fn get_node_at_path<'a>(root: &'a MCTSNode, path: &[ChessMove]) -> &'a MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get(mv).unwrap();
        }
        node
    }
    
    fn get_node_at_path_mut<'a>(root: &'a mut MCTSNode, path: &[ChessMove]) -> &'a mut MCTSNode {
        let mut node = root;
        for mv in path {
            node = node.children.get_mut(mv).unwrap();
        }
        node
    }
    
    // Selection phase
    loop {
        let node = get_node_at_path(root, &path);
        
        if node.is_terminal() || !node.is_fully_expanded() {
            break;
        }
        
        if let Some(&mv) = node.select_child() {
            path.push(mv);
        } else {
            break;
        }
    }
    
    // Expansion phase
    let node = get_node_at_path_mut(root, &path);
    if !node.is_terminal() {
        // Set policy priors from cached evaluation before expanding
        let fen = format!("{}", node.board);
        if let Some((policy_map, _)) = evaluations.get(&fen) {
            node.set_policy_priors_from_map(policy_map);
        }
        
        if let Some(mv) = node.expand() {
            path.push(mv);
        }
    }
    
    // Evaluation phase - get value from LEAF NODE's perspective
    let leaf_node = get_node_at_path(root, &path);
    let leaf_value_for_leaf_player = if leaf_node.is_terminal() {
        match leaf_node.board.status() {
            chess::BoardStatus::Checkmate => {
                // Leaf player got checkmated = -1 for them
                -1.0
            }
            _ => 0.0,
        }
    } else {
        // Get NN evaluation (from leaf player's perspective)
        let fen = format!("{}", leaf_node.board);
        let eval_value = evaluations.get(&fen).map(|(_, v)| *v).unwrap_or(0.0);
        
        // Set policy priors if not set
        let leaf_node_mut = get_node_at_path_mut(root, &path);
        if let Some((policy_map, _)) = evaluations.get(&fen) {
            leaf_node_mut.set_policy_priors_from_map(policy_map);
        }
        
        eval_value  // This is from leaf player's perspective
    };
    
    // Backpropagation with alternating perspective
    // Start from the leaf and work backwards, negating at each level
    let mut value_for_current_node = leaf_value_for_leaf_player;
    
    // Update nodes from leaf to root
    for i in (0..=path.len()).rev() {
        if i == 0 {
            // Root node
            root.backpropagate(value_for_current_node);
        } else {
            // Child node at path[..i]
            let node = get_node_at_path_mut(root, &path[..i]);
            node.backpropagate(value_for_current_node);
        }
        
        // Negate for parent (opponent's perspective)
        value_for_current_node = -value_for_current_node;
    }
    
    // Return value from root's perspective (for debugging)
    -value_for_current_node  // We negated one extra time in the loop
}