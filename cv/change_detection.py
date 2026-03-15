""" change_detection.py """
import cv2
import chess
import numpy as np
from dataclasses import dataclass
from typing import List
import pickle
from pathlib import Path
import time

def get_chessboard_squares(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Find chessboard corners (7x7 internal corners)
    ret, corners = cv2.findChessboardCorners(gray, (7, 7), None)

    if not ret:
        print("Chessboard corners not found!")
        return None
    
    # Refine corner positions
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    # Reshape corners to 7x7 grid
    corners = corners.reshape(7, 7, 2)

    # Extrapolate the outer corners
    all_corners = extrapolate_corners(corners)

    # Extract all 64 squares
    squares = []
    for row in range(8):
        for col in range(8):
            # Get the four corners of this square
            top_left = all_corners[row, col]
            top_right = all_corners[row, col + 1]
            bottom_right = all_corners[row + 1, col + 1]
            bottom_left = all_corners[row + 1, col]

            square_corners = np.array([top_left, top_right, bottom_right, bottom_left])

            squares.append({
                'row': row,
                'col': col,
                # 'position': f"{chr(97 + col)}{8 - row}",
                'position': f"{chr(104 - col)}{row + 1}",
                'corners': square_corners
            })
    
    return squares, all_corners, image


def extrapolate_corners(corners):
    """
    Extrapolate from 7x7 internal corners to 9x9 grid points
    """
    # Initialize 9x9 array for all corner points
    all_corners = np.zeros((9, 9, 2), dtype=np.float32)

    # Fill in the known internal corners
    all_corners[1:8, 1:8] = corners

    # Extrapolate top edge (row 0)
    for col in range(1, 8):
        diff = corners[0, col - 1] - corners[1, col - 1]
        all_corners[0, col] = corners[0, col - 1] + diff

    # Extrapolate bottom edge (row 8)
    for col in range(1, 8):
        diff = corners[6, col - 1] - corners[5, col - 1]
        all_corners[8, col] = corners[6, col - 1] + diff
    
    # Extrapolate left edge (col 0)
    for row in range(1, 8):
        diff = corners[row - 1, 0] - corners[row - 1, 1]
        all_corners[row, 0] = corners[row - 1, 0] + diff
    
    # Extrapolate right edge (col 8)
    for row in range(1, 8):
        diff = corners[row - 1, 6] - corners[row - 1, 5]
        all_corners[row, 8] = corners[row - 1, 6] + diff

    # Extrapolate four corner points
    # Top-left corner
    diff_v = all_corners[1, 0] - all_corners[2, 0]
    all_corners[0, 0] = all_corners[1, 0] + diff_v
    
    # Top-right corner
    diff_v = all_corners[1, 8] - all_corners[2, 8]
    all_corners[0, 8] = all_corners[1, 8] + diff_v
    
    # Bottom-left corner
    diff_v = all_corners[7, 0] - all_corners[6, 0]
    all_corners[8, 0] = all_corners[7, 0] + diff_v
    
    # Bottom-right corner
    diff_v = all_corners[7, 8] - all_corners[6, 8]
    all_corners[8, 8] = all_corners[7, 8] + diff_v
    
    return all_corners

def extract_square_image(img, square_corners, size=64):
    """Extract and warp a square to a fixed size"""
    # Destination points for warping to a square
    dst_points = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype=np.float32)

    # Get perspective transform
    M = cv2.getPerspectiveTransform(square_corners.astype(np.float32), dst_points)

    # Warp the square
    warped = cv2.warpPerspective(img, M, (size, size))

    return warped

def visualize_squares(img, squares):
    """Draw all squares on the image"""
    vis_img = img.copy()

    for square in squares:
        corners = square['corners'].astype(np.int32)

        # Draw square boundary
        cv2.polylines(vis_img, [corners], True, (0, 255, 0), 2)

        # Draw square label
        center = corners.mean(axis=0).astype(int)
        cv2.putText(vis_img, square['position'], tuple(center),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                    
    return vis_img

@dataclass
class BoardState:
    """Store the complete board state"""
    squares: List[dict]
    square_images: np.ndarray # Shape: (64, 64, 64, 3)
    timestamp: float

class ChessboardTracker:
    def __init__(self, calibration_file='board_calibration.pkl'):
        """Initialize tracker. Will load calibration if exists, otherwise needs calibration."""
        self.calibration_file = Path(calibration_file)
        self.squares = None
        self.all_corners = None
        self.initial_state = None
        self.current_state = None
        self.current_turn = 'white'

        # Try to load existing calibration
        if self.calibration_file.exists():
            self.load_calibration()
            print(f"Loaded calibration from {self.calibration_file}")
        else:
            print("No calibration found. Run calibrate() first.")

    def calibrate(self, empty_board_image):
        """Calibrate with empty board and save square positions."""
        print("Calibrating chessboard...")
        result = get_chessboard_squares(empty_board_image)

        if result is None:
            raise ValueError("Could not detect chessboard!")

        self.squares, self.all_corners, _ = result
        print(f"Found {len(self.squares)} squares")

        # Save calibration
        self.save_calibration()
        print(f"Calibration saved to {self.calibration_file}")
        
        return True
    
    def save_calibration(self):
        """Save square positions to file"""
        calibration_data = {
            'squares': self.squares,
            'all_corners': self.all_corners,
            'timestamp': time.time()
        }
        with open(self.calibration_file, 'wb') as f:
            pickle.dump(calibration_data, f)

    def load_calibration(self):
        """Load square positions from file"""
        with open(self.calibration_file, 'rb') as f:
            data = pickle.load(f)
            self.squares = data['squares']
            self.all_corners = data['all_corners']

    def capture_state(self, image):
        """Capture current board state using saved square positions"""
        # Extract images for all squares using saved positions
        if self.squares is None:
            raise ValueError("Not calibrated! Run calibrate() first.")
        
        # Extract images for all squares
        square_images = np.zeros((64, 64, 64, 3), dtype=np.uint8)

        for i, square in enumerate(self.squares):
            square_img = extract_square_image(image, square['corners'], size=64)
            square_images[i] = square_img

        return BoardState(
            squares=self.squares,
            square_images=square_images,
            timestamp=cv2.getTickCount()
        )
    
    def set_initial_state(self, image):
        """Set the intiial board state with all pieces in standard chess starting position"""
        print("Capturing initial board state...")
        self.initial_state = self.capture_state(image)     
        self.current_state = self.initial_state
        self.current_turn = 'white'
        print("Initial state captured!")
        return True

    def compare_squares(self, img1, img2):
        """Compute two square images and return a difference score."""
        # Method 1: Mean absolute difference
        diff = np.mean(np.abs(img1.astype(float) - img2.astype(float)))

        # Method 2: Histogram comparison
        hist1 = cv2.calcHist([img1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist2 = cv2.calcHist([img2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        hist_diff = np.sum(np.abs(hist1 - hist2))

        # Return combined score
        return diff * 0.3 + hist_diff * 0.7
    
    def detect_move(self, new_image, board: chess.Board, use_relative=True, threshold=3.0, 
                     visualize=False, debug=False):
        """
        Detect which squares changed between current and new state.
        Uses relative change detection to handle lighting variations.
        """
        if self.current_state is None:
            raise ValueError("No current state set! Call set_initial_state first.")
        
        new_state = self.capture_state(new_image)
        
        # Compare all squares
        differences = []

        for i in range(64):
            old_img = self.current_state.square_images[i]
            new_img = new_state.square_images[i]
            diff_score = self.compare_squares(old_img, new_img)
            differences.append(diff_score)

        differences = np.array(differences)

        if use_relative:
            # Use statistical outlier detection
            mean_diff = np.mean(differences)
            std_diff = np.std(differences)

            # Avoid division by zero
            if std_diff < 0.01:
                std_diff = 0.01
            
            # Z-scores: how many standard deviations from mean
            z_scores = (differences - mean_diff) / std_diff

            # Squares are changed if they're outliers (> threshold std devs)
            changed_mask = z_scores > threshold

            if debug:
                print(f"\nCHANGE DETECTION DEBUG")
                print(f"Current turn: {self.current_turn}")
                print(f"Diff stats: mean={mean_diff:.2f}, std={std_diff:.2f}")
                print(f"Max z-score: {np.max(z_scores):.2f}")
                print(f"Threshold: {threshold} std devs")
                print(f"\nTop 10 squares (sorted by z-score):")
                print(f"{'Position':<8} {'Row':<4} {'Col':<4} {'Diff':<8} {'Z-Score':<8} {'Changed':<8}")
                print(f"{'-'*70}")
                
                # Create list of all squares with their scores
                all_square_info = []
                for i in range(64):
                    sq = self.squares[i]
                    row, col = sq['row'], sq['col']
                    all_square_info.append({
                        'index': i,
                        'position': sq['position'],
                        'row': row,
                        'col': col,
                        'diff': differences[i],
                        'z_score': z_scores[i],
                        'changed': changed_mask[i]
                    })
                
                # Sort by z-score descending
                all_square_info.sort(key=lambda x: x['z_score'], reverse=True)
                
                # Print top 10 squares
                for sq_info in all_square_info[:10]:
                    changed_str = "YES" if sq_info['changed'] else "no"
                    print(f"{sq_info['position']:<8} {sq_info['row']:<4} {sq_info['col']:<4} "
                        f"{sq_info['diff']:<8.2f} {sq_info['z_score']:<8.2f} {changed_str:<8}")
                
                print(f"\nSquares marked as changed: {np.sum(changed_mask)}")
            
            # Fallback: If only 1 square detected, find the second most likely candidate
            if np.sum(changed_mask) == 1:
                # Get sorted indices by z-score
                sorted_indices = np.argsort(z_scores)[::-1]
                
                # Find the top square that WAS detected
                top_square_idx = sorted_indices[0]
                top_z = z_scores[top_square_idx]
                
                # Look for second square that:
                # 1. Has z-score significantly above the noise (median + 1 std)
                # 2. Has a clear gap from the remaining squares
                noise_threshold = np.median(z_scores) + 0.5
                
                second_square_idx = None
                for idx in sorted_indices[1:]:
                    if z_scores[idx] > noise_threshold:
                        # Check if there's a gap to the next square
                        next_idx_pos = list(sorted_indices).index(idx) + 1
                        if next_idx_pos < len(sorted_indices):
                            next_z = z_scores[sorted_indices[next_idx_pos]]
                            gap = z_scores[idx] - next_z
                            
                            if gap > 0.5:  # Significant gap
                                second_square_idx = idx
                                break
                
                if second_square_idx is not None:
                    changed_mask[second_square_idx] = True
                    if debug:
                        print(f"\nFallback triggered")
                        print(f"Added second square: {self.squares[second_square_idx]['position']} (z={z_scores[second_square_idx]:.2f})")
                else:
                    if debug:
                        print(f"\n WARNING: Only 1 square detected")
        
        else:
            # Use absolute threshold
            changed_mask = differences > threshold
            
            if debug:
                print(f"\nCHANGE DETECTION DEBUG (Absolute threshold)")
                print(f"Threshold: {threshold}")

        # Build list of changed squares
        changed_squares = []
        for i in range(64):
            if changed_mask[i]:
                changed_squares.append({
                    'index': i,
                    'position': self.squares[i]['position'],
                    'row': self.squares[i]['row'],
                    'col': self.squares[i]['col'],
                    'diff_score': differences[i],
                    'z_score': z_scores[i] if use_relative else None
                })
        
        if debug:
            print(f"\nCHANGED SQUARES ANALYSIS")
            for sq in changed_squares:
                row, col = sq['row'], sq['col']
                print(f"  {sq['position']}: row={row}, col={col}, diff={sq['diff_score']:.2f}, z={sq['z_score']}")
        
        # Analyze the move
        move_info = self._analyze_move(changed_squares, board)
        
        if debug:
            print(f"\nMOVE ANALYSIS RESULT")
            print(f"Move type: {move_info.get('type')}")
            if 'from' in move_info:
                print(f"From: {move_info['from']} (row={move_info['from_row']}, col={move_info['from_col']})")
            if 'to' in move_info:
                print(f"To: {move_info['to']} (row={move_info['to_row']}, col={move_info['to_col']})")
            if 'message' in move_info:
                print(f"Message: {move_info['message']}")
            print(f"{'='*70}\n")
        
        if visualize and 'from' in move_info and 'to' in move_info:
            self.compare_square_visualization(new_state, move_info['from'])
            self.compare_square_visualization(new_state, move_info['to'])

        if move_info and move_info['type'] not in ['no_move', 'move_uncertain', 'error']:
            # Update current state
            self.current_state = new_state

            # Toggle turn
            self.current_turn = 'black' if self.current_turn == 'white' else 'white'
            move_info['next_turn'] = self.current_turn
        
        return move_info
    
    def _analyze_move(self, changed_squares, board: chess.Board):
        """Analyze changed squares using chess.Board to determine move direction."""
        num_changed = len(changed_squares)

        if num_changed == 0:
            return {'type': 'no_move', 'message': 'No changes detected'}
        
        if num_changed == 2:
            # Could be either a standard move OR a capture
            sq1, sq2 = changed_squares[0], changed_squares[1]
            r1, c1 = sq1['row'], sq1['col']
            r2, c2 = sq2['row'], sq2['col']

            # Convert to chess square indices
            sq1_idx = self._rc_to_square_index(r1, c1)
            sq2_idx = self._rc_to_square_index(r2, c2)

            # Get pieces from board
            piece1 = board.piece_at(sq1_idx)
            piece2 = board.piece_at(sq2_idx)

            # Determine whose turn it is
            is_white_turn = board.turn == chess.WHITE

            # Find which square has the piece of the current player
            from_sq = None
            to_sq = None
            is_capture = False

            if piece1 is not None and piece1.color == board.turn:
                # Square 1 has the moving piece
                from_sq, to_sq = sq1, sq2
                is_capture = piece2 is not None
            elif piece2 is not None and piece2.color == board.turn:
                # Square 2 has the moving piece
                from_sq, to_sq = sq2, sq1
                is_capture = piece1 is not None
            else:
                # Fallback: if neither square has current player's piece
                # (shouldn't happen in normal play, but handle it)
                # Use the old heuristic as fallback
                old_occ1 = 1 if piece1 is not None else 0
                old_occ2 = 1 if piece2 is not None else 0
                
                if old_occ1 == 1 and old_occ2 == 0:
                    from_sq, to_sq = sq1, sq2
                    is_capture = False
                elif old_occ1 == 0 and old_occ2 == 1:
                    from_sq, to_sq = sq2, sq1
                    is_capture = False
                elif old_occ1 == 1 and old_occ2 == 1:
                    if sq1['diff_score'] < sq2['diff_score']:
                        from_sq, to_sq = sq1, sq2
                    else:
                        from_sq, to_sq = sq2, sq1
                    is_capture = True
                else:
                    from_sq, to_sq = sq2, sq1
                    is_capture = False

            move_type = 'capture' if is_capture else 'standard_move'

            return {
                'type': move_type,
                'from': from_sq['position'],
                'to': to_sq['position'],
                'from_row': from_sq['row'],
                'from_col': from_sq['col'],
                'to_row': to_sq['row'],
                'to_col': to_sq['col'],
                'changed_squares': changed_squares,
                'current_turn': 'white' if board.turn == chess.WHITE else 'black'
            }
        
        if num_changed == 4:
            # Castling
            return {
                'type': 'castling',
                'changed_squares': changed_squares,
                'current_turn': 'white' if board.turn == chess.WHITE else 'black',
                'message': 'Castling detected'
            }
        
        if num_changed == 3:
            # En passant
            return {
                'type': 'en_passant',
                'changed_squares': changed_squares,
                'current_turn': 'white' if board.turn == chess.WHITE else 'black',
                'message': 'En passant detected'
            }
        
        if num_changed == 1:
            # Edge case: very similar pieces where destination doesn't exceed threshold
            sq = changed_squares[0]
            r, c = sq['row'], sq['col']

            # Check occupancy from chess.Board
            sq_idx = self._rc_to_square_index(r, c)
            piece = board.piece_at(sq_idx)

            if piece is not None and piece.color == board.turn:
                # Square has current player's piece -> source square
                return {
                    'type': 'move_uncertain',
                    'from': sq['position'],
                    'from_row': r,
                    'from_col': c,
                    'changed_squares': changed_squares,
                    'current_turn': 'white' if board.turn == chess.WHITE else 'black',
                    'message': 'Only one square detected - destination unclear'
                }
            else:
                # Square is empty or has opponent's piece -> destination square
                return {
                    'type': 'move_uncertain',
                    'to': sq['position'],
                    'to_row': r,
                    'to_col': c,
                    'changed_squares': changed_squares,
                    'current_turn': 'white' if board.turn == chess.WHITE else 'black',
                    'message': 'Only one square detected - source unclear'
                }
        
        # More than 4 squares changed (shouldn't happen)
        return {
            'type': 'error',
            'changed_squares': changed_squares,
            'current_turn': 'white' if board.turn == chess.WHITE else 'black',
            'message': f'{num_changed} squares changed - check threshold'
        }
    
    def compare_square_visualization(self, new_state, square_position):
        """
        Visualize the comparison between old and new state for a specific square.
        """
        import matplotlib.pyplot as plt
        if self.current_state is None:
            raise ValueError("No current state set! Call set_initial_state first.")
        
        # Find the square
        if isinstance(square_position, str):
            # Chess notation like 'e4'
            square_idx = None
            for i, sq in enumerate(self.squares):
                if sq['position'] == square_position:
                    square_idx = i
                    break
            if square_idx is None:
                raise ValueError(f"Square position '{square_position}' not found")
        else:
            # Direct index
            square_idx = square_position
        
        # Get square info
        square = self.squares[square_idx]
        row, col = square['row'], square['col']
                
        # Get old and new images
        old_img = self.current_state.square_images[square_idx]
        new_image = new_state.square_images[square_idx]
        
        # Calculate difference
        diff_score = self.compare_squares(old_img, new_image)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        # Old image
        axes[0].imshow(cv2.cvtColor(old_img, cv2.COLOR_BGR2RGB))
        axes[0].axis('off')
        
        # New image
        axes[1].imshow(cv2.cvtColor(new_image, cv2.COLOR_BGR2RGB))
        axes[1].set_title('New State')
        axes[1].axis('off')
        
        # Difference visualization
        diff_img = np.abs(old_img.astype(float) - new_image.astype(float)).astype(np.uint8)
        axes[2].imshow(cv2.cvtColor(diff_img, cv2.COLOR_BGR2RGB))
        axes[2].set_title('Absolute Difference')
        axes[2].axis('off')
        
        # Overall title
        fig.suptitle(f"Square {square['position']} (row={row}, col={col}) - Diff Score: {diff_score:.2f}",
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        return diff_score
    
    def _rc_to_square_index(self, row: int, col: int) -> int:
        """Convert row, col to chess square index"""
        file_ = 7 - col  # h=0, g=1, f=2, ..., a=7
        rank_ = row      # row 0 = rank 1, row 7 = rank 8
        return rank_ * 8 + file_
    
    def save_game_state(self, filepath):
        """Save tracker state to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'squares': self.squares,
                'all_corners': self.all_corners,
                'initial_state': self.initial_state,
                'current_state': self.current_state,
                'current_turn': self.current_turn
            }, f)

    def load_game_state(self, filepath):
        """Load tracker state from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.squares = data['squares']
            self.all_corners = data['all_corners']
            self.initial_state = data['initial_state']
            self.current_state = data['current_state']
            self.current_turn = data['current_turn']
        print(f"Game state loaded from {filepath}")
