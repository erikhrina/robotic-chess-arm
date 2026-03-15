"""
chess_gui.py
Complete GUI-controlled Robotic Chess System
Combines game logic with visual interface and Arduino control
"""
import sys
import os
import time
from pathlib import Path
from PySide6.QtCore import Slot, Signal, QThread, QObject
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QMessageBox
)

import chess
import chess.engine

sys.path.append('..')
from libs import movements
from cv import change_detection

sys.path.append('Model/chesslab')
from engine import ChessEngine

from gui.widgets.camera import CameraWidget, CameraThread
from gui.widgets.chess_timer import ChessTimer
from gui.widgets.console import ConsoleWidget
from gui.widgets.arduino import ArduinoThread

# Constants
ENGINE_PATH = Path(r"stockfish\stockfish-windows-x86-64-avx2.exe")
CUSTOM_ENGINE_PATH = 'Model\Model_Training\Models\chess_128f_10b_10M\savedmodel_linux_export'
THINK_TIME = 0.3
CALIBRATION_FILE = 'cv/chess_calibration.pkl'
GAME_STATE_FILE = 'cv/chess_game_state.pkl'

class ChessGameWorker(QObject):
    """Worker thread for chess game logic"""
    
    # Signals
    log_message = Signal(str, str)  # message, level
    game_started = Signal()
    move_detected = Signal(str, str, str)  # uci, san, move_type
    move_detection_failed = Signal()  # No valid move detected
    robot_move = Signal(str, str)  # uci, san
    game_over = Signal(str)  # result message
    request_switch = Signal()  # Request turn switch from robot
    board_state_changed = Signal(str)  # FEN string
    
    # Signals to trigger actions (from main thread to worker)
    start_new_game_signal = Signal()
    reset_game_signal = Signal()
    detect_human_move_signal = Signal()
    execute_robot_move_signal = Signal()
    
    def __init__(self, camera_thread, tracker, engine_path):
        super().__init__()
        self.camera_thread = camera_thread
        self.tracker = tracker
        self.engine_path = engine_path
        self.board = chess.Board()
        self.engine = None
        self.running = False
        self.waiting_for_human = False
        self.waiting_for_robot = False
        
        # Connect internal signals to slots
        self.start_new_game_signal.connect(self.start_new_game)
        self.reset_game_signal.connect(self.reset_game)
        self.detect_human_move_signal.connect(self.detect_human_move)
        self.execute_robot_move_signal.connect(self.execute_robot_move)
        
    def initialize_engine(self):
        """Initialize the chess engine"""
        self.engine = ChessEngine(CUSTOM_ENGINE_PATH)
        return True
        # try:
        #     self.engine = chess.engine.SimpleEngine.popen_uci(str(self.engine_path))
        #     try:
        #         self.engine.configure({"Threads": 16, "Hash": 256})
        #     except Exception:
        #         pass
        #     self.log_message.emit(f"Engine: {self.engine.id.get('name', 'Unknown')}", "INFO")
        #     return True
        # except Exception as e:
        #     self.log_message.emit(f"Failed to initialize engine: {e}", "ERROR")
        #     return False
    
    @Slot()
    def start_new_game(self):
        """Start a new game"""
        self.board = chess.Board()
        self.running = True
        self.waiting_for_human = True
        self.waiting_for_robot = False
        self.board_state_changed.emit(self.board.fen())
        self.game_started.emit()

        movements.reset_capture_tracking()
    
    @Slot()
    def reset_game(self):
        """Reset the game"""
        self.running = False
        self.waiting_for_human = False
        self.waiting_for_robot = False
        self.board = chess.Board()
        self.board_state_changed.emit(self.board.fen())

        movements.reset_capture_tracking()
    
    @Slot()
    def detect_human_move(self):
        """Detect and process human move (non-blocking, single attempt)"""
        if not self.waiting_for_human or not self.running:
            return
        
        try:
            self.log_message.emit("Capturing board state...", "DEBUG")
            new_image = self.camera_thread.capture_frame()
            
            # Save old state for rollback
            old_state = self.tracker.current_state
            old_squares = self.tracker.squares
            
            # Detect move
            move_info = self.tracker.detect_move(new_image, self.board)
            
            if not move_info or move_info['type'] == 'no_move':
                self.log_message.emit("No move detected", "WARNING")
                self.move_detection_failed.emit()
                return
            
            # Process different move types
            uci, move_type = self._process_move_info(move_info)
            
            if uci:
                move = chess.Move.from_uci(uci)
                
                if move in self.board.legal_moves:
                    san = self.board.san(move)
                    self.board.push(move)
                    
                    self.log_message.emit(f"You played: {uci} ({san})", "INFO")
                    print(f"Move: {uci} ({san}) [{move_type}]")
                    
                    # Save state
                    self.tracker.save_game_state(GAME_STATE_FILE)
                    self.board_state_changed.emit(self.board.fen())
                    
                    # Emit move
                    self.move_detected.emit(uci, san, move_type)
                    
                    # Check game state
                    if self.board.is_game_over():
                        self._handle_game_over()
                    else:
                        # Switch to robot turn
                        self.waiting_for_human = False
                        self.waiting_for_robot = True
                else:
                    self.log_message.emit(f"Illegal move: {uci}", "ERROR")
                    movements.shake_head()
                    self.tracker.current_state = old_state
                    self.tracker.squares = old_squares
                    self.move_detection_failed.emit()
            else:
                self.move_detection_failed.emit()
            
        except Exception as e:
            self.log_message.emit(f"Error detecting move: {e}", "ERROR")
    
    @Slot()
    def execute_robot_move(self):
        """Calculate and execute robot move"""
        if not self.waiting_for_robot or not self.running:
            return
        
        try:
            self.log_message.emit("Engine thinking...", "INFO")
            
            # Get engine move
            engine_move = self.engine.get_best_move(self.board)
            
            san = self.board.san(engine_move)
            uci = engine_move.uci()
            
            # Extract move details
            move_from = uci[:2]
            move_to = uci[2:4]
            move_piece = str(self.board.piece_at(engine_move.from_square)).upper()
            
            captured = self.board.piece_at(engine_move.to_square)
            captured_piece = str(captured).upper() if captured else "NONE"
            
            self.log_message.emit(f"Robot plays: {uci} ({san})", "INFO")

            # Execute physical move
            if self.board.is_castling(engine_move):
                movements.castling(move_from, move_piece, move_to)
            elif self.board.is_en_passant(engine_move):
                movements.en_passant(move_from, move_piece, move_to)
            else:
                if captured_piece != "NONE":
                    movements.remove_piece(move_to, captured_piece)
                movements.pick_and_drop(move_from, move_piece, move_to)
            
            # Update board
            self.board.push(engine_move)
            
            # Emit move
            self.robot_move.emit(uci, san)
            self.board_state_changed.emit(self.board.fen())
            
            # Check game state
            if self.board.is_check():
                self.log_message.emit("CHECK!", "WARNING")
            
            if self.board.is_game_over():
                self._handle_game_over()
            else:
                # Update tracker with robot's move FIRST (before switching turn)
                time.sleep(0.5)  # Give arm time to finish
                new_image = self.camera_thread.capture_frame()
                
                # Update tracker state to reflect robot's move
                self.tracker.set_initial_state(new_image)
                self.tracker.save_game_state(GAME_STATE_FILE)
                
                # NOW switch back to human turn
                self.waiting_for_robot = False
                self.waiting_for_human = True
                self.request_switch.emit()  # Request GUI to switch turn
            
        except Exception as e:
            self.log_message.emit(f"Error executing robot move: {e}", "ERROR")
    
    def _process_move_info(self, move_info):
        """Process move info and return (uci, move_type) or (None, None)"""
        move_type = move_info['type']
        
        if move_type in ['standard_move', 'capture']:
            from_sq = self._rc_to_square_index(move_info['from_row'], move_info['from_col'])
            to_sq = self._rc_to_square_index(move_info['to_row'], move_info['to_col'])
            move = chess.Move(from_sq, to_sq)
            
            # Check for promotion
            from_piece = self.board.piece_at(from_sq)
            if from_piece and from_piece.piece_type == chess.PAWN:
                to_row = move_info['to_row']
                if to_row == 0 or to_row == 7:
                    move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
                    return move.uci(), 'promotion'
            
            return move.uci(), 'standard'
        
        elif move_type == 'castling':
            castling_moves = [m for m in self.board.legal_moves if self.board.is_castling(m)]
            if len(castling_moves) == 1:
                return castling_moves[0].uci(), 'castling'
            elif len(castling_moves) > 1:
                changed_positions = [sq['position'] for sq in move_info['changed_squares']]
                if any('g' in pos for pos in changed_positions):
                    for m in castling_moves:
                        if self.board.san(m) in ['O-O', '0-0']:
                            return m.uci(), 'castling'
                else:
                    for m in castling_moves:
                        if self.board.san(m) in ['O-O-O', '0-0-0']:
                            return m.uci(), 'castling'
        
        elif move_type == 'en_passant':
            ep_moves = [m for m in self.board.legal_moves if self.board.is_en_passant(m)]
            if len(ep_moves) == 1:
                return ep_moves[0].uci(), 'en_passant'
        
        return None, None
    
    def _rc_to_square_index(self, row: int, col: int) -> int:
        """Convert row, col to chess square index"""
        file_ = 7 - col  # h=0, g=1, f=2, ..., a=7
        rank_ = row      # row 0 = rank 1, row 7 = rank 8
        return rank_ * 8 + file_
    
    def _handle_game_over(self):
        """Handle game over state"""
        self.running = False
        self.waiting_for_human = False
        self.waiting_for_robot = False
        
        if self.board.is_checkmate():
            winner = "White" if self.board.turn == chess.BLACK else "Black"
            result = f"Checkmate! {winner} wins!"
        elif self.board.is_stalemate():
            result = "Stalemate! Draw."
        elif self.board.is_insufficient_material():
            result = "Draw by insufficient material."
        elif self.board.is_fifty_moves():
            result = "Draw by fifty-move rule."
        elif self.board.is_repetition():
            result = "Draw by threefold repetition."
        else:
            result = "Game over."
        
        self.log_message.emit(result, "INFO")
        self.game_over.emit(result)
    
    def cleanup(self):
        """Cleanup resources"""
        if self.engine:
            self.engine.quit()


class MainWindow(QMainWindow):
    """Main application window with integrated chess game"""
    
    def __init__(self):
        super().__init__()
        self.camera_thread = None
        self.arduino_thread = None
        self.game_worker = None
        self.game_thread = None
        self.tracker = None
        self.game_active = False
        
        self.setup_ui()
        self.initialize_system()
    
    def setup_ui(self):
        """Setup the user interface"""
        self.setWindowTitle("Robotic Chess")
        self.setMinimumSize(1200, 700)
        
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
        """)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        central_widget_layout = QVBoxLayout(central_widget)
        central_widget_layout.setSpacing(10)
        central_widget_layout.setContentsMargins(20, 20, 20, 20)
        
        # Top section: Camera and controls
        main_layout = QHBoxLayout()
        main_layout.setSpacing(20)
        
        # Left: Camera
        camera_container = QVBoxLayout()
        
        self.camera = CameraWidget()
        camera_container.addWidget(self.camera)
        
        main_layout.addLayout(camera_container, stretch=2)
        
        # Right: Timers and controls
        right_layout = QVBoxLayout()
        right_layout.setSpacing(15)
        
        # Timers
        self.opponent_timer = ChessTimer("Engine (Black)")
        self.opponent_timer.timeout.connect(lambda: self.on_timeout("Engine"))
        right_layout.addWidget(self.opponent_timer)
        
        self.player_timer = ChessTimer("You (White)")
        self.player_timer.timeout.connect(lambda: self.on_timeout("Player"))
        right_layout.addWidget(self.player_timer)
        
        # Control buttons
        button_container = QVBoxLayout()
        button_container.setSpacing(10)
        
        button_style = """
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
            QPushButton:disabled {
                background-color: #7f8c8d;
                color: #bdc3c7;
            }
        """
        
        utility_button_style = """
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #f39c12;
            }
            QPushButton:pressed {
                background-color: #e67e22;
            }
            QPushButton:disabled {
                background-color: #7f8c8d;
                color: #bdc3c7;
            }
        """
        
        # First row: Start and Reset
        first_row = QHBoxLayout()
        
        self.start_btn = QPushButton("Start Game")
        self.start_btn.setStyleSheet(button_style)
        self.start_btn.clicked.connect(lambda: self.start_game(send_msg=True))
        
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setStyleSheet(button_style.replace('#3498db', '#95a5a6'))
        self.reset_btn.clicked.connect(lambda: self.reset_game(send_msg=True))
        
        first_row.addWidget(self.start_btn)
        first_row.addWidget(self.reset_btn)
        
        # Second row: Refresh State and Calibrate (initially both visible)
        self.second_row = QHBoxLayout()
        
        self.refresh_btn = QPushButton("Refresh State")
        self.refresh_btn.setStyleSheet(utility_button_style)
        self.refresh_btn.clicked.connect(self.refresh_state)
        
        self.calib_btn = QPushButton("Calibrate Board")
        self.calib_btn.setStyleSheet(utility_button_style)
        self.calib_btn.clicked.connect(self.calibrate_board)
        
        self.second_row.addWidget(self.refresh_btn)
        self.second_row.addWidget(self.calib_btn)
        
        button_container.addLayout(first_row)
        button_container.addLayout(self.second_row)
        
        right_layout.addLayout(button_container)
        
        right_layout.addStretch()
        main_layout.addLayout(right_layout, stretch=1)
        
        central_widget_layout.addLayout(main_layout, stretch=1)
        
        # Bottom: Console
        console_label = QLabel("Console Output")
        console_label.setStyleSheet("""
            QLabel {
                color: #ecf0f1;
                font-size: 14px;
                font-weight: bold;
                margin-bottom: 5px;
            }
        """)
        
        self.console = ConsoleWidget()
        self.console.setMaximumHeight(150)
        
        central_widget_layout.addWidget(console_label)
        central_widget_layout.addWidget(self.console)
        
        self.console.log("System initialized", "DEBUG")
    
    def update_button_visibility(self):
        """Update button visibility based on game state"""
        if self.game_active:
            # Hide calibrate button and make refresh button take full width
            self.calib_btn.hide()
            self.second_row.setStretch(0, 1)  # Refresh button takes full space
        else:
            # Show both buttons
            self.calib_btn.show()
            self.second_row.setStretch(0, 0)  # Reset to default
    
    def initialize_system(self):
        """Initialize all system components"""
        # Start camera
        self.start_camera()

        # Wait for camera to be ready (with timeout)
        self.console.log("Waiting for camera to initialize...", "DEBUG")
        max_wait = 50  # 5 seconds
        wait_count = 0
        while not self.camera_thread.is_ready() and wait_count < max_wait:
            time.sleep(0.1)
            wait_count += 1
            QApplication.processEvents()  # Keep UI responsive

        if not self.camera_thread.is_ready():
            self.console.log("Camera initialization timeout!", "ERROR")
            QMessageBox.critical(self, "Camera Error", "Failed to initialize camera in time!")
            return
        
        self.console.log("Camera ready!", "INFO")

        # Start Arduino
        self.start_arduino()
        
        # Test gripper
        try:
            movements.test_gripper()
            self.console.log("Gripper test completed", "DEBUG")
        except Exception as e:
            self.console.log(f"Gripper test failed: {e}", "WARNING")
        
        # Initialize game worker
        if not ENGINE_PATH.exists():
            self.console.log(f"Stockfish not found at: {ENGINE_PATH}", "ERROR")
            QMessageBox.critical(self, "Engine Error", "Stockfish engine not found!")
            return
        
        # Initialize tracker
        try:
            self.tracker = change_detection.ChessboardTracker(CALIBRATION_FILE)
            if self.tracker.squares is None:
                self.console.log("No calibration found - please calibrate board", "ERROR")
            else:
                self.console.log("Calibration loaded successfully", "INFO")
        except Exception as e:
            self.console.log(f"Error initializing tracker: {e}", "ERROR")
        
        # Create worker and thread
        self.game_worker = ChessGameWorker(self.camera_thread, self.tracker, ENGINE_PATH)
        self.game_thread = QThread()
        self.game_worker.moveToThread(self.game_thread)
        
        # Connect signals
        self.game_worker.log_message.connect(self.console.log)
        self.game_worker.move_detected.connect(self.on_move_detected)
        self.game_worker.move_detection_failed.connect(self.on_move_detection_failed)
        self.game_worker.robot_move.connect(self.on_robot_move)
        self.game_worker.game_over.connect(self.on_game_over)
        self.game_worker.request_switch.connect(self.auto_switch_turn)
        
        # Start the thread
        self.game_thread.start()
        
        if not self.game_worker.initialize_engine():
            QMessageBox.critical(self, "Engine Error", "Failed to initialize chess engine!")
            return
        
        self.console.log("All systems ready", "INFO")
    
    def start_camera(self):
        """Initialize and start camera thread"""
        self.camera_thread = CameraThread()
        self.camera_thread.frame_ready.connect(self.camera.update_frame)
        self.camera_thread.log_message.connect(self.console.log)
        self.camera_thread.start()
        self.console.log("Initializing camera preview...", "DEBUG")
    
    def start_arduino(self):
        """Initialize and start Arduino thread"""
        self.arduino_thread = ArduinoThread()
        self.arduino_thread.button_pressed.connect(self.handle_arduino_button)
        self.arduino_thread.log_message.connect(self.console.log)
        self.arduino_thread.connected.connect(self.on_arduino_connected)
        
        if self.arduino_thread.connect_arduino():
            self.arduino_thread.start()
        else:
            self.console.log("Arduino not connected - using GUI controls only", "WARNING")
    
    @Slot(str)
    def handle_arduino_button(self, button):
        """Handle physical button presses from Arduino"""
        if button == "START":
            self.start_game(send_msg=False)
        elif button == "RESET":
            self.reset_game(send_msg=False)
        elif button == "SWITCH":
            self.switch_turn(send_msg=False)
    
    @Slot(bool)
    def on_arduino_connected(self, connected):
        if connected:
            self.console.log("Arduino controls enabled", "INFO")
    
    def calibrate_board(self):
        """Calibrate the board (for programmers)"""
        reply = QMessageBox.question(
            self,
            "Board Calibration",
            "Please ensure the board is EMPTY and press OK to calibrate.",
            QMessageBox.Ok | QMessageBox.Cancel
        )
        
        if reply == QMessageBox.Ok:
            try:
                self.console.log("Calibrating board...", "INFO")
                empty_board_image = self.camera_thread.capture_frame()
                self.tracker.calibrate(empty_board_image)
                
                # Visualize and save
                vis = change_detection.visualize_squares(empty_board_image, self.tracker.squares)
                import cv2
                cv2.imwrite('calibration_result.png', vis)
                
                self.console.log("Calibration complete! Saved to calibration_result.png", "INFO")
                QMessageBox.information(self, "Calibration", "Board calibration successful!")
            except Exception as e:
                self.console.log(f"Calibration failed: {e}", "ERROR")
                QMessageBox.critical(self, "Calibration Error", f"Failed to calibrate: {e}")
    
    def refresh_state(self):
        """Refresh the current state by capturing new square photos without changing the game state"""
        if self.tracker.squares is None:
            QMessageBox.warning(
                self,
                "No Calibration",
                "Please calibrate the board first using the Calibrate Board button."
            )
            return
        
        reply = QMessageBox.question(
            self,
            "Refresh State",
            "This will capture new photos of all squares with the current piece positions.\n"
            "Make sure all pieces are correctly positioned and press OK.",
            QMessageBox.Ok | QMessageBox.Cancel
        )
        
        if reply == QMessageBox.Ok:
            try:
                self.console.log("Capturing new board state...", "INFO")
                new_image = self.camera_thread.capture_frame()
                
                # Extract new square images using saved square positions
                for i, square in enumerate(self.tracker.squares):
                    square_img = change_detection.extract_square_image(new_image, square['corners'], size=64)
                    
                    # Update the image in current_state's square_images array
                    if self.tracker.current_state is not None:
                        self.tracker.current_state.square_images[i] = square_img
                
                # Save the updated state
                if self.game_active:
                    self.tracker.save_game_state(GAME_STATE_FILE)
                
                self.console.log("Board state refreshed successfully!", "INFO")
                QMessageBox.information(self, "Success", "Board state has been refreshed!")
            except Exception as e:
                self.console.log(f"Failed to refresh state: {e}", "ERROR")
                QMessageBox.critical(self, "Error", f"Failed to refresh state: {e}")
    
    def start_game(self, send_msg=True):
        """Start a new game"""
        if self.game_active:
            return
        
        if self.tracker.squares is None:
            QMessageBox.warning(
                self,
                "Calibration Required",
                "Please calibrate the board first using the Calibrate Board button."
            )
            return
        
        reply = QMessageBox.question(
            self,
            "Start Game",
            "Please place all pieces in standard starting position and press OK.",
            QMessageBox.Ok | QMessageBox.Cancel
        )
        
        if reply == QMessageBox.Ok:
            try:
                self.console.log("Capturing initial board state...", "INFO")
                initial_image = self.camera_thread.capture_frame()
                self.tracker.set_initial_state(initial_image)
                self.tracker.save_game_state(GAME_STATE_FILE)
                
                # Start game (using signal to trigger worker in its thread)
                self.game_worker.start_new_game_signal.emit()
                self.game_active = True
                
                # Update button visibility
                self.update_button_visibility()
                
                # Start player timer
                self.player_timer.start()
                
                # Change button to "Switch Turn"
                self.start_btn.setText("Switch Turn")
                self.start_btn.clicked.disconnect()
                self.start_btn.clicked.connect(lambda: self.switch_turn(send_msg=True))
                self.start_btn.setEnabled(True)
                
                self.console.log("Game started!", "INFO")
                self.console.log("White to move", "INFO")
                
                # Send to Arduino
                if self.arduino_thread and send_msg:
                    self.arduino_thread.send_command("START")
                
            except Exception as e:
                self.console.log(f"Failed to start game: {e}", "ERROR")
                QMessageBox.critical(self, "Error", f"Failed to start game: {e}")
    
    def switch_turn(self, send_msg=True):
        """Handle turn switch - detect human move or execute robot move"""
        if not self.game_active:
            return
        
        if self.game_worker.waiting_for_human:
            # Stop player timer before detecting move
            self.player_timer.stop()
            
            # Trigger move detection in worker thread (non-blocking)
            self.game_worker.detect_human_move_signal.emit()
            
            # The rest will be handled by signals when move is detected
        
        elif self.game_worker.waiting_for_robot:
            # This shouldn't happen as robot auto-switches
            self.console.log("Robot is thinking...", "WARNING")
    
    @Slot()
    def auto_switch_turn(self):
        """Automatically switch turn after robot move"""
        if not self.game_active:
            return
        
        self.opponent_timer.stop()
        self.player_timer.start()
        self.console.log("Your turn!", "INFO")
        
        # Send to Arduino (always send for auto-switch since it's initiated by robot)
        if self.arduino_thread:
            self.arduino_thread.send_command("SWITCH_TURN")
    
    def reset_game(self, send_msg=True):
        """Reset the game"""
        if self.game_active:
            reply = QMessageBox.question(
                self,
                "Reset Game",
                "Are you sure you want to reset?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.No:
                return
        
        self.game_worker.reset_game_signal.emit()
        self.game_active = False
        
        # Update button visibility
        self.update_button_visibility()
        
        # Stop timers
        self.player_timer.reset()
        self.opponent_timer.reset()
        
        # Change button back to "Start Game"
        self.start_btn.setText("Start Game")
        self.start_btn.clicked.disconnect()
        self.start_btn.clicked.connect(lambda: self.start_game(send_msg=True))
        self.start_btn.setEnabled(True)
        
        self.console.log("Game reset", "WARNING")
        
        # Send to Arduino
        if self.arduino_thread and send_msg:
            self.arduino_thread.send_command("RESET")
    
    @Slot(str, str, str)
    def on_move_detected(self, uci, san, move_type):
        """Handle detected human move"""
        # Move was detected successfully, switch timers and execute robot move
        self.opponent_timer.start()
        
        # Send to Arduino
        if self.arduino_thread:
            self.arduino_thread.send_command("SWITCH_TURN")
        
        # Execute robot move (in worker thread)
        self.game_worker.execute_robot_move_signal.emit()
    
    @Slot()
    def on_move_detection_failed(self):
        """Handle failed move detection - restart player timer"""
        self.player_timer.start()
    
    @Slot(str, str)
    def on_robot_move(self, uci, san):
        """Handle robot move"""
        pass  # Already logged by worker
    
    @Slot(str)
    def on_game_over(self, result):
        """Handle game over"""
        self.game_active = False
        
        # Update button visibility
        self.update_button_visibility()
        
        self.player_timer.stop()
        self.opponent_timer.stop()
        
        # Change button back to "Start Game"
        self.start_btn.setText("Start Game")
        self.start_btn.clicked.disconnect()
        self.start_btn.clicked.connect(lambda: self.start_game(send_msg=True))
        self.start_btn.setEnabled(True)
        
        QMessageBox.information(self, "Game Over", result)
    
    @Slot(str)
    def on_timeout(self, player):
        """Handle timer timeout"""
        self.console.log(f"{player} ran out of time!", "ERROR")
        self.game_worker.reset_game_signal.emit()
        self.game_active = False
        
        # Update button visibility
        self.update_button_visibility()
        
        self.player_timer.stop()
        self.opponent_timer.stop()
        
        # Change button back to "Start Game"
        self.start_btn.setText("Start Game")
        self.start_btn.clicked.disconnect()
        self.start_btn.clicked.connect(lambda: self.start_game(send_msg=True))
        self.start_btn.setEnabled(True)
        
        QMessageBox.information(self, "Time Out", f"{player} ran out of time!")
    
    def closeEvent(self, event):
        """Clean up when closing"""
        if self.game_worker:
            self.game_worker.cleanup()
        
        if self.game_thread:
            self.game_thread.quit()
            self.game_thread.wait()
        
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.wait()
        
        if self.arduino_thread:
            self.arduino_thread.stop()
            self.arduino_thread.wait()
        
        try:
            movements.arm.disconnect()
        except:
            pass
        
        event.accept()


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "windows")
    app = QApplication(sys.argv)
    
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()