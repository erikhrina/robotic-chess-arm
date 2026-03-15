"""
Modern Chess UI for Robotic Chess Project
Features: Camera preview, live console, chess timer
With integrated RealSense camera feed
"""
import sys
import os
from PySide6.QtCore import Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton
)

sys.path.append('..')
from calibration.camera_preview import *

from widgets.camera import CameraWidget, CameraThread
from widgets.chess_timer import ChessTimer
from widgets.console import ConsoleWidget
from widgets.arduino import ArduinoThread

class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.camera_thread = None
        self.arduino_thread = None
        self.setup_ui()
        self.start_camera()
        self.start_arduino()
        
    def setup_ui(self):
        self.setWindowTitle("Robotic Chess")
        self.setMinimumSize(1200, 700)
        
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
        """)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create the main vertical layout that will hold everything
        central_widget_layout = QVBoxLayout(central_widget)
        central_widget_layout.setSpacing(10)
        central_widget_layout.setContentsMargins(20, 20, 20, 20)
        
        # Top section: Camera and timers (horizontal layout)
        main_layout = QHBoxLayout()
        main_layout.setSpacing(20)
        
        # Left: Camera
        self.camera = CameraWidget()
        main_layout.addWidget(self.camera, stretch=2)
        
        # Right: Timers and controls
        right_layout = QVBoxLayout()
        right_layout.setSpacing(15)
        
        self.opponent_timer = ChessTimer("Engine (Black)")
        self.opponent_timer.timeout.connect(lambda: self.on_timeout("Engine"))
        right_layout.addWidget(self.opponent_timer)
        
        self.player_timer = ChessTimer("You (White)")
        self.player_timer.timeout.connect(lambda: self.on_timeout("Player"))
        right_layout.addWidget(self.player_timer)
        
        # Control buttons
        button_layout = QHBoxLayout()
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
        """
        
        self.start_btn = QPushButton("Start Game")
        self.start_btn.setStyleSheet(button_style)
        self.start_btn.clicked.connect(lambda: self.start_game(send_msg=True))
        
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setStyleSheet(button_style.replace('#3498db', '#95a5a6'))
        self.reset_btn.clicked.connect(lambda: self.reset_game(send_msg=True))
        
        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.reset_btn)
        right_layout.addLayout(button_layout)
        
        right_layout.addStretch()
        main_layout.addLayout(right_layout, stretch=1)
        
        # Add the main horizontal layout to the central vertical layout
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
    
    def start_camera(self):
        """Initialize and start camera thread"""
        self.camera_thread = CameraThread()
        self.camera_thread.frame_ready.connect(self.camera.update_frame)
        self.camera_thread.log_message.connect(self.console.log)
        self.camera_thread.start()
        self.console.log("Initializing camera...", "DEBUG")

    def start_arduino(self):
        """Initialize and start Arduino thread"""
        self.arduino_thread = ArduinoThread()
        self.arduino_thread.button_pressed.connect(self.handle_arduino_button)
        self.arduino_thread.log_message.connect(self.console.log)
        self.arduino_thread.connected.connect(self.on_arduino_connected)

        if self.arduino_thread.connect_arduino():
            self.arduino_thread.start()
        else:
            self.console.log("Arduino connection failed - using software controls only", "ERROR")
    
    @Slot(str)
    def handle_arduino_button(self, button):
        """Handle physical button presses"""
        if button == "START":
            self.start_game(send_msg=False)
        elif button == "RESET":
            self.reset_game(send_msg=False)
        elif button == "SWITCH":
            self.switch_turn(send_msg=False)

    @Slot(bool)
    def on_arduino_connected(self, connected):
        if connected:
            self.console.log("Arduino controls enabled", "DEBUG")
    
    def start_game(self, send_msg=True):
        """Start the game"""
        self.console.log("Game started!", "INFO")
        self.player_timer.start()
        
        # Change button to "Switch Turn"
        self.start_btn.setText("Change Turn")
        self.start_btn.clicked.disconnect()
        self.start_btn.clicked.connect(lambda: self.switch_turn(send_msg=True))
        self.start_btn.setEnabled(True)
        
        # Send to Arduino
        if self.arduino_thread and send_msg:
            self.arduino_thread.send_command("START")
    
    def reset_game(self, send_msg=True):
        """Reset the game"""
        self.console.log("Game reset", "WARNING")
        self.player_timer.reset()
        self.opponent_timer.reset()
        
        # Change button back to "Start Game"
        self.start_btn.setText("Start Game")
        self.start_btn.clicked.disconnect() 
        self.start_btn.clicked.connect(lambda: self.start_game(send_msg=True))
        self.start_btn.setEnabled(True)
    
        # Send to Arduino
        if self.arduino_thread and send_msg:
            self.arduino_thread.send_command("RESET")
    
    def switch_turn(self, send_msg=True):
        """Switch between player and opponent turns"""
        if self.player_timer.is_running:
            self.player_timer.stop()
            self.opponent_timer.start()
            self.console.log("Engine's turn", "INFO")
        else:
            self.opponent_timer.stop()
            self.player_timer.start()
            self.console.log("Your turn", "INFO")
        
        # Send to Arduino
        if self.arduino_thread and send_msg:
            self.arduino_thread.send_command("SWITCH_TURN")
    
    @Slot(str)
    def on_timeout(self, player):
        self.console.log(f"{player} ran out of time!", "ERROR")
        self.player_timer.stop()
        self.opponent_timer.stop()
    
    def closeEvent(self, event):
        """Clean up when closing"""
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.wait()

        if self.arduino_thread:
            self.arduino_thread.stop()
            self.arduino_thread.wait()
            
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