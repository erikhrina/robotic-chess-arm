from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel

class ChessTimer(QWidget):
    """Modern chess timer widget with start/stop/reset functionality"""
    timeout = Signal()
    
    def __init__(self, player_name="Player", parent=None):
        super().__init__(parent)
        self.remaining_seconds = 600
        self.is_running = False
        self.player_name = player_name
        
        self.setup_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_time)
    
    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        
        self.name_label = QLabel(self.player_name)
        self.name_label.setStyleSheet("""
            QLabel {
                color: #ecf0f1;
                font-size: 16px;
                font-weight: bold;
            }
        """)
        
        self.time_label = QLabel("10:00")
        self.time_label.setAlignment(Qt.AlignCenter)
        self.time_label.setStyleSheet("""
            QLabel {
                color: #2ecc71;
                font-size: 48px;
                font-weight: bold;
                font-family: 'Courier New', monospace;
                background-color: #1a1a1a;
                border: 2px solid #34495e;
                border-radius: 8px;
                padding: 15px;
            }
        """)
        
        layout.addWidget(self.name_label)
        layout.addWidget(self.time_label)
        
        self.setStyleSheet("""
            ChessTimer {
                background-color: #2c3e50;
                border-radius: 10px;
            }
        """)
    
    def start(self):
        if not self.is_running:
            self.is_running = True
            self.timer.start(1000)
    
    def stop(self):
        self.is_running = False
        self.timer.stop()
    
    def reset(self, seconds=600):
        self.stop()
        self.remaining_seconds = seconds
        self.update_display()
    
    def update_time(self):
        if self.remaining_seconds > 0:
            self.remaining_seconds -= 1
            self.update_display()
            
            if self.remaining_seconds <= 60:
                self.time_label.setStyleSheet(self.time_label.styleSheet().replace('#2ecc71', '#e74c3c'))
        else:
            self.stop()
            self.timeout.emit()
    
    def update_display(self):
        minutes = self.remaining_seconds // 60
        seconds = self.remaining_seconds % 60
        self.time_label.setText(f"{minutes:02d}:{seconds:02d}")