from PySide6.QtWidgets import QTextEdit
import time

class ConsoleWidget(QTextEdit):
    """Modern console widget for logging"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a1a;
                color: #2ecc71;
                border: 2px solid #34495e;
                border-radius: 8px;
                padding: 10px;
                font-family: 'Courier New', monospace;
                font-size: 12px;
            }
        """)
        self.log("Console initialized...")
    
    def log(self, message, level="INFO"):
        timestamp = time.strftime("%H:%M:%S")
        color_map = {
            "INFO": "#2ecc71",
            "WARNING": "#f39c12",
            "ERROR": "#e74c3c",
            "DEBUG": "#3498db"
        }
        color = color_map.get(level, "#ecf0f1")
        
        formatted = f'<span style="color: #95a5a6;">[{timestamp}]</span> <span style="color: {color};">[{level}]</span> {message}'
        self.append(formatted)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())