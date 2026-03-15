""" camera.py """
import numpy as np
import pyrealsense2 as rs
import time
import os

from PySide6.QtCore import Signal, Qt, QThread, Slot, QMutex, QMutexLocker
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import QLabel

import sys
sys.path.append('..')
from calibration.camera_preview import COLOR_W, COLOR_H, FPS, USE_DEVICE_JSON, SETTINGS_FILE, apply_device_json

class CameraWidget(QLabel):
    """Widget to display camera feed"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(False)
        self.setMinimumSize(400, 400)
        self.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                border: 3px solid #34495e;
                border-radius: 10px;
                color: #7f8c8d;
                font-size: 14px;
            }
        """)
        self.setText("Camera Feed\n\nWaiting for connection...")
    
    def update_frame(self, frame):
        """Update the camera frame (expects numpy array in BGR format)"""
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        
        scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled)


class CameraThread(QThread):
    """Thread for handling RealSense camera - single source of truth"""
    frame_ready = Signal(np.ndarray)
    log_message = Signal(str, str)
    camera_ready = Signal(bool)  # Signal when camera is fully initialized
    
    def __init__(self):
        super().__init__()
        self.running = False
        self.pipe = None
        self.latest_frame = None
        self.frame_mutex = QMutex()
        self._is_ready = False
        
    def run(self):
        """Main camera loop - provides frames to both GUI and processing"""
        try:
            # Initialize RealSense
            self.pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, FPS)
            
            self.log_message.emit("Starting RealSense camera...", "INFO")
            
            # Start with longer timeout for initialization
            profile = self.pipe.start(cfg)
            
            if USE_DEVICE_JSON and os.path.exists(SETTINGS_FILE):
                try:
                    apply_device_json(profile.get_device(), SETTINGS_FILE)
                    self.log_message.emit("Applied camera settings", "INFO")
                except Exception as e:
                    self.log_message.emit(f"Warning: Could not apply settings: {e}", "WARNING")
            
            # Warmup with error handling
            self.log_message.emit("Warming up camera...", "DEBUG")
            warmup_frames = 0
            max_warmup_attempts = 60  # Allow up to 60 attempts (2 seconds at 30fps)
            
            while warmup_frames < 30 and warmup_frames < max_warmup_attempts:
                try:
                    frames = self.pipe.wait_for_frames(timeout_ms=1000)
                    if frames.get_color_frame():
                        warmup_frames += 1
                except RuntimeError as e:
                    self.log_message.emit(f"Warmup frame timeout (attempt {warmup_frames}/{max_warmup_attempts})", "DEBUG")
                    time.sleep(0.1)
                    continue
            
            if warmup_frames < 30:
                self.log_message.emit(f"Camera started with only {warmup_frames} warmup frames", "WARNING")
            
            self.log_message.emit("Camera connected successfully", "INFO")
            
            self._is_ready = True
            self.camera_ready.emit(True)
            self.running = True
            
            error_count = 0
            max_consecutive_errors = 10
            
            while self.running:
                try:
                    frames = self.pipe.wait_for_frames(timeout_ms=1000)
                    color_frame = frames.get_color_frame()
                    
                    if not color_frame:
                        continue
                    
                    # Get raw color image
                    color = np.asanyarray(color_frame.get_data())
                    
                    # Store latest frame (thread-safe)
                    with QMutexLocker(self.frame_mutex):
                        self.latest_frame = color.copy()
                    
                    # Emit frame to GUI
                    self.frame_ready.emit(color)
                    
                    error_count = 0  # Reset error count on success
                    
                    # Small delay to prevent overload
                    time.sleep(0.03)
                    
                except RuntimeError as e:
                    error_count += 1
                                        
                    if error_count >= max_consecutive_errors:
                        self.log_message.emit("Too many consecutive frame errors, stopping camera", "ERROR")
                        break
                    
                    time.sleep(0.1)  # Wait a bit before retry
                    continue
            
            self.pipe.stop()
            self.log_message.emit("Camera stopped", "INFO")
            
        except Exception as e:
            self.log_message.emit(f"Camera error: {str(e)}", "ERROR")
            self.camera_ready.emit(False)
            self._is_ready = False
    
    def capture_frame(self):
        """Capture current frame (thread-safe) - for processing use"""
        if not self._is_ready:
            raise RuntimeError("Camera not ready yet")
        
        with QMutexLocker(self.frame_mutex):
            if self.latest_frame is None:
                raise RuntimeError("No frame available from camera")
            frame = self.latest_frame.copy()
        
        return frame
    
    def is_ready(self):
        """Check if camera is ready"""
        return self._is_ready
    
    def stop(self):
        """Stop the camera thread"""
        self.running = False
        self._is_ready = False