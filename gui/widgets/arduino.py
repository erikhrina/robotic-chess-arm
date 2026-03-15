from PySide6.QtCore import QThread, Signal
from PySide6.QtSerialPort import QSerialPort, QSerialPortInfo
import time


class ArduinoThread(QThread):
    """Thread to handle Arduino serial communication"""
    
    button_pressed = Signal(str)  # Emits: "START", "RESET", "SWITCH"
    log_message = Signal(str, str)  # message, level
    connected = Signal(bool)
    
    def __init__(self):
        super().__init__()
        self.serial = QSerialPort()
        self.running = True
        self.port_name = None
        self.buffer = ""  # Add buffer for incomplete messages
        
    def find_arduino(self):
        """Auto-detect Arduino port"""
        ports = QSerialPortInfo.availablePorts()
        for port in ports:
            if "Arduino" in port.description() or "CH340" in port.description() or "USB" in port.description():
                return port.portName()
        # Fallback: return first available port
        if ports:
            return ports[0].portName()
        return None
    
    def connect_arduino(self, port_name=None):
        """Connect to Arduino"""
        if port_name is None:
            port_name = self.find_arduino()

        if port_name is None:
            self.log_message.emit("No Arduino found", "ERROR")
            return False

        self.serial.setPortName(port_name)
        self.serial.setBaudRate(9600)
        
        # Configure serial port settings BEFORE opening
        self.serial.setFlowControl(QSerialPort.NoFlowControl)
        self.serial.setDataBits(QSerialPort.Data8)
        self.serial.setParity(QSerialPort.NoParity)
        self.serial.setStopBits(QSerialPort.OneStop)

        # OPEN THE PORT FIRST
        if self.serial.open(QSerialPort.ReadWrite):            
            # NOW set DTR and RTS signals (AFTER opening)
            self.serial.setDataTerminalReady(True)
            self.serial.setRequestToSend(False)
            
            # Clear buffers
            self.serial.clear(QSerialPort.AllDirections)
            
            # Wait for Arduino to reset and stabilize
            time.sleep(2.5)
            
            # IMPORTANT: Process any data that arrived during the sleep
            # This catches the "READY" message
            self.process_waiting_data()

            self.connected.emit(True)
            return True
        else:
            error_msg = self.serial.errorString()
            self.log_message.emit(f"Failed to open port {port_name}: {error_msg}", "ERROR")
            self.connected.emit(False)
            return False
    
    def process_waiting_data(self):
        """Process any data already in the serial buffer"""
        if self.serial.bytesAvailable() > 0:
            data = self.serial.readAll().data().decode('utf-8', errors='ignore')
            self.buffer += data
            
            # Process complete lines
            while '\n' in self.buffer:
                line, self.buffer = self.buffer.split('\n', 1)
                line = line.strip()
                
                if line:
                    self.log_message.emit(f"Arduino (startup): {line}", "DEBUG")
                    
                    if line == "READY":
                        self.log_message.emit("Arduino ready", "INFO")
                        self.connected.emit(True)
    
    def send_command(self, command):
        """Send command to Arduino"""
        if self.serial.isOpen():
            self.serial.write(f"{command}\n".encode())
            self.serial.flush()  # Ensure data is sent immediately
            self.log_message.emit(f"Sent to Arduino: {command}", "DEBUG")
        else:
            self.log_message.emit("Arduino not connected", "WARNING")
    
    def run(self):
        """Main thread loop - read from Arduino with improved buffering"""
        while self.running:
            if self.serial.isOpen():
                # Check if data is available OR wait up to 100ms for new data
                if self.serial.waitForReadyRead(100) or self.serial.bytesAvailable() > 0:
                    # Read ALL available data at once
                    while self.serial.bytesAvailable() > 0:
                        data = self.serial.readAll().data().decode('utf-8', errors='ignore')
                        self.buffer += data
                    
                    # Process complete lines from buffer
                    while '\n' in self.buffer:
                        line, self.buffer = self.buffer.split('\n', 1)
                        line = line.strip()
                        
                        if line:
                            self.log_message.emit(f"Arduino: {line}", "DEBUG")
                            
                            # Handle button events
                            if line == "BTN_START":
                                self.button_pressed.emit("START")
                            elif line == "BTN_RESET":
                                self.button_pressed.emit("RESET")
                            elif line == "BTN_SWITCH":
                                self.button_pressed.emit("SWITCH")
                            elif line == "READY":
                                self.log_message.emit("Arduino ready", "INFO")
                                self.connected.emit(True)
            
            self.msleep(10)
    
    def stop(self):
        """Stop the thread"""
        self.running = False
        if self.serial.isOpen():
            self.serial.close()