# Integrated Robotic Chess GUI System

A robotic arm that plays chess against you. It reads the board using a camera, figures out what moved, calculates its response, and physically moves the pieces. Built as a group project by four people.

Team: Erik Hriňa, Leon Kušić, Frane Ninić, Bence Pintér

My contributions:
- Built the GUI
- Replaced the depth camera–based piece recognition system with a new RGB relative average value change approach - simpler hardware requirement, more robust detection

## Features

### 1. **Board Calibration**
- **Button**: "Calibrate Board"
- **Purpose**: For programmers to recalibrate when the board moves
- **Process**: 
  - Empty the board completely
  - Click "Calibrate Board"
  - System captures empty board and detects squares
  - Saves calibration to `cv/chess_calibration.pkl`

### 2. **Game Start**
- **Button**: "Start Game" (Green)
- **Process**:
  1. System checks if calibration exists
  2. Prompts user to place pieces in standard chess starting position
  3. Captures initial board state
  4. Starts White's timer
  5. Enables "Switch Turn" button
  6. Disables "Start Game" button

### 3. **Turn Switching**
- **Button**: "Switch Turn" (Blue)
- **Human Turn**:
  1. Player makes physical move on board
  2. Player clicks "Switch Turn"
  3. System captures image and detects move
  4. If valid: updates board, stops White timer, starts Black timer
  5. If invalid: shakes head, asks to try again
  6. Robot automatically calculates and executes its move
  
- **Robot Turn**:
  1. Robot calculates best move using Stockfish
  2. Executes physical move (pick, drop, capture, castling, en passant)
  3. Captures final board state
  4. **Automatically** stops Black timer and starts White timer
  5. **Automatically** signals turn switch (no button press needed)

### 4. **Game Reset / Give Up**
- **Button**: "Reset / Give Up" (Red)
- **Process**:
  - Confirms with user if game is active
  - Resets board state
  - Stops all timers
  - Re-enables "Start Game" button
  - Disables "Switch Turn" button

## Workflow Example

### Starting a Game
```
1. [Programmer] Click "Calibrate Board" (if needed)
   -> Empty board, click OK
   -> System calibrates

2. [User] Click "Start Game"
   -> Pieces in starting position
   -> White timer starts
   -> "Switch Turn" button enabled

3. [User] Make move on physical board
   -> Click "Switch Turn"
   -> System detects move
   -> White timer stops, Black timer starts
   
4. [Robot] Calculates move
   -> Executes physical move
   -> Captures final state
   -> **AUTOMATICALLY** switches turn back to White
   -> Black timer stops, White timer starts

5. Repeat steps 3-4 until game ends
```

### Game Ending
- **Natural**: Checkmate, stalemate, draw -> Shows dialog
- **Timeout**: Player/Engine runs out of time -> Shows dialog
- **Manual**: Click "Reset / Give Up" -> Confirms and resets

## Important Notes

### Automatic Robot Turn Switch
After the robot completes its move:
1. Robot captures final board image
2. Updates tracker state
3. **Automatically** emits `request_switch` signal
4. GUI automatically switches timers
5. Console logs "Your turn!"

The user does NOT need to click "Switch Turn" after robot moves - it happens automatically!

### Move Detection
The system detects:
- Standard moves
- Captures
- Castling (kingside/queenside)
- En passant
- Pawn promotion (auto-promotes to Queen)

### Error Handling
- **Invalid move**: Robot shakes head, state reverted, try again
- **No move detected**: Warning message, try again
- **Game over**: Stops all activity, shows result dialog
- **Timeout**: Declares time winner, ends game

## Dependencies
- PySide6 (GUI)
- python-chess (Game logic)
- OpenCV (Vision)
- RealSense camera (Hardware)
- Stockfish engine (AI)
- Custom modules: movements, change_detection, calibration

## Running the System
```bash
python chess_gui.py
```

## Troubleshooting

### "Calibration Required" Warning
- Board hasn't been calibrated
- Click "Calibrate Board" with empty board

### "No move detected"
- Move wasn't significant enough (threshold)
- Try re-making the move
- Check camera can see the board

### Robot doesn't respond
- Check Stockfish path in ENGINE_PATH
- Check robotic arm connection
- View console for error messages

### Timers not switching
- Check game_active state
- Ensure turn switch completed
- Check console for errors

## Advanced Configuration

### Engine Settings
```python
ENGINE_PATH = Path(r"stockfish\stockfish-windows-x86-64-avx2.exe")
THINK_TIME = 0.3  # seconds per move
```

### Timer Settings
Modify in ChessTimer widget initialization

## Safety Features
- Confirmation dialogs before destructive actions
- State rollback on invalid moves
- Visual feedback (head shake) for errors
- Comprehensive console logging
- Clean shutdown and resource cleanup
