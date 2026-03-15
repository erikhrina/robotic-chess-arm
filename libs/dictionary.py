chess_config = {
    "board": {},
      "pieces": {
        "P": { "top": 227, "grip_width": 165 },
        "N": { "top": 240, "grip_width": 135 },
        "B": { "top": 234, "grip_width": 145 },
        "R": { "top": 227, "grip_width": 165 },
        "Q": { "top": 240, "grip_width": 195 },
        "K": { "top": 245, "grip_width": 195 }
    }
}

# White capture area (robot places captured white pieces here)
# Two rows: top row for non-pawns, bottom row for pawns
D = 35.4  # Same spacing as board squares

white_capture_coordinates = {
    # Top row - Non-pawns
    "R1": {"x": 178, "y": -235},
    "N1": {"x": 178 + D, "y": -235},
    "B1": {"x": 178 + 2*D, "y": -235},
    "Q1": {"x": 178 + 3*D, "y": -235},
    "K1": {"x": 178 + 4*D, "y": -235},
    "B2": {"x": 178 + 5*D, "y": -235},
    "N2": {"x": 178 + 6*D, "y": -235},
    "R2": {"x": 178 + 7*D, "y": -235},
    
    # Bottom row - Pawns
    "P1": {"x": 178, "y": -235 + D},
    "P2": {"x": 178 + D, "y": -235 + D},
    "P3": {"x": 178 + 2*D, "y": -235 + D},
    "P4": {"x": 178 + 3*D, "y": -235 + D},
    "P5": {"x": 178 + 4*D, "y": -235 + D},
    "P6": {"x": 178 + 5*D, "y": -235 + D},
    "P7": {"x": 178 + 6*D, "y": -235 + D},
    "P8": {"x": 178 + 7*D, "y": -235 + D},
}

# Black capture area (not used by robot, but included for completeness)
black_capture_coordinates = {
    # Top row - Pawns  
    "P1": {"x": 178, "y": 197},
    "P2": {"x": 178 + D, "y": 197},
    "P3": {"x": 178 + 2*D, "y": 197},
    "P4": {"x": 178 + 3*D, "y": 197},
    "P5": {"x": 178 + 4*D, "y": 197},
    "P6": {"x": 178 + 5*D, "y": 197},
    "P7": {"x": 178 + 6*D, "y": 197},
    "P8": {"x": 178 + 7*D, "y": 197},
    
    # Bottom row - Non-pawns
    "R1": {"x": 178, "y": 197 + D},
    "N1": {"x": 178 + D, "y": 197 + D},
    "B1": {"x": 178 + 2*D, "y": 197 + D},
    "Q1": {"x": 178 + 3*D, "y": 197 + D},
    "K1": {"x": 178 + 4*D, "y": 197 + D},
    "B2": {"x": 178 + 5*D, "y": 197 + D},
    "N2": {"x": 178 + 6*D, "y": 197 + D},
    "R2": {"x": 178 + 7*D, "y": 197 + D},
}

# Occupancy tracking for white captures (robot manages this)
white_occupancy = {
    # Non-pawns
    "R": ["R1", "R2"],
    "N": ["N1", "N2"],
    "B": ["B1", "B2"],
    "Q": ["Q1"],
    "K": ["K1"],
    "P": ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
}

# Track which slots are occupied
white_occupied_slots = set()