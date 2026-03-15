from xarm.wrapper import XArmAPI
from libs import dictionary

arm = XArmAPI('192.168.1.197')

BOTX = 205-29
BOTY = -140+14
D = 35.4
Z = 350
SPEED = 400

BLACK_BOTX = 178
BLACK_BOTY = 197
WHITE_BOTX = 178
WHITE_BOTY = -235

arm.motion_enable(enable=True)
arm.set_mode(0)
arm.set_state(0)

def return_home(faster=True):
    x = 220
    y = 40
    z = 430
    roll = 180
    pitch = 0
    yaw = 0
    if faster:
        arm.set_position(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, speed=SPEED*1.5, wait=True)

    arm.set_position(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, speed=SPEED, wait=True)

    arm.set_gripper_mode(0)
    arm.set_gripper_position(40, wait=True, speed=5000, auto_enable=True)

def return_piece_info(piece_name):
    temp_dict = (dictionary.chess_config["pieces"][str(piece_name)])
    z = temp_dict["top"]
    g = temp_dict["grip_width"]
    return z, g

def get_coordinates(cords):
    new_x = abs(int(cords[1])-8) * D + BOTX
    new_y = (int(ord(str(cords[0])))-97) * D + BOTY

    return new_x, new_y

def get_next_capture_slot(piece):
    """Find the next available capture slot for a given piece type"""
    available_slots = dictionary.white_occupancy.get(piece, [])
    
    for slot in available_slots:
        if slot not in dictionary.white_occupied_slots:
            dictionary.white_occupied_slots.add(slot)
            coords = dictionary.white_capture_coordinates[slot]
            return coords["x"], coords["y"], slot
    
    # If all slots are full, use the last one (shouldn't happen in normal game)
    if available_slots:
        slot = available_slots[-1]
        coords = dictionary.white_capture_coordinates[slot]
        return coords["x"], coords["y"], slot
    
    return None, None, None

def reset_capture_tracking():
    """Reset capture slot tracking (call when starting new game)"""
    dictionary.white_occupied_slots.clear()

def pick_and_drop(pick_cords, piece, drop_cords):
    old_cords = get_coordinates(pick_cords)
    piece_info = return_piece_info(piece)
    new_cords = get_coordinates(drop_cords)
 
    arm.set_gripper_position(piece_info[1], speed=5000)
    arm.set_position(x=old_cords[0], y=old_cords[1], z=Z, speed=SPEED)
 
    arm.set_position(yaw=-45, z=piece_info[0], speed=SPEED*0.8)
    if piece == 'N':
        arm.set_gripper_position(15, speed=5000)  
    else: arm.set_gripper_position(40, speed=5000)
 
    arm.set_position(z=Z, speed=SPEED, wait=True)
 
    arm.set_position(x=new_cords[0], y=new_cords[1], speed=SPEED)
    arm.set_position(z=piece_info[0] + 3, speed=200)
    arm.set_gripper_position(piece_info[1], speed=1500)
 
    arm.set_position(z=Z, speed=SPEED, wait=True)
 
    return_home()
 
def remove_piece(pick_cords, piece):
    """Remove a captured piece and place it in the capture area"""
    old_cords = get_coordinates(pick_cords)
    piece_info = return_piece_info(piece)
   
    # Get next available slot for this piece type
    capture_x, capture_y, slot = get_next_capture_slot(piece)
   
    if capture_x is None:
        print(f"Warning: No capture slot available for {piece}")
        return
   
    print(f"Capturing {piece} to slot {slot}")
 
    # Pick up the piece from the board
    arm.set_gripper_position(piece_info[1], speed=5000)
    arm.set_position(x=old_cords[0], y=old_cords[1], z=Z, speed=SPEED)
 
    arm.set_position(yaw=-45, z=piece_info[0], speed=SPEED*0.8)
    if piece == 'N':
        arm.set_gripper_position(15, speed=5000)  
    else: arm.set_gripper_position(40, speed=5000)
 
    arm.set_position(z=Z, speed=SPEED, wait=True)
 
    # Move to capture area and drop
    arm.set_position(x=capture_x, y=capture_y, speed=SPEED)
    arm.set_position(z=piece_info[0] + 3, speed=SPEED*0.8)
    arm.set_gripper_position(piece_info[1], speed=5000)
 
    arm.set_position(z=Z, speed=SPEED, wait=True)
   
    return_home()


def castling(arm_move_from, move_piece, arm_move_to):
    pick_and_drop(arm_move_from, move_piece, arm_move_to)

    if arm_move_to == "g8":
        pick_and_drop("h8", "R", "f8")
    elif arm_move_to == "c8":
        pick_and_drop("a8", "R", "d8")

def en_passant(arm_move_from, move_piece, arm_move_to):
    capture_column = arm_move_to[0]
    capture_row = "5"  # En passant capture is always on rank 5 for white pawn, rank 4 for black
    if arm_move_from[1] == "5":  # Black pawn moving (robot is black)
        capture_row = "5"
    captured_square = capture_column + capture_row

    remove_piece(captured_square, "P")
    pick_and_drop(arm_move_from, move_piece, arm_move_to)

def test_gripper():
    arm.set_gripper_mode(0)
    arm.set_gripper_position(500, wait=True, speed=5000, auto_enable=True)
    arm.set_gripper_position(20, wait=True, speed=5000)

def shake_head():
    i = 0
    while i < 2:
        arm.set_position(roll=-163, pitch=-14, yaw=20, speed=SPEED*1.5, radius=5, wait=True)
        arm.set_position(roll=163, pitch=-14, yaw=-20, speed=SPEED*1.5, wait=True)
        i += 1
    arm.set_position(roll=180, pitch=0, yaw=0, speed=SPEED, wait=True)
    return_home(True)

if __name__ == "__main__":
    # Test capture coordinates
    # arm.set_position(x=WHITE_BOTX, y=-235, z=250, speed=100)
    return_home()