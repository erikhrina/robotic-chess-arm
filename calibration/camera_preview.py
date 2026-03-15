import pyrealsense2 as rs

# Camera configuration
DEPTH_W, DEPTH_H, FPS = 848, 480, 30
COLOR_W, COLOR_H = 1280, 720
SETTINGS_FILE = r"config\camera_settings.json"
USE_DEVICE_JSON = True


def apply_device_json(device, path):
    with open(path, "r") as f:
        js = f.read()
    rs.serializable_device(device).load_json(js)

def initialize_realsense_camera():
    """Initialize RealSense camera and return pipeline"""
    try:
        pipe = rs.pipeline()
        cfg = rs.config()
        
        # Enable color stream only
        cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, FPS)
        
        print("Starting RealSense camera...")
        profile = pipe.start(cfg)
        
        # Apply custom settings if available
        if USE_DEVICE_JSON:
            if apply_device_json(profile.get_device(), SETTINGS_FILE):
                print("Applied camera settings from JSON")
            else:
                print("Camera settings file not found, using defaults")
        
        # Let camera warm up
        print("Warming up camera...")
        for _ in range(30):  # Skip first 30 frames
            pipe.wait_for_frames()
        
        print("Camera ready")
        return pipe
        
    except Exception as e:
        print(f"Error initializing RealSense camera: {e}")
        raise


def capture_camera_image(pipe):
    """Capture a single frame from RealSense camera"""
    try:
        import numpy as np
        
        frames = pipe.wait_for_frames()
        color_frame = frames.get_color_frame()
        
        if not color_frame:
            raise RuntimeError("Failed to capture color frame")
        
        # Convert to numpy array
        color_image = np.asanyarray(color_frame.get_data())
        return color_image
        
    except Exception as e:
        raise RuntimeError(f"Failed to capture image from camera: {e}")